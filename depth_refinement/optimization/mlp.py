"""Per-image 3D MLP parameterization for depth refinement."""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from depth_refinement.optimization.sampling import pixel_grid


def fixed_normalized_camera_points(
    depths: torch.Tensor,
    valid_masks: torch.Tensor,
    intrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lift base depths and robustly normalize each image's camera-space XYZ."""
    image_count, height, width = depths.shape
    xy = pixel_grid(height, width, device=depths.device, dtype=depths.dtype)
    pixels = torch.cat((xy, torch.ones_like(xy[..., :1])), -1).reshape(1, -1, 3)
    rays = torch.linalg.solve(
        intrinsics, pixels.expand(image_count, -1, -1).transpose(1, 2)
    ).transpose(1, 2)  # [N, L, 3]
    points = rays * depths.reshape(image_count, -1, 1)  # [N, L, 3]
    normalized, centers, scales = normalize_camera_points(
        points, valid_masks.reshape(image_count, -1)
    )
    return normalized.reshape(image_count, height, width, 3), centers, scales


def normalize_camera_points(
    points: torch.Tensor, valid_masks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Robustly normalize fixed [N,P,3] camera points, ignoring padded samples."""
    if points.ndim != 3 or points.shape[-1] != 3 or valid_masks.shape != points.shape[:2]:
        raise ValueError("Expected camera points [N,P,3] and valid masks [N,P]")
    flat_masks = valid_masks.bool()  # [N, P]

    valid = flat_masks & torch.isfinite(points).all(dim=-1)  # [N, P]
    has_valid = valid.any(dim=1)  # [N]

    if not has_valid.all():
        invalid_images = torch.where(~has_valid)[0].tolist()
        raise ValueError(f"Images have no valid 3D points: {invalid_images}")

    masked_points = points.masked_fill(~valid[..., None], torch.nan)  # [N, P, 3]
    centers = torch.nanmedian(masked_points, dim=1).values  # [N, 3]

    radii = torch.linalg.vector_norm(
        points - centers[:, None, :], dim=-1
    )  # [N, P]
    radii = radii.masked_fill(~valid, torch.nan)  # [N, P]

    scales = torch.nanquantile(radii, 0.9, dim=1)  # [N]
    scales = scales.clamp_min(torch.finfo(points.dtype).eps)

    normalized = (points - centers[:, None]) / scales[:, None, None]  # [N, P, 3]
    valid = flat_masks[..., None] & torch.isfinite(normalized).all(
        dim=-1, keepdim=True
    )  # [N, P, 1]
    normalized = torch.where(valid, normalized, torch.zeros_like(normalized))
    return normalized.detach(), centers.detach(), scales.detach()


class PerImageDepthMLP(nn.Module):
    """Batched independent MLPs with identity depth output.

    Five sine/cosine bands encode XYZ (33 inputs) or only Z (11 inputs).
    """

    def __init__(
        self,
        image_count: int,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        random_seed: int = 0,
        z_only: bool = False,
    ) -> None:
        super().__init__()
        generator = torch.Generator(device=device).manual_seed(random_seed)
        self.n_freqs = 5
        self.pos_enc_pts = None
        self.input_dim = 1 if z_only else 3
        # TODO: Having this many frequencies could be overkill and create remove little
        #       some of the smoothness prior.
        self.register_buffer(
            "frequencies",
            2.0 ** torch.arange(self.n_freqs, device=device, dtype=dtype),
        )
        in_dim = (2 * self.n_freqs + 1) * self.input_dim
        widths = (in_dim, 32, 32, 32, 32, 32, 1)
        weights = []
        biases = []
        for layer_index, (input_width, output_width) in enumerate(
            zip(widths[:-1], widths[1:])
        ):
            shape = (image_count, input_width, output_width)
            if layer_index == len(widths) - 2:
                weight = torch.zeros(shape, device=device, dtype=dtype)
            else:
                bound = math.sqrt(6 / (input_width + output_width))
                weight = torch.empty(shape, device=device, dtype=dtype).uniform_(
                    -bound, bound, generator=generator
                )
            weights.append(nn.Parameter(weight))
            biases.append(
                nn.Parameter(
                    torch.zeros(image_count, output_width, device=device, dtype=dtype)
                )
            )
        self.weights = nn.ParameterList(weights)
        self.biases = nn.ParameterList(biases)

    def log_correction(
        self,
        normalized_points: torch.Tensor,
        image_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return bounded log-scale corrections for ``[N,...,3]`` points."""
        encoded_points = self.apply_positional_encoding(normalized_points)
        shape = encoded_points.shape[:-1]
        hidden = encoded_points.reshape(
            shape[0], -1, encoded_points.shape[-1]
        )  # [N, L, F], F=33 for XYZ or 11 for Z
        weights = self.weights
        biases = self.biases
        if image_indices is not None:
            weights = [weight.index_select(0, image_indices) for weight in weights]
            biases = [bias.index_select(0, image_indices) for bias in biases]
        use_bfloat16 = normalized_points.is_cuda and torch.cuda.is_bf16_supported(
            including_emulation=False
        )
        precision = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if use_bfloat16 else nullcontext()
        )
        with precision:
            for weight, bias in zip(weights[:-1], biases[:-1]):
                hidden = self.layer(hidden, weight, bias)  # [N, L, 32]
            raw = (torch.bmm(hidden, weights[-1]) + biases[-1][:, None])[..., 0]
        # Keep the bounded correction and depth/residual calculations in FP32.
        return (math.log(2) * torch.tanh(raw.float())).reshape(shape)  # [N, ...]

    @staticmethod
    def layer(
        inputs: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a batched linear layer, parameter-free LayerNorm, and GELU."""
        hidden = torch.bmm(inputs, weight) + bias[:, None]
        hidden = F.layer_norm(hidden, (hidden.shape[-1],))
        return F.gelu(hidden)

    def apply_positional_encoding(self, points: torch.Tensor) -> torch.Tensor:
        """Encode XYZ or its last coordinate using the same Fourier bands."""
        if self.pos_enc_pts is None or self.pos_enc_pts.shape[:-1] != points.shape[:-1]:
            if self.input_dim == 1:
                points = points[..., 2:3]  # [N, ..., 1], normalized camera-space Z
            scaled = points.unsqueeze(-1) * self.frequencies  # [N, ..., D, 5]
            encoding = torch.cat((torch.sin(scaled), torch.cos(scaled)), dim=-1)
            encoding = encoding.flatten(start_dim=-2)  # [N, ..., D*10]
            self.pos_enc_pts = torch.cat((points, encoding), dim=-1)  # [N, ..., D*11]
        return self.pos_enc_pts

    def refine(
        self,
        base_depths: torch.Tensor,
        normalized_points: torch.Tensor,
        valid_masks: torch.Tensor,
        image_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply positive per-point scale factors bounded to 0.5x--2x."""
        refined = base_depths * torch.exp(
            self.log_correction(normalized_points, image_indices)
        )
        return torch.where(valid_masks, refined, torch.zeros_like(refined))
