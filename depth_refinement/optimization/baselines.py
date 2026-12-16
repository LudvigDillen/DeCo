"""Per-image scalar depth corrections used as lightweight baselines."""

from __future__ import annotations

import torch
from torch import nn


class PerImageDepthAffine(nn.Module):
    """Apply a per-image affine correction in depth or inverse depth.

    ``baseline-scale`` fixes the shift at zero. ``baseline-inverse-affine``
    uses ``1/depth' = scale/depth + shift``. All modes start at identity.
    """

    def __init__(
        self,
        image_count: int,
        parameterization: str,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if image_count < 1:
            raise ValueError("image_count must be positive")
        if parameterization not in {
            "baseline-scale", "baseline-affine", "baseline-inverse-affine"
        }:
            raise ValueError("Unknown baseline parameterization: " + parameterization)
        self.parameterization = parameterization
        self.log_scales = nn.Parameter(torch.zeros(image_count, device=device, dtype=dtype))
        if parameterization != "baseline-scale":
            self.shifts = nn.Parameter(torch.zeros(image_count, device=device, dtype=dtype))
        else:
            self.register_buffer("shifts", torch.zeros(image_count, device=device, dtype=dtype))

    @property
    def scales(self) -> torch.Tensor:
        return self.log_scales.exp()  # [N], strictly positive

    def refine(
        self, base_depths: torch.Tensor, valid_masks: torch.Tensor
    ) -> torch.Tensor:
        """Return corrected depths on the original pixel grid, ``[N,H,W]``."""
        if base_depths.ndim != 3 or base_depths.shape != valid_masks.shape:
            raise ValueError("base_depths and valid_masks must both be [N,H,W]")
        if base_depths.shape[0] != self.log_scales.numel():
            raise ValueError("Expected one scale per depth map")
        valid = valid_masks & torch.isfinite(base_depths) & (base_depths > 0)
        safe_depths = torch.where(valid, base_depths, torch.zeros_like(base_depths))
        if self.parameterization == "baseline-inverse-affine":
            denominator = (
                self.scales[:, None, None]
                + self.shifts[:, None, None] * safe_depths
            )
            valid = valid & torch.isfinite(denominator) & (
                denominator > torch.finfo(base_depths.dtype).eps
            )
            safe_denominator = torch.where(valid, denominator, torch.ones_like(denominator))
            corrected = safe_depths / safe_denominator
            valid = valid & torch.isfinite(corrected)
        else:
            corrected = self.scales[:, None, None] * safe_depths
            if self.parameterization == "baseline-affine":
                corrected = corrected + self.shifts[:, None, None]
        return torch.where(valid, corrected, torch.zeros_like(corrected))

    def identity_penalty(
        self, base_depths: torch.Tensor, valid_masks: torch.Tensor
    ) -> torch.Tensor:
        """Penalize scale error and each shift's relative effect on valid depths."""
        valid = valid_masks & torch.isfinite(base_depths) & (base_depths > 0)
        if not valid.any():
            raise ValueError("Identity penalty needs at least one valid depth")
        scale_penalty = (self.scales[:, None, None] - 1).square()
        scale_penalty = scale_penalty.expand_as(base_depths)[valid].mean()
        if self.parameterization == "baseline-scale":
            return scale_penalty
        safe_depths = torch.where(valid, base_depths, torch.ones_like(base_depths))
        if self.parameterization == "baseline-inverse-affine":
            relative_shift = self.shifts[:, None, None] * safe_depths
        else:
            relative_shift = self.shifts[:, None, None] / safe_depths
        return scale_penalty + relative_shift.expand_as(base_depths)[valid].square().mean()
