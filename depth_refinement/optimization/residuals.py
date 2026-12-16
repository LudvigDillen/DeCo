"""Differentiable multi-view residuals between monocular depth maps.

Tensor dimensions follow PyTorch image convention: ``N x H x W``, where
``N`` is the image count, ``H`` is height (rows), and ``W`` is width (columns).
``P`` below denotes a manageable batch of directed image pairs and
``L = H * W`` the number of pixels at the alignment resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from depth_refinement.optimization.normals import camera_rays


@dataclass(frozen=True)
class DownsampledDepthBank:
    """Depth, validity, and intrinsics at one common alignment resolution."""

    depths: torch.Tensor  # [N, H, W]
    valid_masks: torch.Tensor  # [N, H, W]
    intrinsics: torch.Tensor  # [N, 3, 3]


@dataclass(frozen=True)
class MultiViewDepthResiduals:
    """Compact residuals from one batch of directed source-target pairs."""

    residuals: torch.Tensor  # [M], M is the total number of valid residuals
    pair_indices: torch.Tensor  # [M], row in the supplied directed_pairs tensor
    valid_counts: torch.Tensor  # [P]

    def __len__(self) -> int:
        return self.residuals.numel()


@dataclass(frozen=True)
class DirectedPairSelection:
    """Directed pairs whose valid correspondence fraction passes the threshold."""

    directed_pairs: torch.Tensor  # [Q, 2], Q accepted directed pairs
    valid_counts: torch.Tensor  # [Q]
    valid_fractions: torch.Tensor  # [Q]
    candidate_count: int
    minimum_valid_count: int
    evaluation_size: tuple[int, int]

    def __len__(self) -> int:
        return self.directed_pairs.shape[0]


def _validate_depth_bank(depths: torch.Tensor) -> tuple[int, int, int]:
    if not isinstance(depths, torch.Tensor):
        raise TypeError("depths must be a torch.Tensor")
    if depths.ndim != 3:
        raise ValueError(f"depths must have shape (N, H, W), got {tuple(depths.shape)}")
    if not depths.is_floating_point():
        raise TypeError("depths must have a floating-point dtype")
    if min(depths.shape) < 1:
        raise ValueError("depths must contain at least one image and one pixel")
    return tuple(depths.shape)


def downsample_depth_bank(
    depths: torch.Tensor,
    intrinsics: torch.Tensor,
    *,
    valid_masks: Optional[torch.Tensor] = None,
    output_size: tuple[int, int],
) -> DownsampledDepthBank:
    """Downsample an entire ``[N,H,W]`` depth bank once.

    ``output_size`` is ``(height, width)``. Invalid input pixels never
    contribute to valid output depths. Intrinsics use the same pixel-centre
    transformation as ``align_corners=False`` interpolation.
    """
    image_count, input_height, input_width = _validate_depth_bank(depths)
    if len(output_size) != 2 or min(output_size) < 1:
        raise ValueError("output_size must be a positive (height, width) pair")
    output_height, output_width = int(output_size[0]), int(output_size[1])
    if output_height > input_height or output_width > input_width:
        raise ValueError("output_size must not upsample depths")

    intrinsics = torch.as_tensor(
        intrinsics, device=depths.device, dtype=depths.dtype
    )  # [N, 3, 3]
    if intrinsics.shape != (image_count, 3, 3):
        raise ValueError(
            f"intrinsics must have shape {(image_count, 3, 3)}, got {tuple(intrinsics.shape)}"
        )

    if valid_masks is None:
        valid_masks = torch.isfinite(depths) & (depths > 0)  # [N, H, W]
    else:
        valid_masks = torch.as_tensor(valid_masks, device=depths.device)  # [N, H, W]
        if valid_masks.shape != depths.shape:
            raise ValueError(
                f"valid_masks must have shape {tuple(depths.shape)}, got {tuple(valid_masks.shape)}"
            )
        valid_masks = (
            valid_masks.bool() & torch.isfinite(depths) & (depths > 0)
        )  # [N, H, W]

    if (output_height, output_width) == (input_height, input_width):
        downsampled_depths = depths  # [N, H, W]
        downsampled_masks = valid_masks  # [N, H, W]
    else:
        depth_4d = depths[:, None]  # [N, 1, H, W]
        mask_4d = valid_masks[:, None].to(depths.dtype)  # [N, 1, H, W]
        masked_depth = torch.where(
            valid_masks[:, None], depth_4d, torch.zeros_like(depth_4d)
        )  # [N, 1, H, W]
        weighted_depth = F.interpolate(
            masked_depth,
            (output_height, output_width),
            mode="bilinear",
            align_corners=False,
        )[:, 0]  # [N, H_down, W_down]
        valid_weight = F.interpolate(
            mask_4d,
            (output_height, output_width),
            mode="bilinear",
            align_corners=False,
        )[:, 0]  # [N, H_down, W_down]
        downsampled_masks = valid_weight >= 1 - 1e-6  # [N, H_down, W_down]
        downsampled_depths = weighted_depth / valid_weight.clamp_min(
            torch.finfo(depths.dtype).eps
        )  # [N, H_down, W_down]
        downsampled_depths = torch.where(
            downsampled_masks,
            downsampled_depths,
            torch.zeros_like(downsampled_depths),
        )  # [N, H_down, W_down]

    scale_x = output_width / input_width
    scale_y = output_height / input_height
    scaled_intrinsics = intrinsics.clone()  # [N, 3, 3]
    scaled_intrinsics[:, 0, 0] *= scale_x
    scaled_intrinsics[:, 1, 1] *= scale_y
    scaled_intrinsics[:, 0, 2] = (scaled_intrinsics[:, 0, 2] + 0.5) * scale_x - 0.5
    scaled_intrinsics[:, 1, 2] = (scaled_intrinsics[:, 1, 2] + 0.5) * scale_y - 0.5

    return DownsampledDepthBank(
        depths=downsampled_depths,
        valid_masks=downsampled_masks,
        intrinsics=scaled_intrinsics,
    )


def sampled_camera_depth_residuals(
    points_target: torch.Tensor,  # [B,L,3], source points in target-camera space
    source_valid: torch.Tensor,  # [B,L]
    target_depths: torch.Tensor,  # [B,H,W], current refined depths
    target_valid: torch.Tensor,  # [B,H,W]
    target_intrinsics: torch.Tensor,  # [B,3,3], at target-bank resolution
    *,
    residual_threshold: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project arbitrary samples and return relative residuals and validity [B,L].

    Shared by dense depth alignment and EPO's sparse edge sampling. Bilinear
    interpolation requires full valid support. Invalid residuals are zero;
    fixed-size outputs preserve gradients and support compilation/CUDA capture.
    """
    if not 0 < residual_threshold < 2:
        raise ValueError("residual_threshold must be in (0, 2)")
    _, height, width = target_depths.shape
    dtype = points_target.dtype
    finite = torch.isfinite(points_target).all(-1)  # [B,L]
    points = torch.where(finite[..., None], points_target, 0)  # [B,L,3]
    z = points[..., 2]  # [B,L]
    pixels_h = points @ target_intrinsics.transpose(1, 2)  # [B,L,3]
    safe_z = torch.where(z.abs() > torch.finfo(dtype).eps, z, 1)  # [B,L]
    xy = pixels_h[..., :2] / safe_z[..., None]  # [B,L,2]
    finite = finite & torch.isfinite(xy).all(-1)
    in_bounds = (xy >= -1e-4).all(-1) & (
        (xy[..., 0] <= width - 1 + 1e-4) & (xy[..., 1] <= height - 1 + 1e-4)
    )  # [B,L]
    xy = torch.stack((xy[..., 0].clamp(0, width - 1),
                      xy[..., 1].clamp(0, height - 1)), dim=-1)  # [B,L,2]
    grid = 2 * (xy + 0.5) / xy.new_tensor((width, height)) - 1  # [B,L,2]
    grid = torch.where(torch.isfinite(grid), grid, -2)
    bank_valid = target_valid & torch.isfinite(target_depths) & (target_depths > 0)
    bank = torch.stack((torch.where(bank_valid, target_depths, 0),
                        bank_valid.to(dtype)), dim=1)  # [B,2,H,W]
    sampled = F.grid_sample(bank, grid[:, :, None], mode="bilinear",
                            padding_mode="zeros", align_corners=False)[..., 0]  # [B,2,L]
    depth = sampled[:, 0]  # [B,L]
    valid = source_valid & finite & in_bounds & (z > 0)
    valid = valid & (sampled[:, 1] >= 1 - 1e-6) & torch.isfinite(depth) & (depth > 0)
    safe_z = torch.where(valid, z, 1)  # [B,L]
    safe_depth = torch.where(valid, depth, 1)  # [B,L]
    residual = (safe_depth - safe_z) / (0.5 * (safe_depth + safe_z))  # [B,L]
    valid = valid & torch.isfinite(residual) & (residual.abs() <= residual_threshold)
    return torch.where(valid, residual, 0), valid


def _multiview_depth_residual_maps(
    depths: torch.Tensor,
    valid_masks: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_world: torch.Tensor,
    world_to_camera: torch.Tensor,
    directed_pairs: torch.Tensor,
    *,
    residual_threshold: float = 0.1,
    rays: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create dense residual and validity maps for one directed-pair batch.

    Inputs are already at the desired alignment resolution. In the optimizer,
    pass the current affine-refined bank, e.g. ``depths0 * alpha + beta``.
    Call this function with a small pair batch rather than all ``N*N`` pairs at
    once; its largest intermediates scale as ``P*H*W``, not ``N*N*H*W``.

    The residual is

    ``(target_depth - projected_depth) / (0.5 * (target_depth + projected_depth))``.

    The private dense return keeps the projection and masking logic shared by
    residual optimization and viewgraph construction. ``rays`` is an optional
    fixed ``[N,H,W,3]`` camera-ray bank at this depth resolution.
    """
    image_count, height, width = _validate_depth_bank(depths)
    device, dtype = depths.device, depths.dtype
    if not 0 < residual_threshold < 2:
        raise ValueError("residual_threshold must be in (0, 2)")

    valid_masks = torch.as_tensor(valid_masks, device=device)  # [N, H, W]
    if valid_masks.shape != depths.shape:
        raise ValueError(
            f"valid_masks must have shape {tuple(depths.shape)}, got {tuple(valid_masks.shape)}"
        )
    valid_masks = (
        valid_masks.bool() & torch.isfinite(depths) & (depths > 0)
    )  # [N, H, W]
    safe_depths = torch.where(
        valid_masks, depths, torch.ones_like(depths)
    )  # [N, H, W]

    intrinsics = torch.as_tensor(intrinsics, device=device, dtype=dtype)  # [N, 3, 3]
    camera_to_world = torch.as_tensor(
        camera_to_world, device=device, dtype=dtype
    )  # [N, 4, 4]
    world_to_camera = torch.as_tensor(
        world_to_camera, device=device, dtype=dtype
    )  # [N, 4, 4]
    if intrinsics.shape != (image_count, 3, 3):
        raise ValueError("intrinsics must have shape (N, 3, 3)")
    if camera_to_world.shape != (image_count, 4, 4):
        raise ValueError("camera_to_world must have shape (N, 4, 4)")
    if world_to_camera.shape != (image_count, 4, 4):
        raise ValueError("world_to_camera must have shape (N, 4, 4)")

    directed_pairs = torch.as_tensor(
        directed_pairs, device=device, dtype=torch.long
    )  # [P, 2]
    if directed_pairs.ndim != 2 or directed_pairs.shape[1] != 2:
        raise ValueError("directed_pairs must have shape (P, 2)")
    if directed_pairs.shape[0] == 0:
        empty_residuals = depths.reshape(-1)[:0].reshape(0, height * width)  # [0, L]
        empty_valid = torch.empty(
            (0, height * width), device=device, dtype=torch.bool
        )  # [0, L]
        return empty_residuals, empty_valid
    if directed_pairs.min().item() < 0 or directed_pairs.max().item() >= image_count:
        raise ValueError("directed_pairs contains an image index outside [0, N)")

    source_indices = directed_pairs[:, 0]  # [P]
    target_indices = directed_pairs[:, 1]  # [P]
    pair_count = directed_pairs.shape[0]
    pixel_count = height * width

    source_depths = safe_depths.index_select(0, source_indices)  # [P, H, W]
    target_depths = safe_depths.index_select(0, target_indices)  # [P, H, W]
    source_masks = valid_masks.index_select(0, source_indices)  # [P, H, W]
    target_masks = valid_masks.index_select(0, target_indices)  # [P, H, W]
    target_intrinsics = intrinsics.index_select(0, target_indices)  # [P, 3, 3]
    if rays is None:
        rays = camera_rays(intrinsics, height, width)  # [N, H, W, 3]
    if (
        rays.shape != (image_count, height, width, 3)
        or rays.device != device
        or rays.dtype != dtype
    ):
        raise ValueError(
            "rays must have shape [N,H,W,3] and match the depth device/dtype"
        )
    source_rays = rays.reshape(image_count, pixel_count, 3).index_select(
        0, source_indices
    )  # [P, L, 3]
    points_source = source_rays * source_depths.reshape(
        pair_count, pixel_count, 1
    )  # [P, L, 3]

    # This composes source-camera -> world -> target-camera without storing a
    # separate [P,L,3] world-space point tensor.
    target_from_source = world_to_camera.index_select(
        0, target_indices
    ) @ camera_to_world.index_select(0, source_indices)  # [P, 4, 4]
    points_target = (
        points_source @ target_from_source[:, :3, :3].transpose(1, 2)
        + target_from_source[:, None, :3, 3]
    )  # [P, L, 3]
    return sampled_camera_depth_residuals(
        points_target, source_masks.reshape(pair_count, pixel_count),
        target_depths, target_masks, target_intrinsics,
        residual_threshold=residual_threshold,
    )


def multiview_depth_residuals(
    depths: torch.Tensor,
    valid_masks: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_world: torch.Tensor,
    world_to_camera: torch.Tensor,
    directed_pairs: torch.Tensor,
    *,
    residual_threshold: float = 0.1,
    rays: torch.Tensor | None = None,
) -> MultiViewDepthResiduals:
    """Return compact residuals for a batch of directed image pairs.

    Inputs are already at the desired alignment resolution. In the optimizer,
    pass the current affine-refined bank, e.g. ``depths0 * alpha + beta``.
    Use a small pair batch: large intermediates scale as ``P*H*W``. Pass a
    precomputed ray bank when repeatedly evaluating the same intrinsics/grid.
    """
    raw_residual, valid = _multiview_depth_residual_maps(
        depths,
        valid_masks,
        intrinsics,
        camera_to_world,
        world_to_camera,
        directed_pairs,
        residual_threshold=residual_threshold,
        rays=rays,
    )  # each [P, L]
    pair_count, pixel_count = valid.shape
    local_pair_indices = torch.arange(
        pair_count, device=depths.device, dtype=torch.long
    )[:, None].expand(-1, pixel_count)  # [P, L], view
    return MultiViewDepthResiduals(
        residuals=raw_residual[valid],  # [M]
        pair_indices=local_pair_indices[valid],  # [M]
        valid_counts=valid.sum(dim=1),  # [P]
    )


def should_update_directed_pairs(
    iteration: int,
    update_interval: int = 100,
) -> bool:
    """Return whether the viewgraph should be recomputed at this iteration."""
    if iteration < 0:
        raise ValueError("iteration must be non-negative")
    if update_interval < 1:
        raise ValueError("update_interval must be positive")
    return iteration % update_interval == 0


@torch.no_grad()
def calculate_directed_pairs(
    depths: torch.Tensor,
    valid_masks: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_world: torch.Tensor,
    world_to_camera: torch.Tensor,
    *,
    minimum_valid_fraction: float = 0.25,
    residual_threshold: float = 0.1,
    evaluation_size: Optional[tuple[int, int]] = None,
    pair_batch_size: int = 16,
    rays: torch.Tensor | None = None,
) -> DirectedPairSelection:
    """Evaluate every non-self image direction and retain overlapping pairs.

    A candidate ``source -> target`` pair is accepted when at least
    ``minimum_valid_fraction`` of all pixels at the evaluation resolution pass
    exactly the validity checks in :func:`multiview_depth_residuals`.

    ``depths`` should contain the current affine-refined depth maps. Pass a
    smaller ``evaluation_size=(H_pair, W_pair)`` to reduce the cost of the
    all-pairs check. Candidates are processed in chunks so large intermediates
    scale as ``pair_batch_size * H_pair * W_pair``. Optional ``rays`` must be
    on the evaluation grid; otherwise they are computed once for this call.
    """
    image_count, height, width = _validate_depth_bank(depths)
    if not 0 < minimum_valid_fraction <= 1:
        raise ValueError("minimum_valid_fraction must be in (0, 1]")
    if pair_batch_size < 1:
        raise ValueError("pair_batch_size must be positive")

    if evaluation_size is not None and tuple(evaluation_size) != (height, width):
        evaluation_bank = downsample_depth_bank(
            depths,
            intrinsics,
            valid_masks=valid_masks,
            output_size=evaluation_size,
        )
        evaluation_depths = evaluation_bank.depths  # [N, H_pair, W_pair]
        evaluation_masks = evaluation_bank.valid_masks  # [N, H_pair, W_pair]
        evaluation_intrinsics = evaluation_bank.intrinsics  # [N, 3, 3]
    else:
        evaluation_depths = depths  # [N, H_pair, W_pair]
        evaluation_masks = torch.as_tensor(
            valid_masks, device=depths.device
        )  # [N, H_pair, W_pair]
        evaluation_intrinsics = torch.as_tensor(
            intrinsics, device=depths.device, dtype=depths.dtype
        )  # [N, 3, 3]

    evaluation_height, evaluation_width = evaluation_depths.shape[-2:]
    evaluation_size = (evaluation_height, evaluation_width)
    if rays is None:
        rays = camera_rays(evaluation_intrinsics, evaluation_height, evaluation_width)
    pixel_count = evaluation_height * evaluation_width
    minimum_valid_count = int(
        torch.ceil(
            torch.tensor(minimum_valid_fraction * pixel_count, dtype=torch.float64)
        ).item()
    )

    image_indices = torch.arange(
        image_count, device=depths.device, dtype=torch.long
    )  # [N]
    source_grid = image_indices[:, None].expand(-1, image_count)  # [N, N], view
    target_grid = image_indices[None, :].expand(image_count, -1)  # [N, N], view
    non_self = source_grid != target_grid  # [N, N]
    all_candidates = torch.stack(
        (source_grid[non_self], target_grid[non_self]), dim=1
    )  # [N*(N-1), 2]

    candidate_valid_counts = []
    for start in range(0, len(all_candidates), pair_batch_size):
        candidate_batch = all_candidates[start : start + pair_batch_size]  # [P, 2]
        _, batch_valid = _multiview_depth_residual_maps(
            evaluation_depths,
            evaluation_masks,
            evaluation_intrinsics,
            camera_to_world,
            world_to_camera,
            candidate_batch,
            residual_threshold=residual_threshold,
            rays=rays,
        )  # each [P, L]
        candidate_valid_counts.append(batch_valid.sum(dim=1))  # [P]

    if candidate_valid_counts:
        valid_counts = torch.cat(candidate_valid_counts)  # [N*(N-1)]
    else:
        valid_counts = torch.empty(0, device=depths.device, dtype=torch.long)  # [0]
    accepted = valid_counts >= minimum_valid_count  # [N*(N-1)]
    valid_fractions = valid_counts.to(depths.dtype) / pixel_count  # [N*(N-1)]

    return DirectedPairSelection(
        directed_pairs=all_candidates[accepted],  # [Q, 2]
        valid_counts=valid_counts[accepted],  # [Q]
        valid_fractions=valid_fractions[accepted],  # [Q]
        candidate_count=len(all_candidates),
        minimum_valid_count=minimum_valid_count,
        evaluation_size=evaluation_size,
    )
