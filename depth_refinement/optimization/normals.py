"""Camera-space surface-normal preservation for depth refinement."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from depth_refinement.optimization.sampling import pixel_grid


def load_moge_reference_normals(
    path: Path,
    valid_mask: torch.Tensor,
    rays: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load cached camera-space normals onto the optimization grid (one image)."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing MoGe normal map: {path}. Generate the cache with "
            "datasets/build_moge_cache.py --save_normals first."
        )
    with np.load(path) as cached:
        normals = torch.as_tensor(
            cached["normal"], device=rays.device, dtype=rays.dtype
        )  # [H, W, 3]
    if normals.shape != (*valid_mask.shape[-2:], 3):
        raise ValueError(f"Normal/depth resolution mismatch: {path}")
    valid = valid_mask & torch.isfinite(normals).all(dim=-1)[None]  # [1, H, W]
    valid &= torch.linalg.vector_norm(normals, dim=-1)[None] > 1e-6
    normals = torch.where(valid[0, ..., None], normals, 0)  # [H, W, 3]
    normals = F.interpolate(
        normals.permute(2, 0, 1)[None], size=rays.shape[1:3],
        mode="bilinear", align_corners=False,
    ).permute(0, 2, 3, 1)  # [1, H_opt, W_opt, 3]
    valid = F.interpolate(
        valid[:, None].to(rays.dtype), size=rays.shape[1:3],
        mode="bilinear", align_corners=False,
    )[:, 0] >= 1 - 1e-6  # [1, H_opt, W_opt]
    lengths = torch.linalg.vector_norm(normals, dim=-1)  # [1, H_opt, W_opt]
    valid &= lengths > 1e-6
    normals = normals / lengths.clamp_min(1e-6)[..., None]
    # Match depth_normals' winding: normals point along, not against, the ray.
    normals = torch.where((normals * rays).sum(-1)[..., None] < 0, -normals, normals)
    normals = torch.where(valid[..., None], normals, 0)
    return normals[:, 1:-1, 1:-1].detach(), valid[:, 1:-1, 1:-1]


def camera_rays(
    intrinsics: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Return one unnormalized camera ray per pixel."""
    image_count = intrinsics.shape[0]
    xy = pixel_grid(height, width, device=intrinsics.device, dtype=intrinsics.dtype)
    pixels = torch.cat((xy, torch.ones_like(xy[..., :1])), -1)  # [H,W,3]
    pixels = pixels.reshape(1, height * width, 3).expand(
        image_count, -1, -1
    )  # [N, L, 3]
    rays = torch.linalg.solve(intrinsics, pixels.transpose(1, 2)).transpose(
        1, 2
    )  # [N, L, 3]
    return rays.reshape(image_count, height, width, 3)  # [N, H, W, 3]


def depth_normals(
    depths: torch.Tensor,
    valid_masks: torch.Tensor,
    rays: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate central-difference normals at valid interior pixels."""
    valid = valid_masks & torch.isfinite(depths) & (depths > 0)  # [N, H, W]
    safe_depths = torch.where(valid, depths, torch.zeros_like(depths))
    points = safe_depths[..., None] * rays  # [N, H, W, 3]
    tangent_x = points[:, 1:-1, 2:] - points[:, 1:-1, :-2]  # [N, H-2, W-2, 3]
    tangent_y = points[:, 2:, 1:-1] - points[:, :-2, 1:-1]  # [N, H-2, W-2, 3]
    cross = torch.linalg.cross(tangent_x, tangent_y, dim=-1)  # [N, H-2, W-2, 3]
    lengths = torch.linalg.vector_norm(cross, dim=-1)  # [N, H-2, W-2]

    normal_valid = (  # [N, H-2, W-2]
        valid[:, 1:-1, 1:-1]
        & valid[:, 1:-1, 2:]
        & valid[:, 1:-1, :-2]
        & valid[:, 2:, 1:-1]
        & valid[:, :-2, 1:-1]
        & torch.isfinite(cross).all(dim=-1)
        & (lengths > torch.finfo(depths.dtype).eps)
    )
    normals = cross / lengths.clamp_min(torch.finfo(depths.dtype).eps)[..., None]
    normals = torch.where(normal_valid[..., None], normals, torch.zeros_like(normals))
    return normals, normal_valid


def normal_depth_continuity_mask(
    depths: torch.Tensor,
    valid_masks: torch.Tensor,
    max_relative_jump: float = 0.05,
) -> torch.Tensor:
    """Keep interior stencils whose four neighbors agree with the center depth.

    Evaluate once on the original optimization-grid depths. Zero disables the
    discontinuity filter, but still excludes invalid depth neighborhoods.
    """
    valid = valid_masks & torch.isfinite(depths) & (depths > 0)  # [N, H, W]
    stencil_valid = (  # [N, H-2, W-2]
        valid[:, 1:-1, 1:-1]
        & valid[:, 1:-1, 2:] & valid[:, 1:-1, :-2]
        & valid[:, 2:, 1:-1] & valid[:, :-2, 1:-1]
    )
    if max_relative_jump == 0:
        return stencil_valid
    center = depths[:, 1:-1, 1:-1]  # [N, H-2, W-2]
    neighbors = torch.stack((
        depths[:, 1:-1, 2:], depths[:, 1:-1, :-2],
        depths[:, 2:, 1:-1], depths[:, :-2, 1:-1],
    ), dim=-1)  # [N, H-2, W-2, 4]
    relative_jump = (neighbors - center[..., None]).abs() / center.clamp_min(
        torch.finfo(depths.dtype).eps
    )[..., None]  # [N, H-2, W-2, 4]
    return stencil_valid & (relative_jump <= max_relative_jump).all(dim=-1)


def normal_preservation_loss(
    depths: torch.Tensor,
    valid_masks: torch.Tensor,
    rays: torch.Tensor,
    reference_normals: torch.Tensor,
    reference_valid: torch.Tensor,
) -> torch.Tensor:
    """Mean cosine distance from fixed reference surface normals."""
    normals, current_valid = depth_normals(depths, valid_masks, rays)
    normal_valid = current_valid & reference_valid  # [N, H-2, W-2]
    cosine = (normals * reference_normals).sum(dim=-1).clamp(-1, 1)
    losses = torch.where(normal_valid, 1 - cosine, torch.zeros_like(cosine))
    return losses.sum() / normal_valid.sum().clamp_min(1)
