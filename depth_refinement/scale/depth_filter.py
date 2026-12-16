"""Monocular-depth sampling and filtering for triangulated image pairs."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from depth_refinement.data import DepthFrame
from depth_refinement.scale.geometry import TriangulatedPair


@dataclass(frozen=True)
class DepthFilterCounts:
    geometric: int
    in_bounds: int
    valid_mask: int
    finite_depth: int
    depth_range: int


@dataclass(frozen=True)
class DepthFilteredPair:
    """Sampled depths for every match; ``valid_mask`` selects the survivors."""

    triangulated_pair: TriangulatedPair
    monocular_depths_a: np.ndarray
    monocular_depths_b: np.ndarray
    valid_mask: np.ndarray
    counts: DepthFilterCounts
    processing_seconds: float

    def __len__(self) -> int:
        return self.counts.depth_range


def resolve_torch_device(device: str | torch.device = "auto") -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA depth sampling requested, but CUDA is unavailable")
    return resolved


def _sample_bilinear(
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    points_xy: np.ndarray,
    device: str | torch.device = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample depth and mask together using Torch bilinear grid sampling."""
    height, width = depth_m.shape
    sampling_device = resolve_torch_device(device)
    with torch.inference_mode():
        depth = torch.as_tensor(depth_m, dtype=torch.float32, device=sampling_device)
        mask = torch.as_tensor(valid_mask, dtype=torch.float32, device=sampling_device)
        depth_and_mask = torch.stack((depth, mask)).unsqueeze(0)
        points = torch.tensor(points_xy, dtype=torch.float32, device=sampling_device)

        finite = torch.isfinite(points).all(dim=1)
        safe_points = torch.where(finite[:, None], points, torch.zeros_like(points))
        x, y = safe_points.unbind(dim=1)
        in_bounds = finite & (x >= 0) & (x <= width - 1)
        in_bounds &= (y >= 0) & (y <= height - 1)

        # align_corners=False maps pixel centre (x, y) to this normalized grid.
        grid_x = 2 * (x + 0.5) / width - 1
        grid_y = 2 * (y + 0.5) / height - 1
        grid = torch.stack((grid_x, grid_y), dim=1).reshape(1, 1, -1, 2)
        sampled = F.grid_sample(
            depth_and_mask,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )[0, :, 0]
        sampled_depth = sampled[0].masked_fill(~in_bounds, torch.nan)
        sampled_valid = in_bounds & (sampled[1] >= 1 - 1e-6)

    return (
        sampled_depth.cpu().numpy(),
        sampled_valid.cpu().numpy(),
        in_bounds.cpu().numpy(),
    )


def sample_and_filter_pair_depths(
    triangulated_pair: TriangulatedPair,
    frame_a: DepthFrame,
    frame_b: DepthFrame,
    *,
    min_depth_m: float = 2.0,
    max_depth_m: float = 15.0,
    device: str | torch.device = "auto",
) -> DepthFilteredPair:
    """Bilinearly sample both depth maps and retain their trusted interval."""
    start = time.perf_counter()
    pair = triangulated_pair.feature_matches.pair
    if pair.image_id_a != frame_a.image_id or pair.image_id_b != frame_b.image_id:
        raise ValueError("Triangulated pair and frames do not agree")
    if not np.isfinite(min_depth_m) or min_depth_m < 0:
        raise ValueError("min_depth_m must be non-negative and finite")
    if not np.isfinite(max_depth_m) or max_depth_m <= min_depth_m:
        raise ValueError("max_depth_m must be finite and greater than min_depth_m")

    depth_a, mask_a = frame_a.load_depth()
    depth_b, mask_b = frame_b.load_depth()
    points_a = triangulated_pair.feature_matches.points_a_xy
    points_b = triangulated_pair.feature_matches.points_b_xy
    sampling_device = resolve_torch_device(device)
    sampled_a, valid_a, in_bounds_a = _sample_bilinear(
        depth_a, mask_a, points_a, sampling_device
    )
    sampled_b, valid_b, in_bounds_b = _sample_bilinear(
        depth_b, mask_b, points_b, sampling_device
    )

    geometric = triangulated_pair.valid_mask
    in_bounds = geometric & in_bounds_a & in_bounds_b
    valid = in_bounds & valid_a & valid_b
    finite = valid & np.isfinite(sampled_a) & np.isfinite(sampled_b)
    depth_range = finite.copy()
    depth_range &= (sampled_a >= min_depth_m) & (sampled_a <= max_depth_m)
    depth_range &= (sampled_b >= min_depth_m) & (sampled_b <= max_depth_m)

    counts = DepthFilterCounts(
        geometric=int(geometric.sum()),
        in_bounds=int(in_bounds.sum()),
        valid_mask=int(valid.sum()),
        finite_depth=int(finite.sum()),
        depth_range=int(depth_range.sum()),
    )
    return DepthFilteredPair(
        triangulated_pair=triangulated_pair,
        monocular_depths_a=sampled_a,
        monocular_depths_b=sampled_b,
        valid_mask=depth_range,
        counts=counts,
        processing_seconds=time.perf_counter() - start,
    )
