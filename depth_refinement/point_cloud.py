"""Shared helpers for lifting monocular depth maps into world-space clouds."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from depth_refinement.data import CameraPose, DepthFrame, DepthScene, PoseSet
    from depth_refinement.optimization.optimizer import DepthRefinementResult


def refine_depth_map(
    frame: DepthFrame,
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    depth_refinement: DepthRefinementResult,
    *,
    device: str | torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply either refinement model and return the existing NumPy format."""
    if str(device) == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    refined_depth, refined_valid = depth_refinement.refine_map(
        frame.image_id,
        torch.as_tensor(depth_m),
        torch.as_tensor(valid_mask),
        torch.tensor(frame.intrinsics),
        device=device,
    )
    return (
        refined_depth.detach().cpu().numpy().astype(np.float32, copy=False),
        refined_valid.detach().cpu().numpy(),
    )


def lift_depth_to_world(
    frame: DepthFrame,
    pose: CameraPose,
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    stride: int,
    max_depth: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lift sampled camera-z depth to world coordinates."""
    return lift_depth_array_to_world(
        depth_m,
        valid_mask,
        frame.intrinsics,
        pose.camera_to_world,
        stride=stride,
        max_depth=max_depth,
    )


def lift_depth_array_to_world(
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    intrinsics: np.ndarray,
    camera_to_world: np.ndarray,
    *,
    stride: int,
    max_depth: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lift a camera-z depth array without requiring a full frame object."""
    height, width = depth_m.shape
    rows = np.arange(0, height, stride, dtype=np.int32)
    columns = np.arange(0, width, stride, dtype=np.int32)
    grid_x, grid_y = np.meshgrid(columns, rows)
    sampled_depth = depth_m[np.ix_(rows, columns)]
    sampled_valid = valid_mask[np.ix_(rows, columns)].copy()
    sampled_valid &= np.isfinite(sampled_depth)
    sampled_valid &= (sampled_depth > 0) & (sampled_depth <= max_depth)

    z = sampled_depth[sampled_valid]
    x = (grid_x[sampled_valid] - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (grid_y[sampled_valid] - intrinsics[1, 2]) * z / intrinsics[1, 1]
    points_camera = np.column_stack((x, y, z))

    points_world = (
        points_camera @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    ).astype(np.float32)
    return points_world, grid_y[sampled_valid], grid_x[sampled_valid]


def collect_lifted_points(
    scene: DepthScene,
    poses: PoseSet,
    *,
    stride: int,
    max_depth: float,
    depth_refinement: DepthRefinementResult | None = None,
    refinement_device: str | torch.device = "cpu",
    keep_depths_loaded: bool = False,
) -> np.ndarray:
    """Collect one combined world-space point cloud from every scene frame."""
    if stride < 1:
        raise ValueError("stride must be positive")
    if max_depth <= 0:
        raise ValueError("max_depth must be positive")
    if set(poses.by_image_id) != set(scene.frames):
        raise ValueError("Pose set does not cover the scene frames")

    point_parts = []
    for frame in scene:
        depth_m, valid_mask = frame.load_depth()
        if depth_refinement is not None:
            depth_m, valid_mask = refine_depth_map(
                frame,
                depth_m,
                valid_mask,
                depth_refinement,
                device=refinement_device,
            )
        points_world, _, _ = lift_depth_to_world(
            frame,
            poses[frame.image_id],
            depth_m,
            valid_mask,
            stride=stride,
            max_depth=max_depth,
        )
        point_parts.append(points_world)
        if not keep_depths_loaded:
            frame.unload_depth()

    if not point_parts:
        return np.empty((0, 3), dtype=np.float32)
    return np.concatenate(point_parts, axis=0)
