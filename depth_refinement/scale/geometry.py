"""Two-view triangulation and geometric filtering for matched image pairs."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from depth_refinement.data import DepthFrame
from depth_refinement.scale.features import PairFeatureMatches


@dataclass(frozen=True)
class GeometryFilterCounts:
    input_matches: int
    finite_triangulations: int
    positive_depth: int
    reprojection: int
    triangulation_angle: int


@dataclass(frozen=True)
class TriangulatedPair:
    """Geometry for every input match; ``valid_mask`` selects the survivors."""

    feature_matches: PairFeatureMatches
    points_world: np.ndarray
    depths_a: np.ndarray
    depths_b: np.ndarray
    reprojection_errors_a: np.ndarray
    reprojection_errors_b: np.ndarray
    triangulation_angles_degrees: np.ndarray
    valid_mask: np.ndarray
    counts: GeometryFilterCounts
    processing_seconds: float

    def __len__(self) -> int:
        return self.counts.triangulation_angle


def _camera_rays(points_xy: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    pixels_h = np.column_stack((points_xy, np.ones(len(points_xy))))
    return np.linalg.solve(intrinsics, pixels_h.T).T


def _triangulate(
    rays_a: np.ndarray,
    rays_b: np.ndarray,
    world_to_camera_a: np.ndarray,
    world_to_camera_b: np.ndarray,
) -> np.ndarray:
    """Batched linear DLT triangulation in world coordinates."""
    if len(rays_a) == 0:
        return np.empty((0, 3), dtype=np.float64)

    projection_a = world_to_camera_a[:3]
    projection_b = world_to_camera_b[:3]
    normalized_a = rays_a[:, :2] / rays_a[:, 2:3]
    normalized_b = rays_b[:, :2] / rays_b[:, 2:3]
    equations = np.empty((len(rays_a), 4, 4), dtype=np.float64)
    equations[:, 0] = normalized_a[:, 0, None] * projection_a[2] - projection_a[0]
    equations[:, 1] = normalized_a[:, 1, None] * projection_a[2] - projection_a[1]
    equations[:, 2] = normalized_b[:, 0, None] * projection_b[2] - projection_b[0]
    equations[:, 3] = normalized_b[:, 1, None] * projection_b[2] - projection_b[1]

    homogeneous = np.linalg.svd(equations, full_matrices=False)[2][:, -1]
    points_world = np.full((len(rays_a), 3), np.nan, dtype=np.float64)
    finite = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 3]) > 1e-12)
    points_world[finite] = homogeneous[finite, :3] / homogeneous[finite, 3, None]
    return points_world


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def _reproject(
    points_camera: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    pixels_h = points_camera @ intrinsics.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return pixels_h[:, :2] / pixels_h[:, 2:3]


def triangulate_and_filter_pair(
    feature_matches: PairFeatureMatches,
    frame_a: DepthFrame,
    frame_b: DepthFrame,
    *,
    max_reprojection_error: float = 2.0,
    min_triangulation_angle_degrees: float = 5.0,
) -> TriangulatedPair:
    """Triangulate, then apply finite, cheirality, reprojection and angle filters."""
    start = time.perf_counter()
    pair = feature_matches.pair
    if pair.image_id_a != frame_a.image_id or pair.image_id_b != frame_b.image_id:
        raise ValueError("Feature-match pair and frames do not agree")
    if max_reprojection_error <= 0:
        raise ValueError("max_reprojection_error must be positive")
    if not 0 <= min_triangulation_angle_degrees <= 180:
        raise ValueError("min_triangulation_angle_degrees must be in [0, 180]")

    rays_a = _camera_rays(feature_matches.points_a_xy, frame_a.intrinsics)
    rays_b = _camera_rays(feature_matches.points_b_xy, frame_b.intrinsics)
    points_world = _triangulate(
        rays_a,
        rays_b,
        frame_a.world_to_camera,
        frame_b.world_to_camera,
    )
    points_camera_a = _transform_points(frame_a.world_to_camera, points_world)
    points_camera_b = _transform_points(frame_b.world_to_camera, points_world)
    depths_a = points_camera_a[:, 2]
    depths_b = points_camera_b[:, 2]

    finite = np.isfinite(points_world).all(axis=1)
    positive = finite & np.isfinite(depths_a) & np.isfinite(depths_b)
    positive &= (depths_a > 0) & (depths_b > 0)

    reprojection_a = _reproject(points_camera_a, frame_a.intrinsics)
    reprojection_b = _reproject(points_camera_b, frame_b.intrinsics)
    errors_a = np.linalg.norm(reprojection_a - feature_matches.points_a_xy, axis=1)
    errors_b = np.linalg.norm(reprojection_b - feature_matches.points_b_xy, axis=1)
    reprojection = positive & np.isfinite(errors_a) & np.isfinite(errors_b)
    reprojection &= (errors_a <= max_reprojection_error) & (
        errors_b <= max_reprojection_error
    )

    rays_world_a = rays_a @ frame_a.camera_to_world[:3, :3].T
    rays_world_b = rays_b @ frame_b.camera_to_world[:3, :3].T
    rays_world_a /= np.linalg.norm(rays_world_a, axis=1, keepdims=True)
    rays_world_b /= np.linalg.norm(rays_world_b, axis=1, keepdims=True)
    cosines = np.clip(np.sum(rays_world_a * rays_world_b, axis=1), -1.0, 1.0)
    angles = np.degrees(np.arccos(cosines))
    valid = reprojection & np.isfinite(angles)
    valid &= angles >= min_triangulation_angle_degrees

    counts = GeometryFilterCounts(
        input_matches=len(feature_matches),
        finite_triangulations=int(finite.sum()),
        positive_depth=int(positive.sum()),
        reprojection=int(reprojection.sum()),
        triangulation_angle=int(valid.sum()),
    )
    return TriangulatedPair(
        feature_matches=feature_matches,
        points_world=points_world,
        depths_a=depths_a,
        depths_b=depths_b,
        reprojection_errors_a=errors_a,
        reprojection_errors_b=errors_b,
        triangulation_angles_degrees=angles,
        valid_mask=valid,
        counts=counts,
        processing_seconds=time.perf_counter() - start,
    )
