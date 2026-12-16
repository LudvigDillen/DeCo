"""Rerun visualization for raw monocular depth under supplied poses.

Data loading and depth inference live in :mod:`depth_refinement.data`; this
module only knows how to lift and display an already loaded scene. Keeping the
Rerun dependency here also lets the loader be imported in non-visual programs.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
from PIL import Image

from depth_refinement.entropy import compute_global_entropy
from depth_refinement.point_cloud import (
    lift_depth_array_to_world,
    lift_depth_to_world,
    refine_depth_map,
)

if TYPE_CHECKING:
    from depth_refinement.data import (
        CameraPose,
        DepthFrame,
        DepthScene,
        PoseSet,
    )
    from depth_refinement.optimization.optimizer import (
        DepthOptimizationHistory,
        DepthRefinementResult,
    )


_LOGGER = logging.getLogger(__name__)
_ENTITY_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _rerun_modules():
    try:
        import rerun as rr
        import rerun.blueprint as rrb
    except ImportError as error:
        raise RuntimeError(
            "Install rerun-sdk in the active environment to visualize the reconstruction."
        ) from error
    return rr, rrb


def _blueprint(rrb, depth_name: str, timeline: str):
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="world", name=f"{depth_name} in pose frame"),
            rrb.Vertical(
                rrb.Spatial2DView(origin="frame/rgb", name="RGB"),
                rrb.Spatial2DView(origin="frame/depth", name=depth_name),
                row_shares=[1, 1],
            ),
            column_shares=[2, 1],
        ),
        rrb.TimePanel(expanded=True, timeline=timeline),
    )


def _log_optimization_history(
    rr,
    scene: DepthScene,
    poses: PoseSet,
    history: DepthOptimizationHistory,
    *,
    point_stride: int,
    max_depth: float,
    max_frames: Optional[int],
) -> None:
    """Log low-resolution depth-bank snapshots on their own timeline."""
    height, width = history.snapshots[0].depths.shape[-2:]
    frames = [scene.frames[image_id] for image_id in history.image_ids]
    if max_frames is not None:
        frames = frames[:max_frames]
    resized_rgb = []
    for frame in frames:
        with Image.open(frame.rgb_path) as image:
            resized_rgb.append(
                np.asarray(
                    image.convert("RGB").resize(
                        (width, height), Image.Resampling.BILINEAR
                    )
                )
            )

    masks = history.valid_masks.numpy()
    intrinsics = history.intrinsics.numpy()
    for snapshot in history.snapshots:
        rr.set_time("optimization_iteration", sequence=snapshot.iteration)
        depth_bank = snapshot.depths.numpy()
        point_parts = []
        color_parts = []
        for image_index, frame in enumerate(frames):
            points, rows, columns = lift_depth_array_to_world(
                depth_bank[image_index],
                masks[image_index],
                intrinsics[image_index],
                poses[frame.image_id].camera_to_world,
                stride=point_stride,
                max_depth=max_depth,
            )
            point_parts.append(points)
            color_parts.append(resized_rgb[image_index][rows, columns])
        points = np.concatenate(point_parts, axis=0)
        colors = np.concatenate(color_parts, axis=0)
        rr.log("world/depth_optimization", rr.Points3D(points, colors=colors))
        _LOGGER.info(
            "Logged %d depth points at optimization iteration %d.",
            len(points),
            snapshot.iteration,
        )
    rr.disable_timeline("optimization_iteration")


def _log_current_camera(
    rr, frame: DepthFrame, pose: CameraPose, image_plane_distance: float
) -> None:
    camera_to_world = pose.camera_to_world
    rr.log(
        "world/current_camera",
        rr.Transform3D(
            translation=camera_to_world[:3, 3],
            mat3x3=camera_to_world[:3, :3],
        ),
    )
    rr.log(
        "world/current_camera/image",
        rr.Pinhole(
            resolution=[frame.width, frame.height],
            focal_length=[frame.intrinsics[0, 0], frame.intrinsics[1, 1]],
            principal_point=[frame.intrinsics[0, 2], frame.intrinsics[1, 2]],
            camera_xyz=rr.ViewCoordinates.RDF,
            image_plane_distance=image_plane_distance,
            color=[255, 180, 0],
        ),
    )


def _log_static_camera(
    rr, frame: DepthFrame, pose: CameraPose, image_plane_distance: float
) -> None:
    """Log one timeless frustum so all selected cameras remain visible."""
    camera_to_world = pose.camera_to_world
    safe_name = _ENTITY_SAFE.sub("_", Path(frame.name).stem)
    entity_path = f"world/cameras/{frame.image_id}_{safe_name}"
    rr.log(
        entity_path,
        rr.Transform3D(
            translation=camera_to_world[:3, 3],
            mat3x3=camera_to_world[:3, :3],
        ),
        static=True,
    )
    rr.log(
        f"{entity_path}/image",
        rr.Pinhole(
            resolution=[frame.width, frame.height],
            focal_length=[frame.intrinsics[0, 0], frame.intrinsics[1, 1]],
            principal_point=[frame.intrinsics[0, 2], frame.intrinsics[1, 2]],
            camera_xyz=rr.ViewCoordinates.RDF,
            image_plane_distance=image_plane_distance,
            color=[80, 160, 255],
        ),
        static=True,
    )


def visualize_raw_depths(
    scene: DepthScene,
    *,
    poses: PoseSet,
    point_stride: int = 8,
    max_depth: float = float("inf"),
    image_plane_distance: float = 0.5,
    max_frames: Optional[int] = None,
    save: Optional[Path] = None,
    keep_depths_loaded: bool = False,
    entropy_device: str = "auto",
    compute_entropy: bool = False,
    depth_refinement: Optional[DepthRefinementResult] = None,
    laser_scan_project: Optional[Path] = None,
    laser_scan_max_points: int = 500_000,
    history_point_stride: int = 2,
) -> None:
    """Show raw or refined depths as one combined cloud under ``poses``."""
    if point_stride < 1:
        raise ValueError("point_stride must be positive")
    if max_depth <= 0:
        raise ValueError("max_depth must be positive")
    if history_point_stride < 1:
        raise ValueError("history_point_stride must be positive")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    if set(poses.by_image_id) != set(scene.frames):
        raise ValueError("Visualization pose set does not cover the scene frames")

    rr, rrb = _rerun_modules()
    depth_name = (
        "Refined monocular depth"
        if depth_refinement is not None
        else "Raw monocular depth"
    )
    history = depth_refinement.history if depth_refinement is not None else None
    has_history = history is not None and bool(history.snapshots)
    timeline = "optimization_iteration" if has_history else "frame"
    blueprint = _blueprint(rrb, depth_name, timeline)
    recording_prefix = (
        "refined_multidepth" if depth_refinement is not None else "raw_multidepth"
    )
    recording_name = f"{recording_prefix}_{scene.name}_{scene.model_name}"
    if save is None:
        rr.init(recording_name, spawn=True, default_blueprint=blueprint)
    else:
        save = Path(save).expanduser().resolve()
        save.parent.mkdir(parents=True, exist_ok=True)
        rr.init(recording_name, default_blueprint=blueprint)
        rr.save(save, default_blueprint=blueprint)
        _LOGGER.info("Writing Rerun recording: %s", save)

    if laser_scan_project is not None:
        from depth_refinement.eth3d.scan import load_aligned_eth3d_scan

        laser_points = load_aligned_eth3d_scan(
            laser_scan_project, max_points=laser_scan_max_points
        )
        rr.log(
            "world/eth3d_laser_scan",
            rr.Points3D(laser_points, colors=[255, 0, 255]),
            static=True,
        )
        _LOGGER.info("Logged %d aligned ETH3D laser points.", len(laser_points))

    if has_history:
        _log_optimization_history(
            rr,
            scene,
            poses,
            history,
            point_stride=history_point_stride,
            max_depth=max_depth,
            max_frames=max_frames,
        )

    frames = list(scene)
    if max_frames is not None:
        frames = frames[:max_frames]

    all_points = []
    all_colors = []
    camera_centres = []
    valid_pixels = 0
    total_pixels = 0

    for frame_index, frame in enumerate(frames):
        pose = poses[frame.image_id]
        rr.set_time("frame", sequence=frame_index)
        rgb = np.asarray(Image.open(frame.rgb_path).convert("RGB"))
        depth_m, valid_mask = frame.load_depth()
        if depth_refinement is not None:
            depth_m, valid_mask = refine_depth_map(
                frame,
                depth_m,
                valid_mask,
                depth_refinement,
                device=entropy_device,
            )
        valid_pixels += int(valid_mask.sum())
        total_pixels += valid_mask.size

        points_world, rows, columns = lift_depth_to_world(
            frame,
            pose,
            depth_m,
            valid_mask,
            stride=point_stride,
            max_depth=max_depth,
        )
        colors = rgb[rows, columns].astype(np.uint8)
        all_points.append(points_world)
        all_colors.append(colors)

        centre = pose.camera_center
        camera_centres.append(centre)

        rr.log("frame/rgb", rr.Image(rgb).compress(jpeg_quality=90))
        # The colormap needs a finite range even when lifting is uncapped.
        colormap_max = (
            max_depth if np.isfinite(max_depth) else float(np.max(depth_m, initial=1.0))
        )
        rr.log(
            "frame/depth",
            rr.DepthImage(
                depth_m, meter=1.0, colormap="Turbo", depth_range=[0.0, colormap_max]
            ),
        )
        rr.log("world/current_depth", rr.Points3D(points_world, colors=colors))
        _log_current_camera(rr, frame, pose, image_plane_distance)
        _log_static_camera(rr, frame, pose, image_plane_distance)

        _LOGGER.info(
            "[%d/%d] %s: %d %s depth points",
            frame_index + 1,
            len(frames),
            frame.name,
            len(points_world),
            "refined" if depth_refinement is not None else "raw",
        )
        if not keep_depths_loaded:
            frame.unload_depth()

    # Keep the full-resolution final cloud on the frame timeline when an
    # optimization history exists, so it does not obscure intermediate clouds.
    combined_points = np.concatenate(all_points, axis=0) if all_points else np.empty((0, 3), np.float32)
    combined_colors = np.concatenate(all_colors, axis=0) if all_colors else np.empty((0, 3), np.uint8)
    if compute_entropy:
        entropy = compute_global_entropy(combined_points, device=entropy_device)
        _LOGGER.info(
            "Global point-cloud entropy: h=%.6f nats using %d/%d points within %.3fm (2 x q95, %s, %.3fs).",
            entropy.entropy_nats,
            entropy.retained_point_count,
            entropy.input_point_count,
            entropy.radius,
            entropy.device,
            entropy.processing_seconds,
        )
    if has_history:
        rr.set_time("frame", sequence=0)
    rr.log(
        "world/all_depth_maps",
        rr.Points3D(combined_points, colors=combined_colors),
        static=not has_history,
    )
    rr.log(
        "world/camera_centres",
        rr.Points3D(np.asarray(camera_centres), colors=[255, 180, 0], radii=0.03),
        static=True,
    )

    _LOGGER.info(
        "Logged %d images and %d combined %s points; %.1f%% of source depth pixels are valid.",
        len(frames),
        len(combined_points),
        "refined depth" if depth_refinement is not None else "raw depth",
        100.0 * valid_pixels / max(total_pixels, 1),
    )
    _LOGGER.info(
        "Camera centres and lifted depth clouds use scale %.6g relative to the original poses.",
        poses.scale_from_original,
    )
    if save is not None:
        rr.disconnect()
        _LOGGER.info("Finished writing Rerun recording: %s", save)
