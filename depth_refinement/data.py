"""Validated inputs for multi-view monocular-depth refinement.

This module owns dataset/cache I/O and pose conventions. It intentionally has
no feature matching, triangulation, scale estimation, or visualization logic.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Dict, Iterator, Mapping, Optional, Tuple

import numpy as np
from PIL import Image


_LOGGER = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ETH3D_ROOT = _REPO_ROOT / "datasets" / "eth3d-eval"
_CHECKPOINT_ROOT = Path(os.environ.get("SC3R_CHECKPOINTS", _REPO_ROOT / "checkpoints"))
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
_SUPPORTED_CAMERA_MODELS = {"PINHOLE", "SIMPLE_PINHOLE"}
CAMERA_Z_DEPTH = "camera_z"


@dataclass(frozen=True)
class ModelSpec:
    checkpoint: Path
    model_version: str
    cache_name: str
    depth_convention: str = CAMERA_Z_DEPTH
    # Scale-free depth needs a per-image metric scale before multi-view use.
    metric_depth: bool = True


MODEL_SPECS = {
    "moge3-vitl": ModelSpec(
        checkpoint=_CHECKPOINT_ROOT / "moge-3-vitl.pt",
        model_version="3",
        cache_name="moge-3-vitl",
    ),
    "wildmoge2-vitl": ModelSpec(
        checkpoint=_CHECKPOINT_ROOT / "wildmoge2-v2.pt",
        model_version="2",
        cache_name="wildmoge2-v2",
    ),
    # Run on one image per forward pass, so it is monocular like MoGe.
    "vggt-omega": ModelSpec(
        checkpoint=_CHECKPOINT_ROOT / "vggt_omega_1b_416_reproduce.pt",
        model_version="vggt-omega",
        cache_name="vggt-omega-1b-416",
        metric_depth=False,
    ),
}


def _readonly_matrix(value: np.ndarray, name: str) -> np.ndarray:
    matrix = np.array(value, dtype=np.float64, copy=True)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must be 4x4, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError(f"{name} is not a homogeneous rigid transform")
    matrix.setflags(write=False)
    return matrix


@dataclass(frozen=True)
class CameraPose:
    """One immutable rigid pose represented in both directions."""

    world_to_camera: np.ndarray
    camera_to_world: np.ndarray

    def __post_init__(self) -> None:
        world_to_camera = _readonly_matrix(self.world_to_camera, "world_to_camera")
        camera_to_world = _readonly_matrix(self.camera_to_world, "camera_to_world")
        if not np.allclose(world_to_camera @ camera_to_world, np.eye(4), atol=1e-7):
            raise ValueError("world_to_camera and camera_to_world are not inverses")

        rotation = world_to_camera[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
            raise ValueError("Pose rotation is not orthonormal")
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
            raise ValueError("Pose rotation determinant is not +1")

        object.__setattr__(self, "world_to_camera", world_to_camera)
        object.__setattr__(self, "camera_to_world", camera_to_world)

    @property
    def camera_center(self) -> np.ndarray:
        return self.camera_to_world[:3, 3]

    def scaled(self, scale: float) -> "CameraPose":
        """Return a new pose with its camera centre scaled about the origin."""
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Pose scale must be positive and finite, got {scale}")
        camera_to_world = self.camera_to_world.copy()
        camera_to_world[:3, 3] *= scale
        return CameraPose(np.linalg.inv(camera_to_world), camera_to_world)


@dataclass(frozen=True)
class PoseSet:
    """An immutable collection separate from the scene's original poses."""

    by_image_id: Mapping[int, CameraPose]
    scale_from_original: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.scale_from_original) or self.scale_from_original <= 0:
            raise ValueError("scale_from_original must be positive and finite")
        object.__setattr__(self, "by_image_id", MappingProxyType(dict(self.by_image_id)))

    def __getitem__(self, image_id: int) -> CameraPose:
        return self.by_image_id[image_id]

    def __len__(self) -> int:
        return len(self.by_image_id)

    def scaled(self, scale: float) -> "PoseSet":
        return PoseSet(
            {image_id: pose.scaled(scale) for image_id, pose in self.by_image_id.items()},
            scale_from_original=self.scale_from_original * scale,
        )


@dataclass
class DepthFrame:
    """One image with calibration, immutable original pose, and depth cache."""

    image_id: int
    camera_id: int
    name: str
    rgb_path: Path
    depth_path: Path
    mask_path: Path
    intrinsics: np.ndarray
    pose: CameraPose
    width: int
    height: int
    # Multiplies cached depth on load; set from a per-image scale estimate
    # when the depth model is not metric.
    depth_scale: float = 1.0
    _depth_m: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _valid_mask: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        intrinsics = np.array(self.intrinsics, dtype=np.float64, copy=True)
        if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
            raise ValueError(f"Invalid 3x3 intrinsics for {self.name}")
        if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
            raise ValueError(f"Non-positive focal length for {self.name}")
        if not np.allclose(intrinsics[2], [0, 0, 1], atol=1e-8):
            raise ValueError(f"Invalid homogeneous intrinsics row for {self.name}")
        intrinsics.setflags(write=False)
        self.intrinsics = intrinsics

    @property
    def world_to_camera(self) -> np.ndarray:
        return self.pose.world_to_camera

    @property
    def float_depth_path(self) -> Path:
        """Unbounded float32 depth beside the 16-bit PNG, which stops at 65.535."""
        return _float_depth_path(self.depth_path)

    @property
    def camera_to_world(self) -> np.ndarray:
        return self.pose.camera_to_world

    def validate_depth_files(self) -> None:
        """Validate depth and explicit mask headers without retaining arrays."""
        if not self.depth_path.is_file():
            raise FileNotFoundError(f"Missing depth map: {self.depth_path}")
        if not self.mask_path.is_file():
            raise FileNotFoundError(f"Missing validity mask: {self.mask_path}")

        with Image.open(self.depth_path) as depth_image:
            if depth_image.size != (self.width, self.height):
                raise ValueError(
                    f"Depth/RGB resolution mismatch for {self.name}: "
                    f"{depth_image.size} versus {(self.width, self.height)}"
                )
            if len(depth_image.getbands()) != 1:
                raise ValueError(f"Expected scalar depth for {self.name}, got mode {depth_image.mode}")

        with Image.open(self.mask_path) as mask_image:
            if mask_image.size != (self.width, self.height):
                raise ValueError(
                    f"Mask/RGB resolution mismatch for {self.name}: "
                    f"{mask_image.size} versus {(self.width, self.height)}"
                )
            if len(mask_image.getbands()) != 1:
                raise ValueError(f"Expected scalar mask for {self.name}, got mode {mask_image.mode}")

    def load_depth(self, reload: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Return camera-z depth in metres and its explicit validity mask."""
        if self._depth_m is not None and not reload:
            return self._depth_m, self._valid_mask

        self.validate_depth_files()
        mask = np.asarray(Image.open(self.mask_path))
        if self.float_depth_path.is_file():
            depth_m = np.load(self.float_depth_path).astype(np.float32, copy=False)
            if depth_m.shape != mask.shape:
                raise ValueError(
                    f"Float depth/mask resolution mismatch for {self.name}: "
                    f"{depth_m.shape} versus {mask.shape}"
                )
        else:
            # Caches from before depth_float/ existed; depth past 65.535 is lost.
            depth_m = np.asarray(Image.open(self.depth_path)).astype(np.float32) / 1000.0
        depth_m = depth_m * np.float32(self.depth_scale)
        valid = (mask > 0) & np.isfinite(depth_m) & (depth_m > 0)
        depth_m[~valid] = 0.0
        self._depth_m = depth_m
        self._valid_mask = valid
        return depth_m, valid

    def unload_depth(self) -> None:
        self._depth_m = None
        self._valid_mask = None


@dataclass
class DepthScene:
    name: str
    scene_dir: Path
    image_dir: Path
    colmap_dir: Optional[Path]
    cache_dir: Path
    model_name: str
    depth_convention: str
    frames: Dict[int, DepthFrame]
    original_poses: PoseSet
    load_seconds: float
    dataset_name: str = "mip360"
    metric_depth: bool = True

    def __iter__(self) -> Iterator[DepthFrame]:
        return iter(sorted(self.frames.values(), key=lambda frame: frame.name))

    def scaled_pose_set(self, scale: float) -> PoseSet:
        """Create a new scaled pose set without modifying original poses."""
        return self.original_poses.scaled(scale)

    def apply_depth_scales(self, scales: Mapping[int, float]) -> None:
        """Rescale each frame's cached depth on load, e.g. to make it metric."""
        if set(scales) != set(self.frames):
            raise ValueError("Depth scales must cover exactly the scene's frames")
        for image_id, scale in scales.items():
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Depth scale must be positive and finite, got {scale}")
            frame = self.frames[image_id]
            frame.depth_scale = float(scale)
            frame.unload_depth()

    def preload_depths(self) -> None:
        for frame in self:
            frame.load_depth()

    def unload_depths(self) -> None:
        for frame in self:
            frame.unload_depth()


def select_training_split(scene: DepthScene, split_json: Path) -> DepthScene:
    """Keep only training frames and poses from a Mip-NeRF 360 split file."""
    if scene.dataset_name != "mip360":
        raise ValueError("--split-json currently supports only Mip-NeRF 360 scenes")
    split = json.loads(Path(split_json).read_text())
    if not isinstance(split, dict):
        raise ValueError("Split JSON must contain train_filenames and test_filenames")

    def filenames(key: str) -> set[str]:
        entries = split.get(key)
        if not isinstance(entries, list) or not entries or not all(
            isinstance(entry, str) and entry for entry in entries
        ):
            raise ValueError(f"{key} must be a nonempty list of image filenames")
        names = [Path(entry).name for entry in entries]
        if len(set(names)) != len(names):
            raise ValueError(f"{key} contains duplicate image filenames")
        return set(names)

    train_names = filenames("train_filenames")
    test_names = filenames("test_filenames")
    if train_names & test_names:
        raise ValueError("Training and test image lists overlap")
    frames_by_name = {frame.name: frame for frame in scene.frames.values()}
    if len(frames_by_name) != len(scene.frames):
        raise ValueError("Scene contains duplicate image filenames")
    if train_names | test_names != frames_by_name.keys():
        missing = sorted(frames_by_name.keys() - (train_names | test_names))
        unknown = sorted((train_names | test_names) - frames_by_name.keys())
        raise ValueError(f"Split does not cover scene images: missing={missing}, unknown={unknown}")

    train_frames = {
        frame.image_id: frame for name, frame in frames_by_name.items()
        if name in train_names
    }
    train_poses = PoseSet({
        image_id: scene.original_poses[image_id] for image_id in train_frames
    }, scale_from_original=scene.original_poses.scale_from_original)
    _LOGGER.info(
        "Selected %d training images; held out %d test images from %s.",
        len(train_frames), len(test_names), split_json,
    )
    return replace(scene, frames=train_frames, original_poses=train_poses)


def _camera_model_name(camera) -> str:
    return str(camera.model).split(".")[-1]


def _image_downsample(image_dir: Path, reconstruction) -> int:
    match = re.fullmatch(r"images_(\d+)", image_dir.name)
    if match:
        return int(match.group(1))

    first_image = next(iter(reconstruction.images.values()))
    camera = reconstruction.cameras[first_image.camera_id]
    with Image.open(image_dir / first_image.name) as rgb:
        ratio = camera.width / rgb.width
    rounded = round(ratio)
    if rounded < 1 or not np.isclose(ratio, rounded, rtol=0.01):
        raise ValueError(
            f"Could not infer an integer COLMAP downsample factor from {image_dir}; "
            "pass --downsample explicitly."
        )
    return int(rounded)


def _cache_paths(cache_dir: Path, image_name: str) -> Tuple[Path, Path]:
    stem = Path(image_name).stem
    return cache_dir / "depth" / f"{stem}.png", cache_dir / "mask" / f"{stem}.png"


def _float_depth_path(depth_path: Path) -> Path:
    return depth_path.parent.parent / "depth_float" / f"{depth_path.stem}.npy"


def _missing_cache_names(image_names, cache_dir: Path) -> list[str]:
    missing = []
    for image_name in image_names:
        depth_path, mask_path = _cache_paths(cache_dir, image_name)
        float_depth_path = _float_depth_path(depth_path)
        if not all(path.is_file() for path in (depth_path, float_depth_path, mask_path)):
            missing.append(image_name)
    return missing


def _check_cache_identity(cache_dir: Path, model_name: str, model_spec: ModelSpec) -> None:
    meta_path = cache_dir / "meta.json"
    if not meta_path.is_file():
        if (cache_dir / "depth").is_dir():
            _LOGGER.warning("Depth cache has no metadata; model identity is unverified: %s", cache_dir)
        return

    metadata = json.loads(meta_path.read_text())
    focal_convention = metadata.get("fov_x_focal_convention")
    if focal_convention is None:
        _LOGGER.warning(
            "Depth cache predates explicit fx-based horizontal FoV metadata; "
            "use --overwrite-depths to rebuild it if it was generated from COLMAP: %s",
            cache_dir,
        )
    elif focal_convention not in ("fx", "not_applicable"):
        raise ValueError(
            f"Unsupported horizontal FoV focal convention {focal_convention!r} "
            f"in {meta_path}; expected 'fx'."
        )
    cached_version_value = metadata.get("model_version")
    cached_version = str(cached_version_value) if cached_version_value is not None else None
    cached_checkpoint = Path(str(metadata.get("checkpoint", ""))).name
    expected_checkpoint = model_spec.checkpoint.name
    version_mismatch = cached_version is not None and cached_version != model_spec.model_version
    if version_mismatch or cached_checkpoint != expected_checkpoint:
        raise ValueError(
            f"Cache {cache_dir} does not match --model {model_name}: metadata says "
            f"version={cached_version}, checkpoint={cached_checkpoint!r}; expected "
            f"version={model_spec.model_version}, checkpoint={expected_checkpoint!r}. "
            "Pass a different --cache-dir or use --overwrite-depths."
        )


def _ensure_depth_cache_for_images(
    image_names: list[str],
    image_dir: Path,
    cache_dir: Path,
    model_name: str,
    checkpoint: Path,
    model_version: str,
    calibration_arguments: list[str],
    resolution_level: int = 9,
    refine_steps: int = 3,
    use_fp16: bool = True,
    build_if_missing: bool = True,
    overwrite: bool = False,
) -> None:
    """Create missing cached depth maps for a calibrated image collection."""
    missing = _missing_cache_names(image_names, cache_dir)
    if not missing and not overwrite:
        return
    if not build_if_missing:
        preview = ", ".join(missing[:3])
        raise FileNotFoundError(
            f"{len(missing)} depth/mask pairs are missing from {cache_dir}"
            + (f" (for example {preview})" if preview else "")
        )
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint for {model_name} does not exist: {checkpoint}")

    if model_version == "vggt-omega":
        # VGGT-Omega predicts its own camera; given intrinsics only feed its
        # focal-error report. The MoGe resolution options do not apply.
        command = [
            sys.executable,
            str(_REPO_ROOT / "datasets" / "build_vggt_omega_cache.py"),
            str(image_dir / "*"),
            str(cache_dir),
            "--checkpoint", str(checkpoint),
            # Needed by --depth-parameterization vggt-features.
            "--save_features",
        ]
        if calibration_arguments[:1] == ["--intrinsics_dir"]:
            command += calibration_arguments
        if overwrite:
            command.append("--overwrite")
        action = "Rebuilding" if overwrite else f"Building {len(missing)} missing"
        _LOGGER.info("%s %s depth/mask pairs in %s", action, model_name, cache_dir)
        subprocess.run(command, check=True)
        missing = _missing_cache_names(image_names, cache_dir)
        if missing:
            raise RuntimeError(
                f"Depth generation finished but {len(missing)} depth/mask pairs remain missing from {cache_dir}"
            )
        return

    command = [
        sys.executable,
        str(_REPO_ROOT / "datasets" / "build_moge_cache.py"),
        str(image_dir / "*"),
        str(cache_dir),
        "--checkpoint", str(checkpoint),
        "--model_version", model_version,
        "--resolution_level", str(resolution_level),
        "--refine_steps", str(refine_steps),
    ] + calibration_arguments
    command.append("--use_fp16" if use_fp16 else "--no_fp16")
    if overwrite:
        command.append("--overwrite")

    action = "Rebuilding" if overwrite else f"Building {len(missing)} missing"
    _LOGGER.info("%s %s depth/mask pairs in %s", action, model_name, cache_dir)
    subprocess.run(command, check=True)

    missing = _missing_cache_names(image_names, cache_dir)
    if missing:
        raise RuntimeError(
            f"Depth generation finished but {len(missing)} depth/mask pairs remain missing from {cache_dir}"
        )


def ensure_depth_cache(
    reconstruction,
    image_dir: Path,
    colmap_dir: Path,
    cache_dir: Path,
    model_name: str,
    checkpoint: Path,
    model_version: str,
    downsample: int,
    resolution_level: int = 9,
    refine_steps: int = 3,
    use_fp16: bool = True,
    build_if_missing: bool = True,
    overwrite: bool = False,
) -> None:
    """Create MoGe depths using a COLMAP camera model."""
    _ensure_depth_cache_for_images(
        image_names=[image.name for image in reconstruction.images.values()],
        image_dir=image_dir,
        cache_dir=cache_dir,
        model_name=model_name,
        checkpoint=checkpoint,
        model_version=model_version,
        calibration_arguments=[
            "--colmap_dir", str(colmap_dir),
            "--colmap_downsample", str(downsample),
        ],
        resolution_level=resolution_level,
        refine_steps=refine_steps,
        use_fp16=use_fp16,
        build_if_missing=build_if_missing,
        overwrite=overwrite,
    )


def ensure_eth3d_depth_cache(
    image_names: list[str],
    image_dir: Path,
    intrinsics_dir: Path,
    cache_dir: Path,
    model_name: str,
    checkpoint: Path,
    model_version: str,
    resolution_level: int = 9,
    refine_steps: int = 3,
    use_fp16: bool = True,
    build_if_missing: bool = True,
    overwrite: bool = False,
) -> None:
    """Create MoGe depths using per-image ETH3D intrinsics."""
    _ensure_depth_cache_for_images(
        image_names=image_names,
        image_dir=image_dir,
        cache_dir=cache_dir,
        model_name=model_name,
        checkpoint=checkpoint,
        model_version=model_version,
        calibration_arguments=["--intrinsics_dir", str(intrinsics_dir)],
        resolution_level=resolution_level,
        refine_steps=refine_steps,
        use_fp16=use_fp16,
        build_if_missing=build_if_missing,
        overwrite=overwrite,
    )


def _validate_image_coverage(reconstruction, image_dir: Path) -> None:
    pose_names = {image.name for image in reconstruction.images.values()}
    rgb_names = {
        path.name
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    }
    missing_rgb = sorted(pose_names - rgb_names)
    missing_poses = sorted(rgb_names - pose_names)
    if missing_rgb or missing_poses:
        details = []
        if missing_rgb:
            details.append(f"{len(missing_rgb)} poses have no RGB (e.g. {missing_rgb[0]})")
        if missing_poses:
            details.append(f"{len(missing_poses)} RGBs have no pose (e.g. {missing_poses[0]})")
        raise ValueError("Image/pose name coverage mismatch: " + "; ".join(details))

    stems = [Path(name).stem for name in pose_names]
    if len(stems) != len(set(stems)):
        raise ValueError("Image names have duplicate stems and cannot map uniquely to PNG depth caches")


def load_mip360_scene(
    scene: str,
    dataset_root: Path = _REPO_ROOT / "datasets" / "mip360",
    model_name: str = "moge3-vitl",
    checkpoint: Optional[Path] = None,
    image_folder: str = "images_4",
    colmap_subdir: Path = Path("sparse/0"),
    cache_dir: Optional[Path] = None,
    downsample: Optional[int] = None,
    resolution_level: int = 9,
    refine_steps: int = 3,
    use_fp16: bool = True,
    build_if_missing: bool = True,
    overwrite_depths: bool = False,
    preload: bool = False,
) -> DepthScene:
    """Load and validate all step-1 inputs for a Mip-NeRF 360 scene."""
    load_start = time.perf_counter()
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model {model_name!r}; choose from {tuple(MODEL_SPECS)}")

    try:
        import pycolmap
    except ImportError as error:
        raise ImportError("Activate the EPO environment to load Mip-NeRF 360 poses") from error

    model_spec = MODEL_SPECS[model_name]
    checkpoint = Path(checkpoint) if checkpoint is not None else model_spec.checkpoint
    scene_dir = Path(dataset_root) / scene
    image_dir = scene_dir / image_folder
    colmap_dir = scene_dir / colmap_subdir
    cache_dir = Path(cache_dir) if cache_dir is not None else scene_dir / model_spec.cache_name

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Mip-NeRF 360 image directory does not exist: {image_dir}")
    if not colmap_dir.is_dir():
        raise FileNotFoundError(f"Mip-NeRF 360 COLMAP model does not exist: {colmap_dir}")

    reconstruction = pycolmap.Reconstruction(colmap_dir)
    if not reconstruction.images:
        raise ValueError(f"COLMAP model contains no registered images: {colmap_dir}")
    _validate_image_coverage(reconstruction, image_dir)

    used_camera_ids = {image.camera_id for image in reconstruction.images.values()}
    for camera_id in used_camera_ids:
        camera = reconstruction.cameras[camera_id]
        model = _camera_model_name(camera)
        if model not in _SUPPORTED_CAMERA_MODELS:
            raise ValueError(
                f"Unsupported camera model {model} for camera {camera_id}. Step 1 currently requires "
                f"undistorted PINHOLE or SIMPLE_PINHOLE images."
            )

    if downsample is None:
        downsample = _image_downsample(image_dir, reconstruction)
    if downsample < 1:
        raise ValueError("downsample must be positive")

    if not overwrite_depths:
        identity_spec = ModelSpec(checkpoint, model_spec.model_version, model_spec.cache_name)
        _check_cache_identity(cache_dir, model_name, identity_spec)
    ensure_depth_cache(
        reconstruction=reconstruction,
        image_dir=image_dir,
        colmap_dir=colmap_dir,
        cache_dir=cache_dir,
        model_name=model_name,
        checkpoint=checkpoint,
        model_version=model_spec.model_version,
        downsample=downsample,
        resolution_level=resolution_level,
        refine_steps=refine_steps,
        use_fp16=use_fp16,
        build_if_missing=build_if_missing,
        overwrite=overwrite_depths,
    )

    frames: Dict[int, DepthFrame] = {}
    poses: Dict[int, CameraPose] = {}
    for image in reconstruction.images.values():
        rgb_path = image_dir / image.name
        camera = reconstruction.cameras[image.camera_id]
        with Image.open(rgb_path) as rgb:
            width, height = rgb.size

        intrinsics = np.asarray(camera.calibration_matrix(), dtype=np.float64).copy()
        intrinsics[0, :] *= width / camera.width
        intrinsics[1, :] *= height / camera.height

        cam_from_world = image.cam_from_world
        if callable(cam_from_world):
            cam_from_world = cam_from_world()
        rotation = np.asarray(cam_from_world.rotation.matrix(), dtype=np.float64)
        translation = np.asarray(cam_from_world.translation, dtype=np.float64)
        world_to_camera = np.eye(4, dtype=np.float64)
        world_to_camera[:3, :3] = rotation
        world_to_camera[:3, 3] = translation
        pose = CameraPose(world_to_camera, np.linalg.inv(world_to_camera))
        poses[int(image.image_id)] = pose

        depth_path, mask_path = _cache_paths(cache_dir, image.name)
        frame = DepthFrame(
            image_id=int(image.image_id),
            camera_id=int(image.camera_id),
            name=image.name,
            rgb_path=rgb_path,
            depth_path=depth_path,
            mask_path=mask_path,
            intrinsics=intrinsics,
            pose=pose,
            width=width,
            height=height,
        )
        frame.validate_depth_files()
        frames[frame.image_id] = frame

    original_poses = PoseSet(poses)
    loaded = DepthScene(
        name=scene,
        scene_dir=scene_dir,
        image_dir=image_dir,
        colmap_dir=colmap_dir,
        cache_dir=cache_dir,
        model_name=model_name,
        depth_convention=model_spec.depth_convention,
        metric_depth=model_spec.metric_depth,
        frames=frames,
        original_poses=original_poses,
        load_seconds=time.perf_counter() - load_start,
    )
    if preload:
        loaded.preload_depths()
        loaded.load_seconds = time.perf_counter() - load_start
    return loaded


def _resolve_eth3d_scene_dir(dataset_root: Path, scene: str) -> Path:
    """Accept either the ETH3D export root or its eth3d_processed child."""
    dataset_root = Path(dataset_root)
    direct = dataset_root / scene
    processed = dataset_root / "eth3d_processed" / scene
    if direct.is_dir():
        return direct
    if processed.is_dir():
        return processed
    raise FileNotFoundError(
        f"ETH3D scene {scene!r} was not found at {direct} or {processed}"
    )


def _eth3d_intrinsics(path: Path) -> np.ndarray:
    values = np.load(path, allow_pickle=False)
    if values.shape == (4,):
        fx, fy, cx, cy = map(float, values)
        intrinsics = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    elif values.shape == (3, 3):
        intrinsics = np.asarray(values, dtype=np.float64)
    else:
        raise ValueError(
            f"Expected ETH3D intrinsics [fx, fy, cx, cy] or a 3x3 matrix in "
            f"{path}, got shape {values.shape}"
        )
    return intrinsics


def load_eth3d_scene(
    scene: str,
    dataset_root: Path = _DEFAULT_ETH3D_ROOT,
    model_name: str = "moge3-vitl",
    checkpoint: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    resolution_level: int = 9,
    refine_steps: int = 3,
    use_fp16: bool = True,
    build_if_missing: bool = True,
    overwrite_depths: bool = False,
    preload: bool = False,
    pose_dir: Optional[Path] = None,
) -> DepthScene:
    """Load calibrated ETH3D images and metric world-to-camera poses.

    ``pose_dir`` replaces the scene's ``poses`` folder, e.g. with perturbed poses
    in the same per-image format; it is used for refinement and evaluation alike.
    """
    load_start = time.perf_counter()
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model {model_name!r}; choose from {tuple(MODEL_SPECS)}")

    model_spec = MODEL_SPECS[model_name]
    checkpoint = Path(checkpoint) if checkpoint is not None else model_spec.checkpoint
    scene_dir = _resolve_eth3d_scene_dir(dataset_root, scene)
    image_dir = scene_dir / "undistorted_images"
    intrinsics_dir = scene_dir / "undistorted_camera_params"
    pose_dir = Path(pose_dir) if pose_dir is not None else scene_dir / "poses"
    cache_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else _REPO_ROOT / "datasets" / "eth3d_depth_cache" / scene / model_spec.cache_name
    )
    for directory, description in (
        (image_dir, "undistorted images"),
        (intrinsics_dir, "undistorted camera parameters"),
        (pose_dir, "poses"),
    ):
        if not directory.is_dir():
            raise FileNotFoundError(f"ETH3D {description} directory does not exist: {directory}")

    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    )
    if not image_paths:
        raise ValueError(f"ETH3D scene contains no images: {image_dir}")
    image_by_stem = {path.stem: path for path in image_paths}
    if len(image_by_stem) != len(image_paths):
        raise ValueError(f"ETH3D image names have duplicate stems in {image_dir}")

    image_stems = set(image_by_stem)
    intrinsic_stems = {path.stem for path in intrinsics_dir.glob("*.npy")}
    pose_stems = {path.stem for path in pose_dir.glob("*.npy")}
    if image_stems != intrinsic_stems or image_stems != pose_stems:
        details = []
        if image_stems != intrinsic_stems:
            details.append(
                f"intrinsics missing={len(image_stems - intrinsic_stems)}, "
                f"extra={len(intrinsic_stems - image_stems)}"
            )
        if image_stems != pose_stems:
            details.append(
                f"poses missing={len(image_stems - pose_stems)}, "
                f"extra={len(pose_stems - image_stems)}"
            )
        raise ValueError("ETH3D image/calibration coverage mismatch: " + "; ".join(details))

    if not overwrite_depths:
        identity_spec = ModelSpec(checkpoint, model_spec.model_version, model_spec.cache_name)
        _check_cache_identity(cache_dir, model_name, identity_spec)
    image_names = [path.name for path in image_paths]
    ensure_eth3d_depth_cache(
        image_names=image_names,
        image_dir=image_dir,
        intrinsics_dir=intrinsics_dir,
        cache_dir=cache_dir,
        model_name=model_name,
        checkpoint=checkpoint,
        model_version=model_spec.model_version,
        resolution_level=resolution_level,
        refine_steps=refine_steps,
        use_fp16=use_fp16,
        build_if_missing=build_if_missing,
        overwrite=overwrite_depths,
    )

    frames: Dict[int, DepthFrame] = {}
    poses: Dict[int, CameraPose] = {}
    for image_id, rgb_path in enumerate(image_paths, start=1):
        with Image.open(rgb_path) as rgb:
            width, height = rgb.size
        intrinsics = _eth3d_intrinsics(intrinsics_dir / f"{rgb_path.stem}.npy")

        # The processed ETH3D files store camera-from-world matrices. This was
        # checked against their supplied pairwise camera-centre distances.
        world_to_camera = np.asarray(
            np.load(pose_dir / f"{rgb_path.stem}.npy", allow_pickle=False),
            dtype=np.float64,
        )
        pose = CameraPose(world_to_camera, np.linalg.inv(world_to_camera))
        poses[image_id] = pose

        depth_path, mask_path = _cache_paths(cache_dir, rgb_path.name)
        frame = DepthFrame(
            image_id=image_id,
            camera_id=image_id,
            name=rgb_path.name,
            rgb_path=rgb_path,
            depth_path=depth_path,
            mask_path=mask_path,
            intrinsics=intrinsics,
            pose=pose,
            width=width,
            height=height,
        )
        frame.validate_depth_files()
        frames[image_id] = frame

    loaded = DepthScene(
        name=scene,
        scene_dir=scene_dir,
        image_dir=image_dir,
        colmap_dir=pose_dir,
        cache_dir=cache_dir,
        model_name=model_name,
        depth_convention=model_spec.depth_convention,
        metric_depth=model_spec.metric_depth,
        frames=frames,
        original_poses=PoseSet(poses),
        load_seconds=time.perf_counter() - load_start,
        dataset_name="eth3d",
    )
    if preload:
        loaded.preload_depths()
        loaded.load_seconds = time.perf_counter() - load_start
    return loaded
