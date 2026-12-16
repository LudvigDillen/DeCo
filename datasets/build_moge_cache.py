#!/usr/bin/env python3
"""Precompute MoGe geometry for a scene and cache it on disk.

The cache stores float32 depth in `depth_float/`, uint16 millimetre depth
in `depth/`, and validity masks in `mask/`. Multi-view refinement uses the
float32 maps to represent depths beyond the PNG limit of 65.535 m.
"""

import argparse
import glob
import hashlib
import json
import logging
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_logger = logging.getLogger(__name__)

# 16-bit millimetres saturates here. Anything beyond is written as invalid
# rather than wrapped around, and the count is reported.
MAX_DEPTH_MM = 65535
FLOAT_DEPTH_DIR = "depth_float"


def write_depth_maps(depth_HW, mask_HW, depth_file, float_depth_file, mask_file):
    """Write float32 depth, 16-bit millimetre depth, and the validity mask.

    The mask is the model's own validity, so far pixels stay valid in the float
    map. Returns the number of valid pixels the PNG cannot represent.
    """
    depth_HW = torch.where(mask_HW, depth_HW, torch.zeros_like(depth_HW)).float()
    np.save(float_depth_file, depth_HW.cpu().numpy())

    # Beyond 65.535m a 16-bit millimetre map cannot represent the value.
    # Writing it as invalid is honest; clamping would fabricate a surface.
    depth_mm = depth_HW * 1000.
    overflow_HW = depth_mm > MAX_DEPTH_MM
    depth_mm = torch.where(overflow_HW, torch.zeros_like(depth_mm), depth_mm)
    Image.fromarray(depth_mm.round().to(torch.int32).cpu().numpy().astype(np.uint16)).save(depth_file)
    Image.fromarray((mask_HW.cpu().numpy().astype(np.uint8) * 255)).save(mask_file)
    return int(overflow_HW.sum())


def get_image_files(pattern):
    files = sorted(Path(match) for match in glob.glob(pattern))
    if not files:
        raise ValueError(f"No images matched: {pattern}")
    return files


def read_colmap_focals(colmap_dir, downsample):
    """Return ``(fx, fy)`` scaled to the working image resolution."""
    if downsample <= 0:
        raise ValueError(f"COLMAP downsample must be positive, got {downsample}")
    with open(Path(colmap_dir) / "cameras.bin", "rb") as handle:
        count = struct.unpack("<Q", handle.read(8))[0]
        if count != 1:
            raise ValueError(f"Expected one camera in {colmap_dir}, found {count}")
        _, model_id, _, _ = struct.unpack("<iiQQ", handle.read(24))
        if model_id != 1:
            raise ValueError(f"Expected a PINHOLE camera, found model id {model_id}")
        fx, fy, _, _ = struct.unpack("<dddd", handle.read(32))
    focals = np.asarray((fx, fy), dtype=np.float64) / downsample
    if not np.isfinite(focals).all() or np.any(focals <= 0):
        raise ValueError(f"Invalid focal lengths in {colmap_dir}: fx={fx}, fy={fy}")
    return float(focals[0]), float(focals[1])


def read_image_focals(intrinsics_dir, image_stem):
    """Return image-specific ``(fx, fy)`` from a NumPy calibration file."""
    path = Path(intrinsics_dir) / f"{image_stem}.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Missing intrinsics for {image_stem}: {path}")
    intrinsics = np.load(path, allow_pickle=False)
    if intrinsics.shape == (4,):
        fx, fy = map(float, intrinsics[:2])
    elif intrinsics.shape == (3, 3):
        fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    else:
        raise ValueError(
            f"Expected {path} to contain [fx, fy, cx, cy] or a 3x3 matrix, "
            f"got shape {intrinsics.shape}"
        )
    if not np.isfinite((fx, fy)).all() or fx <= 0 or fy <= 0:
        raise ValueError(f"Invalid focal lengths in {path}: fx={fx}, fy={fy}")
    return fx, fy


def horizontal_fov_degrees(width, focal_x):
    """Convert horizontal focal length in pixels to MoGe's horizontal FoV."""
    if not np.isfinite(width) or width <= 0:
        raise ValueError(f"Image width must be positive and finite, got {width}")
    if not np.isfinite(focal_x) or focal_x <= 0:
        raise ValueError(f"Horizontal focal length must be positive and finite, got {focal_x}")
    return math.degrees(2 * math.atan(width / (2 * focal_x)))


def checkpoint_fingerprint(path):
    """SHA-256 of the checkpoint, so a cache can always be traced to a model."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Cache MoGe depth, masks, normals and intrinsics for a scene.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument('rgb_files', type=str,
                        help="Glob pattern for RGB files, e.g. 'datasets/mip360/stump/images_4/*.JPG'")
    parser.add_argument('output_dir', type=Path,
                        help="Cache directory; depth/, mask/ and intrinsics/ are created inside it.")
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help="MoGe checkpoint, e.g. /path/to/moge-3-vitl.pt")
    parser.add_argument('--model_version', choices=('2', '3'), default='3',
                        help="MoGe architecture used by the checkpoint. WildMoGe uses version 2.")

    parser.add_argument('--focal', dest='focal_x', type=float, default=None,
                        help="Known horizontal focal length fx in pixels at the input-image resolution. It is "
                             "converted to the horizontal field of view expected by MoGe. Strongly recommended "
                             "when the focal length is known.")
    parser.add_argument('--colmap_dir', type=Path, default=None,
                        help="COLMAP sparse model to read the focal length from instead of passing --focal.")
    parser.add_argument('--colmap_downsample', type=int, default=4,
                        help="Downsampling factor of the image folder relative to the COLMAP model (images_4 -> 4).")
    parser.add_argument('--intrinsics_dir', type=Path, default=None,
                        help="Directory of per-image .npy intrinsics. Each file contains [fx, fy, cx, cy] "
                             "or a 3x3 matrix and is matched to an RGB by stem.")

    parser.add_argument('--resolution_level', type=int, default=9,
                        help="MoGe inference resolution level, 0-9. Higher keeps finer detail and costs more.")
    parser.add_argument('--refine_steps', type=int, default=3,
                        help="Sparse 3D refinement iterations (MoGe-3 only).")
    parser.add_argument('--use_fp16', action='store_true', default=True,
                        help="Mixed precision inference.")
    parser.add_argument('--no_fp16', dest='use_fp16', action='store_false')

    parser.add_argument('--save_normals', action='store_true',
                        help="Also cache camera-frame normal maps (fp16 .npz). Needed for the track-matching "
                             "normal gate later; roughly 6MB per image, so off by default.")
    parser.add_argument('--overwrite', action='store_true',
                        help="Recompute images that are already cached.")
    parser.add_argument('--limit', type=int, default=None,
                        help="Only process the first N images. For timing runs.")

    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    focal_source_count = sum(
        source is not None
        for source in (options.focal_x, options.colmap_dir, options.intrinsics_dir)
    )
    if focal_source_count > 1:
        parser.error("Use only one of --focal, --colmap_dir, or --intrinsics_dir")

    if options.model_version == '2':
        from moge.model.v2 import MoGeModel
    else:
        from moge.model.v3 import MoGeModel

    files = get_image_files(options.rgb_files)
    if options.limit is not None:
        files = files[:options.limit]

    shared_focals = None
    focal_source = "estimated_by_moge"
    if options.focal_x is not None:
        if not np.isfinite(options.focal_x) or options.focal_x <= 0:
            parser.error("--focal must be positive and finite")
        shared_focals = (options.focal_x, None)
        focal_source = "explicit_fx"
    elif options.colmap_dir is not None:
        shared_focals = read_colmap_focals(
            options.colmap_dir, options.colmap_downsample
        )
        focal_source = "colmap"
        _logger.info(
            "Focal lengths from COLMAP model: "
            f"fx={shared_focals[0]:.2f}px, fy={shared_focals[1]:.2f}px"
        )
    elif options.intrinsics_dir is not None:
        focal_source = "per_image_intrinsics"

    if shared_focals is None and options.intrinsics_dir is None:
        _logger.warning(
            "No focal length given. MoGe will infer its own, which may differ from the scene calibration."
        )

    depth_dir = options.output_dir / "depth"
    float_depth_dir = options.output_dir / FLOAT_DEPTH_DIR
    mask_dir = options.output_dir / "mask"
    intrinsics_dir = options.output_dir / "intrinsics"
    normal_dir = options.output_dir / "normal"
    for directory in (depth_dir, float_depth_dir, mask_dir, intrinsics_dir):
        directory.mkdir(parents=True, exist_ok=True)
    if options.save_normals:
        normal_dir.mkdir(parents=True, exist_ok=True)

    _logger.info(f"Loading {options.checkpoint}")
    load_start = time.time()
    model = MoGeModel.from_pretrained(options.checkpoint).cuda().eval()
    load_time = time.time() - load_start
    _logger.info(f"Loaded in {load_time:.1f}s")

    inference_times = []
    overflow_total = 0
    valid_fractions = []
    moge_focal_x_estimates = []
    moge_focal_y_estimates = []
    run_start = time.time()

    for position, rgb_file in enumerate(files):
        depth_file = depth_dir / f"{rgb_file.stem}.png"
        float_depth_file = float_depth_dir / f"{rgb_file.stem}.npy"
        mask_file = mask_dir / f"{rgb_file.stem}.png"
        intrinsics_file = intrinsics_dir / f"{rgb_file.stem}.txt"
        required_files = [depth_file, float_depth_file, mask_file, intrinsics_file]
        normal_file = normal_dir / f"{rgb_file.stem}.npz"
        if options.save_normals:
            required_files.append(normal_file)
        if all(path.exists() for path in required_files) and not options.overwrite:
            continue

        image = np.array(Image.open(rgb_file).convert("RGB"))
        height, width = image.shape[:2]

        # MoGe takes RGB in [0, 1] as CxHxW.
        image_3HW = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.).cuda()

        # Convert the known focal length into the horizontal field of view MoGe expects.
        image_focals = (
            read_image_focals(options.intrinsics_dir, rgb_file.stem)
            if options.intrinsics_dir is not None
            else shared_focals
        )
        image_focal_x = None if image_focals is None else image_focals[0]
        fov_x = (
            None
            if image_focal_x is None
            else horizontal_fov_degrees(width, image_focal_x)
        )

        torch.cuda.synchronize()
        inference_start = time.time()
        inference_options = {
            "fov_x": fov_x,
            "resolution_level": options.resolution_level,
            "use_fp16": options.use_fp16,
        }
        if options.model_version == '3':
            inference_options["refine_steps"] = options.refine_steps
        output = model.infer(image_3HW, **inference_options)
        torch.cuda.synchronize()
        inference_times.append(time.time() - inference_start)

        # `apply_mask` leaves invalid pixels as inf, so validity is finiteness
        # of the depth combined with the predicted mask.
        depth_HW = output['depth'].float()
        mask_HW = output['mask'] & torch.isfinite(depth_HW)

        overflow_total += write_depth_maps(depth_HW, mask_HW, depth_file, float_depth_file, mask_file)
        valid_fractions.append(float(mask_HW.float().mean()))

        # MoGe returns normalised intrinsics; write them in pixels of this image.
        intrinsics = output['intrinsics'].cpu().numpy()
        fx, fy = intrinsics[0, 0] * width, intrinsics[1, 1] * height
        cx, cy = intrinsics[0, 2] * width, intrinsics[1, 2] * height
        moge_focal_x_estimates.append(float(fx))
        moge_focal_y_estimates.append(float(fy))
        intrinsics_file.write_text(f"{fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n")

        if options.save_normals:
            np.savez_compressed(normal_file, normal=output['normal'].half().cpu().numpy())

        if (position + 1) % 25 == 0 or position + 1 == len(files):
            _logger.info(f"{position + 1}/{len(files)}  "
                         f"{np.mean(inference_times):.2f}s/img  "
                         f"valid {np.mean(valid_fractions) * 100:.1f}%")

    total_time = time.time() - run_start
    meta = {
        "checkpoint": str(options.checkpoint),
        "checkpoint_sha256": checkpoint_fingerprint(options.checkpoint),
        "model_version": options.model_version,
        "rgb_files": options.rgb_files,
        "image_count": len(files),
        "focal_source": focal_source,
        "focal_x_px_given": shared_focals[0] if shared_focals is not None else None,
        "focal_y_px_given": shared_focals[1] if shared_focals is not None else None,
        "fov_x_focal_convention": "fx",
        "intrinsics_dir": (
            str(options.intrinsics_dir) if options.intrinsics_dir is not None else None
        ),
        "focal_x_px_moge_median": (
            float(np.median(moge_focal_x_estimates))
            if moge_focal_x_estimates
            else None
        ),
        "focal_y_px_moge_median": (
            float(np.median(moge_focal_y_estimates))
            if moge_focal_y_estimates
            else None
        ),
        "resolution_level": options.resolution_level,
        "refine_steps": options.refine_steps,
        "use_fp16": options.use_fp16,
        "saved_normals": options.save_normals,
        "depth_units": "uint16 millimetres, 0 = invalid",
        "float_depth_units": "float32 metres in depth_float/*.npy, 0 = invalid",
        "depth_convention": "camera-space z-depth",
        "load_seconds": load_time,
        "total_seconds": total_time,
        "seconds_per_image_mean": float(np.mean(inference_times)) if inference_times else None,
        "seconds_per_image_median": float(np.median(inference_times)) if inference_times else None,
        "valid_fraction_mean": float(np.mean(valid_fractions)) if valid_fractions else None,
        "png_pixels_over_65535mm": overflow_total,
    }
    (options.output_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    if not inference_times:
        _logger.info("Nothing to do, cache already complete. Use --overwrite to recompute.")
        return

    _logger.info(f"\nWrote {len(inference_times)} images to {options.output_dir}")
    _logger.info(f"  {np.mean(inference_times):.2f}s/img mean, {np.median(inference_times):.2f}s median, "
                 f"{total_time:.0f}s total")
    _logger.info(f"  valid pixels: {np.mean(valid_fractions) * 100:.1f}%")
    if shared_focals is not None:
        given = f"fx={shared_focals[0]:.1f}px"
        if shared_focals[1] is not None:
            given += f", fy={shared_focals[1]:.1f}px"
        _logger.info(
            f"  focal ({focal_source}): {given}; MoGe returned median "
            f"fx={np.median(moge_focal_x_estimates):.1f}px, "
            f"fy={np.median(moge_focal_y_estimates):.1f}px"
        )
    elif options.intrinsics_dir is not None:
        _logger.info(
            f"  focal: per-image values from {options.intrinsics_dir}; MoGe returned median "
            f"fx={np.median(moge_focal_x_estimates):.1f}px, "
            f"fy={np.median(moge_focal_y_estimates):.1f}px"
        )
    if overflow_total:
        _logger.info(f"  {overflow_total} pixels beyond 65.535m written as invalid in the PNG (kept in depth_float/)")


if __name__ == '__main__':
    main()
