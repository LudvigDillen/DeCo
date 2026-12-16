#!/usr/bin/env python3
"""Precompute single-image VGGT-Omega depth for a scene and cache it on disk.

Every image is a separate forward pass with one frame, so VGGT-Omega never
attends across views. This makes its depth directly comparable to a monocular
model such as MoGe-3 before multi-view refinement.

Single-frame VGGT-Omega depth has an arbitrary scale per image. Each map is
normalized to a median valid depth of ``--median_depth`` before it is written,
which limits quantization in the uint16 millimetre PNGs for near and far scenes. Downstream code must estimate each image's metric scale; the factors
used here are stored in ``meta.json`` only for diagnosis.

The cache layout matches ``build_moge_cache.py``: ``depth/``, ``depth_float/``,
``mask/`` and ``intrinsics/`` (the focal length VGGT-Omega predicted, in input
pixels). With ``--save_features``, ``features/`` additionally holds the input of
the depth head's last layer, a 1x1 convolution: float16 ``[256, h, w]`` at a
quarter of the network resolution. ``head_proj.npz`` stores that layer's weights,
so ``exp(pixel_shuffle(W @ f + b, 4))`` reproduces the network's depth before it is
normalized and resized to the image.
"""

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from build_moge_cache import (
    FLOAT_DEPTH_DIR,
    checkpoint_fingerprint,
    get_image_files,
    read_image_focals,
    write_depth_maps,
)

_logger = logging.getLogger(__name__)
_VGGT_OMEGA_ROOT = (
    Path(__file__).resolve().parents[1] / "third_party" / "epo" / "third_party" / "vggt-omega"
)


def main():
    parser = argparse.ArgumentParser(
        description="Cache single-image VGGT-Omega depth, masks and intrinsics for a scene.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument('rgb_files', type=str,
                        help="Glob pattern for RGB files")
    parser.add_argument('output_dir', type=Path,
                        help="Cache directory; depth/, depth_float/, mask/ and intrinsics/ are created inside it.")
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help="VGGT-Omega checkpoint, e.g. vggt_omega_1b_416_reproduce.pt")
    parser.add_argument('--image_resolution', type=int,
                        help="VGGT-Omega token budget. Defaults to the size in the checkpoint "
                             "filename, or 416 if the filename has no size.")
    parser.add_argument('--median_depth', type=float, default=5.0,
                        help="Median valid depth each scale-free map is normalized to before saving.")
    parser.add_argument('--min_confidence', type=float, default=1.0,
                        help="Minimum VGGT-Omega depth confidence (1 + exp(logit), so 1 keeps all).")
    parser.add_argument('--intrinsics_dir', type=Path, default=None,
                        help="Optional per-image .npy intrinsics, only used to report VGGT-Omega's focal error.")
    parser.add_argument('--save_features', action='store_true',
                        help="Also save the features entering the depth head's last layer.")
    parser.add_argument('--overwrite', action='store_true',
                        help="Recompute images that are already cached.")
    parser.add_argument('--limit', type=int, default=None,
                        help="Only process the first N images. For timing runs.")

    options = parser.parse_args()
    if options.image_resolution is None:
        match = re.search(r"vggt_omega_1b_(\d+)", options.checkpoint.name)
        options.image_resolution = int(match.group(1)) if match else 416
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not np.isfinite(options.median_depth) or options.median_depth <= 0:
        parser.error("--median_depth must be positive and finite")

    sys.path.insert(0, str(_VGGT_OMEGA_ROOT))
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    files = get_image_files(options.rgb_files)
    if options.limit is not None:
        files = files[:options.limit]

    depth_dir = options.output_dir / "depth"
    float_depth_dir = options.output_dir / FLOAT_DEPTH_DIR
    mask_dir = options.output_dir / "mask"
    intrinsics_dir = options.output_dir / "intrinsics"
    feature_dir = options.output_dir / "features"
    for directory in (depth_dir, float_depth_dir, mask_dir, intrinsics_dir):
        directory.mkdir(parents=True, exist_ok=True)
    if options.save_features:
        feature_dir.mkdir(parents=True, exist_ok=True)

    _logger.info(f"Loading {options.checkpoint}")
    load_start = time.time()
    model = VGGTOmega()
    model.load_state_dict(torch.load(options.checkpoint, map_location="cpu", mmap=True))
    model = model.cuda().eval()
    load_time = time.time() - load_start
    _logger.info(f"Loaded in {load_time:.1f}s")

    # The last layer is a 1x1 convolution from the fused decoder features to
    # 16 log-depths per cell; its input is what refinement can re-weight.
    head_inputs = []
    if options.save_features:
        projection = model.dense_head.proj
        projection.register_forward_hook(lambda module, inputs, output: head_inputs.append(inputs[0]))
        np.savez(
            options.output_dir / "head_proj.npz",
            weight=projection.weight.detach()[:, :, 0, 0].cpu().numpy(),  # [16, 256]
            bias=projection.bias.detach().cpu().numpy(),  # [16]
            shuffle_factor=model.dense_head.final_shuffle_factor,
        )

    inference_times = []
    overflow_total = 0
    valid_fractions = []
    normalization_factors = {}
    focal_ratios = []
    run_start = time.time()

    for position, rgb_file in enumerate(files):
        depth_file = depth_dir / f"{rgb_file.stem}.png"
        float_depth_file = float_depth_dir / f"{rgb_file.stem}.npy"
        mask_file = mask_dir / f"{rgb_file.stem}.png"
        intrinsics_file = intrinsics_dir / f"{rgb_file.stem}.txt"
        feature_file = feature_dir / f"{rgb_file.stem}.npy"
        required_files = [depth_file, float_depth_file, mask_file, intrinsics_file]
        if options.save_features:
            required_files.append(feature_file)
        if all(path.exists() for path in required_files) and not options.overwrite:
            continue

        with Image.open(rgb_file) as image:
            width, height = image.size
        # The loader center-crops outside this range, which would misalign the
        # depth with the RGB and its calibration.
        if not 0.5 <= height / width <= 2.0:
            raise ValueError(f"Aspect ratio of {rgb_file} is outside VGGT-Omega's uncropped range")

        # One frame per forward pass: no cross-view attention.
        images = load_and_preprocess_images(
            [str(rgb_file)], mode="balanced", image_resolution=options.image_resolution
        ).cuda()  # [1, 3, h, w]

        torch.cuda.synchronize()
        inference_start = time.time()
        head_inputs.clear()
        with torch.inference_mode():
            predictions = model(images)
        torch.cuda.synchronize()
        inference_times.append(time.time() - inference_start)

        network_size = images.shape[-2:]
        _, intrinsics = encoding_to_camera(predictions["pose_enc"], network_size)
        depth_hw = predictions["depth"].reshape(1, 1, *network_size)  # [1, 1, h, w]
        conf_hw = predictions["depth_conf"].reshape(1, 1, *network_size)  # [1, 1, h, w]

        # The whole image was resized without cropping, so stretching back to
        # the input size restores pixel alignment.
        depth_HW = F.interpolate(depth_hw, (height, width), mode="bilinear", align_corners=False)[0, 0]
        conf_HW = F.interpolate(conf_hw, (height, width), mode="bilinear", align_corners=False)[0, 0]
        mask_HW = torch.isfinite(depth_HW) & (depth_HW > 0) & (conf_HW >= options.min_confidence)
        if not mask_HW.any():
            raise RuntimeError(f"VGGT-Omega produced no valid depth for {rgb_file}")

        factor = options.median_depth / float(depth_HW[mask_HW].median())
        normalization_factors[rgb_file.stem] = factor
        overflow_total += write_depth_maps(
            depth_HW * factor, mask_HW, depth_file, float_depth_file, mask_file
        )
        valid_fractions.append(float(mask_HW.float().mean()))

        # The camera head predicts a centred principal point on the network grid.
        intrinsics = intrinsics[0, 0].cpu().numpy()
        fx = intrinsics[0, 0] * width / network_size[1]
        fy = intrinsics[1, 1] * height / network_size[0]
        intrinsics_file.write_text(f"{fx:.6f} {fy:.6f} {width / 2:.6f} {height / 2:.6f}\n")
        if options.save_features:
            if len(head_inputs) != 1:
                raise RuntimeError(f"Expected one depth-head call per image, got {len(head_inputs)}")
            np.save(feature_file, head_inputs[0][0].half().cpu().numpy())  # [256, h, w]
        if options.intrinsics_dir is not None:
            given_fx, _ = read_image_focals(options.intrinsics_dir, rgb_file.stem)
            focal_ratios.append(fx / given_fx)

        if (position + 1) % 25 == 0 or position + 1 == len(files):
            _logger.info(f"{position + 1}/{len(files)}  "
                         f"{np.mean(inference_times):.2f}s/img  "
                         f"valid {np.mean(valid_fractions) * 100:.1f}%")

    total_time = time.time() - run_start
    meta = {
        "checkpoint": str(options.checkpoint),
        "checkpoint_sha256": checkpoint_fingerprint(options.checkpoint),
        "model_version": "vggt-omega",
        "views_per_forward_pass": 1,
        "rgb_files": options.rgb_files,
        "image_count": len(files),
        "focal_source": "predicted_by_model",
        "fov_x_focal_convention": "not_applicable",
        "intrinsics_dir": (
            str(options.intrinsics_dir) if options.intrinsics_dir is not None else None
        ),
        "focal_x_ratio_predicted_to_given_median": (
            float(np.median(focal_ratios)) if focal_ratios else None
        ),
        "image_resolution": options.image_resolution,
        "min_confidence": options.min_confidence,
        "saved_features": options.save_features,
        "feature_units": "float16 [256, h, w] input of dense_head.proj, before normalization",
        "metric_depth": False,
        "median_depth_normalization": options.median_depth,
        "normalization_factors": normalization_factors,
        "depth_units": "uint16 millimetres of per-image normalized depth, 0 = invalid",
        "float_depth_units": "float32 per-image normalized depth in depth_float/*.npy, 0 = invalid",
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
    if focal_ratios:
        _logger.info(
            f"  predicted/given fx: median {np.median(focal_ratios):.3f}, "
            f"range {np.min(focal_ratios):.3f}-{np.max(focal_ratios):.3f}"
        )
    if overflow_total:
        _logger.info(f"  {overflow_total} pixels beyond 65.535 normalized units written as invalid in the PNG (kept in depth_float/)")


if __name__ == '__main__':
    main()
