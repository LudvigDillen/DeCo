#!/usr/bin/env python3
"""Score ScanNet++ and AerialMegaDepth reconstructions: relative-pose AUC and dense-cloud F1.

The companion to ``evaluate_eth3d_multiview.py``, with the same arms
(``--runs/<arm>``), working grid, Sim(3) on each arm's cameras,
tolerances, and ``metrics.json`` layout. The ground truth differs by dataset.

* Poses: the ScanNet++ DSLR poses (``--gt-model``, written by
  ``prepare_epo_scannetpp.py``), metric and registered to the laser scan.
* Geometry: ScanNet++ ships no scan in our download, but a depth map rendered
  from the laser-scan mesh for every DSLR image. The GT cloud lifts those maps,
  sampled on the working grid at the same pixel stride, with the GT cameras.
  Each arm's cloud uses only pixels where the rendered depth is valid (the
  counterpart of the ETH3D evaluator ignoring unobserved space), and F1 is
  computed with nearest neighbours in both directions.
* AerialMegaDepth uses ``--dataset aerialmegadepth``. It reads z-depth
  from ``<scene>/depth/<stem>.npy`` and cameras from the exported COLMAP model.
* Mask: no VGGT-Omega confidence mask by default. Indoors the rendered depth
  already marks where there is surface, and on the scenes where VGGT-Omega fails
  its confidence collapses (e.g. no pixel above ETH3D's 2.5 on cc5237fd77),
  which would drop those scenes from the depth evaluation.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "third_party/epo"))

from depth_refinement.point_cloud import lift_depth_array_to_world  # noqa: E402
from depth_refinement.scannetpp import cloud_scores, read_exr_depth  # noqa: E402
from evaluate_eth3d_multiview import (  # noqa: E402
    AUC_THRESHOLDS, align_poses, discover_arms, fit_sim3, grid_intrinsics, load_base, radial_distortion,
    read_model, stem, write_metrics,
)
from helpers.benchmark_pose import evaluate_scene  # noqa: E402
from helpers.utils_benchmark_pose import compute_AUC  # noqa: E402


def gt_depth_on_grid(path, hw):
    """GT depth (EXR or .npy) sampled (nearest) at the working grid's pixel centres; zeros if missing."""
    if not path.is_file():
        return np.zeros(hw, np.float32)
    depth = np.load(path) if path.suffix == ".npy" else read_exr_depth(path)
    height, width = depth.shape
    rows = ((np.arange(hw[0]) + 0.5) * height / hw[0]).astype(int)
    columns = ((np.arange(hw[1]) + 0.5) * width / hw[1]).astype(int)
    depth = depth[np.ix_(rows, columns)]
    return np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--dataset", choices=("scannetpp", "aerialmegadepth"), default="scannetpp",
                        help="Reference depth format")
    parser.add_argument("--dataset-root", type=Path,
                        help="Scene root (defaults to datasets/scannetpp or out/aerialmegadepth_val/subsets)")
    parser.add_argument("--gt-model", type=Path, required=True,
                        help="Reference COLMAP model (gt_sparse)")
    parser.add_argument("--base", type=Path, required=True,
                        help="Multi-view VGGT-Omega model with depths.pth (raw/sparse_vggt)")
    parser.add_argument("--runs", type=Path, required=True, help="Folder with one subfolder per arm")
    parser.add_argument("--output", type=Path, help="Default: <runs>/eval")
    parser.add_argument("--arms", nargs="*", help="Score only these arms (default: all found)")
    parser.add_argument("--confidence-threshold", type=float, default=0.0,
                        help="Shared mask: VGGT-Omega confidence (1 + exp) above this; 0: none")
    parser.add_argument("--point-stride", type=int, default=4,
                        help="Pixel stride of the dense and GT clouds; edge clouds always use 1")
    parser.add_argument("--tolerances", type=float, nargs="+",
                        default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--force", action="store_true",
                        help="Rescore the selected arms even if already scored; other arms are kept")
    args = parser.parse_args()

    aerial = args.dataset == "aerialmegadepth"
    default_root = ROOT / ("out/aerialmegadepth_val/subsets" if aerial else "datasets/scannetpp")
    dataset_root = args.dataset_root or default_root
    depth_dir = dataset_root / args.scene / ("depth" if aerial else "rendered_depth")
    if not depth_dir.is_dir() or not args.gt_model.is_dir():
        parser.error(f"Missing reference depth or COLMAP model: {depth_dir}, {args.gt_model}")
    output = (args.output or args.runs / "eval").resolve()
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.json"
    settings = {
        "confidence_threshold": args.confidence_threshold, "point_stride": args.point_stride,
        "tolerances_m": list(args.tolerances),
        "ground_truth": "aerialmegadepth_depth" if aerial else "rendered_depth",
    }
    legacy_settings = ({**settings, "ground_truth": "hypersim_depth"},) if aerial else ()
    previous = {}
    if metrics_path.is_file():
        saved = json.loads(metrics_path.read_text())
        if saved.get("settings") in (settings, *legacy_settings):
            previous = saved["arms"]
        else:
            print(f"Settings differ from {metrics_path}; rescoring every arm", flush=True)

    base_cameras = read_model(args.base)
    names = sorted(base_cameras)
    gt_cameras = read_model(args.gt_model)
    if set(gt_cameras) != set(names):
        parser.error(f"GT model and base model hold different images: {args.gt_model}")
    gt_poses = {name: (w2c[:3, :3], w2c[:3, 3]) for name, (_, w2c) in gt_cameras.items()}
    gt_c2w = {name: np.linalg.inv(w2c) for name, (_, w2c) in gt_cameras.items()}
    gt_centers = np.stack([gt_c2w[n][:3, 3] for n in names])
    gt_rotations = np.stack([gt_c2w[n][:3, :3] for n in names])
    base_depths, masks = load_base(args.base, base_cameras, args.confidence_threshold)
    base_depths = {stem(name): depth for name, depth in base_depths.items()}

    # GT cloud and per-image validity, on the working grid.
    gt_valid, gt_parts = {}, []
    for name in names:
        hw = masks[name].shape
        depth_filename = f"{Path(name).stem}.npy" if aerial else f"{name}.exr"
        depth = gt_depth_on_grid(depth_dir / depth_filename, hw)
        gt_valid[name] = depth > 0
        camera, _ = gt_cameras[name]
        points, _, _ = lift_depth_array_to_world(
            depth, gt_valid[name], grid_intrinsics(camera, hw), gt_c2w[name],
            stride=args.point_stride, max_depth=float("inf"),
        )
        gt_parts.append(points)
    gt_points = np.concatenate(gt_parts)
    missing = sum(not valid.any() for valid in gt_valid.values())
    print(f"GT cloud: {len(gt_points):,} points from {len(names) - missing}/{len(names)} images "
          "with reference depth", flush=True)

    arms = discover_arms(args.runs, args.base, base_depths)
    if args.arms:
        unknown = set(args.arms) - set(arms)
        if unknown:
            parser.error(f"Unknown arms {sorted(unknown)}; found {sorted(arms)}")
        arms = {name: arms[name] for name in args.arms}

    results = {}
    for arm, (model_dir, depths, seconds, source, sparse) in arms.items():
        source_mtime = source.stat().st_mtime
        cached = None if args.force else previous.get(arm)
        if cached is not None and cached.get("source_mtime", source_mtime) >= source_mtime:
            results[arm] = cached
            f1 = " ".join(f"{100 * value:5.1f}" for value in cached["scan"]["f1_score"])
            print(f"{arm:<28} AUC@5 {cached['auc_pct']['auc5']:6.2f}  F1 [{f1}]  (reused)", flush=True)
            continue
        started = time.perf_counter()
        cameras = read_model(model_dir)
        if set(cameras) != set(names):
            raise ValueError(f"{arm}: image set differs from the base model")
        errors, _ = evaluate_scene(gt_poses, {
            name: (w2c[:3, :3], w2c[:3, 3]) for name, (_, w2c) in cameras.items()
        })
        aucs = compute_AUC(errors["max_error"].to_numpy(), list(AUC_THRESHOLDS))

        camera_to_world = {name: np.linalg.inv(w2c) for name, (_, w2c) in cameras.items()}
        centers = np.stack([camera_to_world[n][:3, 3] for n in names])
        rotations = np.stack([camera_to_world[n][:3, :3] for n in names])
        if depths is None:  # VGGT + BA: the unrefined depth in BA's frame
            base_c2w = {n: np.linalg.inv(w2c) for n, (_, w2c) in base_cameras.items()}
            ba_scale, _, _ = align_poses(
                np.stack([base_c2w[n][:3, 3] for n in names]), centers,
                np.stack([base_c2w[n][:3, :3] for n in names]), rotations,
            )
            depths = {key: depth * ba_scale for key, depth in base_depths.items()}
        (scale, rotation, translation), inliers = fit_sim3(
            centers, gt_centers, rotations, gt_rotations, method="least-squares", max_error=0.0,
        )
        center_errors = np.linalg.norm(scale * centers @ rotation.T + translation - gt_centers, axis=1)

        stride = 1 if sparse else args.point_stride
        parts = []
        for name in names:
            camera, _ = cameras[name]
            depth = depths[stem(name)]
            if depth.shape != masks[name].shape:
                raise ValueError(f"{arm}: {name} depth {depth.shape} is not on the working grid")
            aligned = np.eye(4)
            aligned[:3, :3] = rotation @ camera_to_world[name][:3, :3]
            aligned[:3, 3] = scale * rotation @ camera_to_world[name][:3, 3] + translation
            valid = masks[name] & gt_valid[name] & np.isfinite(depth) & (depth > 0)
            points, _, _ = lift_depth_array_to_world(
                depth * scale, valid, grid_intrinsics(camera, depth.shape), aligned,
                stride=stride, max_depth=float("inf"),
            )
            parts.append(points)
        points = np.concatenate(parts)
        scores = cloud_scores(points, gt_points, args.tolerances)
        results[arm] = {
            "auc_pct": dict(zip((f"auc{t}" for t in AUC_THRESHOLDS), map(float, aucs))),
            "scan": {"phase": arm, "point_count": len(points), "gt_point_count": len(gt_points),
                     "tolerances_m": list(args.tolerances), **scores},
            "refinement_seconds": seconds,
            "sim3_scale": float(scale),
            "camera_center_error_median_m": float(np.median(center_errors)),
            "sim3_inliers": int(inliers.sum()),
            "max_radial_distortion": max(radial_distortion(c) for c, _ in cameras.values()),
            "evaluation_seconds": time.perf_counter() - started,
            "source_mtime": source_mtime,
        }
        f1 = " ".join(f"{100 * value:5.1f}" for value in scores["f1_score"])
        print(f"{arm:<28} AUC@5 {aucs[1]:6.2f}  F1 [{f1}]  {len(points):,} points, "
              f"centre error {np.median(center_errors):.3f} m", flush=True)
        write_metrics(metrics_path, args, names, settings, results, legacy_settings=legacy_settings)

    write_metrics(metrics_path, args, names, settings, results, legacy_settings=legacy_settings)
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
