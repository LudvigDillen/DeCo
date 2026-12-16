#!/usr/bin/env python3
"""Score multi-view ETH3D reconstructions: relative-pose AUC and dense-cloud F1.

Every arm starts from one multi-view VGGT-Omega reconstruction (``--base``) and
lives in ``--runs/<arm>`` as a COLMAP model plus, for EPO-style arms,
``dense_depths.pth`` from ``demo_epo.py --save-dense-depth``. Each arm is scored
the same way:

* Pose: AUC of the relative-pose error over all image pairs (EPO's metric; no
  alignment needed).
* Depth: one Sim(3), fitted on the arm's own camera centres and orientations,
  maps its cameras and depth into the metric ETH3D frame; the depth maps are
  fused into one cloud and scored by the ETH3D evaluator. ``--alignment ransac``
  first finds the inlier cameras with LO-RANSAC on the centres (pycolmap) and
  fits on those only.

All arms use EPO's working grid (the image resized to 518 px) and the same mask:
VGGT-Omega's confidence above ``--confidence-threshold``. The raw base model and
VGGT-Omega + BA use the unrefined depth; BA's depth is rescaled to BA's frame
by the similarity between the base and BA cameras. EPO-affine arms are scored
three ways: their edge pixels only, and spread densely by nearest neighbour and
by normalized convolution (see third_party/epo/helpers/dense_depth.py), and as EPO
leaves them without densification (``-raw``: the unrefined depth map with the refined
depth written in at the edge pixels). Arms run with EPO's ``--densify`` are scored on
Any2Full's completed depth.

Results go to ``metrics.json`` (least squares) or ``metrics_ransac.json``. An arm
already scored with the same settings, and not changed since, is reused, so
adding arms only scores the new ones; ``--force`` rescores everything.
"""

import argparse
import fcntl
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pycolmap
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "third_party/epo"))

from depth_refinement.eth3d.evaluation import (  # noqa: E402
    evaluate_cloud, resolve_evaluator, write_binary_point_cloud,
)
from depth_refinement.point_cloud import lift_depth_array_to_world  # noqa: E402
from helpers.benchmark_pose import evaluate_scene  # noqa: E402
from helpers.load import _process_single_depth  # noqa: E402
from helpers.utils_benchmark_pose import compute_AUC  # noqa: E402

EPO_IMAGES_SIZE = 518  # demo_epo.py's working resolution; the dense maps live on this grid
AUC_THRESHOLDS = (3, 5, 10)


def stem(name):
    return Path(name).with_suffix("").as_posix()


def read_model(path):
    model = pycolmap.Reconstruction(str(path))
    cameras = {}
    for image in model.images.values():
        cam_from_world = image.cam_from_world
        cam_from_world = cam_from_world() if callable(cam_from_world) else cam_from_world
        world_to_camera = np.eye(4)
        world_to_camera[:3] = cam_from_world.matrix()
        cameras[image.name] = (model.cameras[image.camera_id], world_to_camera)
    return cameras


def grid_intrinsics(camera, hw):
    """``camera``'s pinhole K on the ``hw`` working grid, integer pixel centres."""
    if camera.model.name not in {"SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
        raise ValueError(f"Unsupported camera model {camera.model.name}")
    K = np.array(camera.calibration_matrix(), dtype=np.float64)
    height, width = hw
    scale = np.diag([width / camera.width, height / camera.height, 1.0])
    K = scale @ K
    K[:2, 2] -= 0.5  # COLMAP puts pixel centres at +0.5
    return K


def radial_distortion(camera):
    return float(abs(camera.params[3])) if camera.model.name in {"SIMPLE_RADIAL", "RADIAL"} else 0.0


def load_base(base_dir, cameras, threshold):
    """Unrefined depth and the shared confidence mask on EPO's working grid."""
    depth_data = torch.load(base_dir / "depths.pth", map_location="cpu", weights_only=True)
    depths, masks = {}, {}
    for name, (camera, _) in cameras.items():
        info = {"coords": torch.tensor([0, 0, 0, 0, camera.width, camera.height])}
        _, depth, confidence = _process_single_depth(
            depth_data, name, info, EPO_IMAGES_SIZE, False, True
        )
        if depth is None or confidence is None:
            raise ValueError(f"No depth or confidence for {name} in {base_dir}")
        depth = depth.float().numpy()
        masks[name] = np.isfinite(depth) & (depth > 0) & (confidence.float().numpy() > threshold)
        depths[name] = np.where(masks[name], depth, 0).astype(np.float32)
    return depths, masks


def arm_seconds(arm_dir, model_dir):
    logs = model_dir / "training_logs.json"
    if logs.is_file():
        return json.loads(logs.read_text())["timings"]["total_optimization"]
    timing = arm_dir / "timing.json"
    if timing.is_file():
        return json.loads(timing.read_text())["refinement_seconds"]
    timings = model_dir / "timings.txt"
    if timings.is_file():  # VGGT + BA: tracking plus bundle adjustment
        values = dict(line.split(": ", 1) for line in timings.read_text().splitlines())
        return sum(float(values[key].removesuffix(" s"))
                   for key in ("track_establishment", "bundle_adjustment") if key in values)
    return None


def align_poses(source: np.ndarray, target: np.ndarray,
                source_rotations: np.ndarray, target_rotations: np.ndarray):
    """Map EPO into ETH3D using camera orientations and center-derived scale."""
    source_mean, target_mean = source.mean(0), target.mean(0)
    centered_source, centered_target = source - source_mean, target - target_mean
    orientation_products = target_rotations @ source_rotations.transpose(0, 2, 1)
    u, _, vt = np.linalg.svd(orientation_products.sum(0))
    rotation = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    scale = np.sum((centered_source @ rotation.T) * centered_target) / np.sum(
        centered_source**2
    )
    translation = target_mean - scale * rotation @ source_mean
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid EPO-to-ETH3D similarity scale")
    return scale, rotation, translation


def fit_sim3(centers, gt_centers, rotations, gt_rotations, *, method, max_error):
    """Sim(3) into the GT frame and the mask of cameras it was fitted on.

    ``ransac`` keeps the cameras whose centres LO-RANSAC accepts within
    ``max_error`` metres, then refits on them with orientations as well; it falls
    back to all cameras when fewer than three survive.
    """
    inliers = np.ones(len(centers), dtype=bool)
    if method == "ransac":
        options = pycolmap.RANSACOptions()
        options.max_error = max_error
        options.random_seed = 0
        result = pycolmap.estimate_sim3d_robust(centers, gt_centers, options)
        if result is not None and result["num_inliers"] >= 3:
            inliers = np.asarray(result["inlier_mask"], dtype=bool)
    scale, rotation, translation = align_poses(
        centers[inliers], gt_centers[inliers], rotations[inliers], gt_rotations[inliers]
    )
    return (scale, rotation, translation), inliers


def discover_arms(runs_dir, base_dir, base_depths):
    """``{arm: (model_dir, {name: depth}, seconds, source, sparse)}`` for every scoreable arm.

    ``source`` is the file whose modification time marks a changed arm. ``sparse``
    marks depth that holds only EPO's edge pixels, which is lifted at stride 1.
    """
    arms = {"vggt-omega": (base_dir, base_depths, 0.0, base_dir / "depths.pth", False)}
    ba_dir = runs_dir / "vggt-ba" / "sparse_vggt_ba"
    if (ba_dir / "images.txt").is_file() or (ba_dir / "images.bin").is_file():
        arms["vggt-ba"] = (ba_dir, None, arm_seconds(ba_dir.parent, ba_dir), ba_dir, False)
    for dense_path in sorted(runs_dir.glob("*/dense_depths.pth")):
        arm_dir = dense_path.parent
        model_dirs = sorted(path for path in arm_dir.glob("sparse_*") if path.is_dir())
        if len(model_dirs) != 1:
            raise ValueError(f"Expected one sparse_* model in {arm_dir}, found {model_dirs}")
        export = torch.load(dense_path, map_location="cpu", weights_only=True)
        images = export["images"]
        seconds = arm_seconds(arm_dir, model_dirs[0])
        variants = (
            {"edges": None, "raw": "base", "nn": "affine_nn", "interp": "affine_interp"}
            if export["parameterization"] == "affine" else {None: "dense"}
        )
        for suffix, key in variants.items():
            name = arm_dir.name if suffix is None else f"{arm_dir.name}-{suffix}"
            if key in (None, "base"):  # edge pixels at their refined depth, elsewhere 0 or raw
                depths = {}
                for image_stem, entry in images.items():
                    depth = (np.zeros(entry["base"].shape, np.float32) if key is None
                             else entry["base"].numpy().astype(np.float32, copy=True))
                    x, y = entry["edge_pixels"].numpy().T
                    depth[y, x] = entry["edge_depth"].numpy()
                    depths[image_stem] = depth
            else:
                depths = {image_stem: entry[key].numpy() for image_stem, entry in images.items()}
            arms[name] = (model_dirs[0], depths, seconds, dense_path, key is None)
    # EPO's own densification (demo_epo.py --densify): Any2Full's completion of the edge
    # depths in <arm>/dense_<model>_epo. Its network time adds to EPO's optimization time.
    for dense_path in sorted(runs_dir.glob("*/dense_*_epo/depths.pth")):
        arm_dir, dense_dir = dense_path.parents[1], dense_path.parent
        model_dir = arm_dir / dense_dir.name.replace("dense", "sparse", 1)
        timings = dict(line.split(": ", 1) for line in (dense_dir / "timings.txt").read_text().splitlines())
        seconds = arm_seconds(arm_dir, model_dir) + float(timings["any2full_forward"].removesuffix(" s"))
        export = torch.load(dense_path, map_location="cpu", weights_only=True)
        depths = {image_stem: entry["depth"].float().numpy() for image_stem, entry in export.items()}
        arms[arm_dir.name] = (model_dir, depths, seconds, dense_path, False)
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    dataset_root = os.environ.get("ETH3D_ROOT") or None
    parser.add_argument("--dataset-root", type=Path, default=dataset_root,
                        required=dataset_root is None,
                        help="Directory containing eth3d_processed/ (or set ETH3D_ROOT)")
    parser.add_argument("--base", type=Path, required=True,
                        help="Multi-view VGGT-Omega model with depths.pth (sparse_vggt_omega)")
    parser.add_argument("--runs", type=Path, required=True, help="Folder with one subfolder per arm")
    parser.add_argument("--output", type=Path, help="Default: <runs>/eval")
    parser.add_argument("--arms", nargs="*", help="Score only these arms (default: all found)")
    parser.add_argument("--confidence-threshold", type=float, default=2.5,
                        help="Shared mask: VGGT-Omega confidence (1 + exp) above this")
    parser.add_argument("--point-stride", type=int, default=1,
                        help="Pixel stride of the dense clouds; edge clouds always use 1")
    parser.add_argument("--max-depth", type=float, default=float("inf"),
                        help="Drop points farther than this, in metres after alignment")
    parser.add_argument("--tolerances", type=float, nargs="+",
                        default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--alignment", choices=("least-squares", "ransac"), default="least-squares",
                        help="Sim(3) to the GT frame: all cameras, or LO-RANSAC inliers on the centres")
    parser.add_argument("--ransac-max-error", type=float, default=0.05,
                        help="RANSAC inlier threshold on camera centres, in metres")
    parser.add_argument("--force", action="store_true", help="Rescore the selected arms even if already scored; other arms are kept")
    parser.add_argument("--keep-clouds", action="store_true")
    args = parser.parse_args()

    scene_dir = args.dataset_root / "eth3d_processed" / args.scene
    pose_dir, scan_path = scene_dir / "poses", scene_dir / "dslr_scan_eval" / "scan_alignment.mlp"
    if not pose_dir.is_dir() or not scan_path.is_file():
        parser.error(f"Missing ETH3D GT poses or scan alignment in {scene_dir}")
    output = (args.output or args.runs / "eval").resolve()
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / ("metrics.json" if args.alignment == "least-squares" else "metrics_ransac.json")
    settings = {
        "confidence_threshold": args.confidence_threshold, "point_stride": args.point_stride,
        "tolerances_m": list(args.tolerances), "max_depth": args.max_depth,
        "alignment": args.alignment,
        "ransac_max_error_m": args.ransac_max_error if args.alignment == "ransac" else None,
    }
    previous = {}
    if metrics_path.is_file():
        saved = json.loads(metrics_path.read_text())
        # Files from before the settings block were least squares, without a depth cap.
        saved_settings = saved.get("settings") or {
            "confidence_threshold": saved.get("confidence_threshold"),
            "point_stride": saved.get("point_stride"), "tolerances_m": saved.get("tolerances_m"),
            "max_depth": float("inf"), "alignment": "least-squares", "ransac_max_error_m": None,
        }
        if saved_settings == settings:
            previous = saved["arms"]
        else:
            print(f"Settings differ from {metrics_path}; rescoring every arm", flush=True)

    base_cameras = read_model(args.base)
    names = sorted(base_cameras)
    gt_world_to_camera = {
        name: np.load(pose_dir / f"{stem(name)}.npy", allow_pickle=False) for name in names
    }
    gt_poses = {name: (w2c[:3, :3], w2c[:3, 3]) for name, w2c in gt_world_to_camera.items()}
    gt_centers = np.stack([np.linalg.inv(gt_world_to_camera[n])[:3, 3] for n in names])
    gt_rotations = np.stack([gt_world_to_camera[n][:3, :3].T for n in names])
    base_depths, masks = load_base(args.base, base_cameras, args.confidence_threshold)
    base_depths = {stem(name): depth for name, depth in base_depths.items()}
    arms = discover_arms(args.runs, args.base, base_depths)
    if args.arms:
        unknown = set(args.arms) - set(arms)
        if unknown:
            parser.error(f"Unknown arms {sorted(unknown)}; found {sorted(arms)}")
        arms = {name: arms[name] for name in args.arms}
    evaluator = resolve_evaluator()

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
            centers, gt_centers, rotations, gt_rotations,
            method=args.alignment, max_error=args.ransac_max_error,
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
            valid = masks[name] & np.isfinite(depth) & (depth > 0)
            points, _, _ = lift_depth_array_to_world(
                depth * scale, valid, grid_intrinsics(camera, depth.shape), aligned,
                stride=stride, max_depth=args.max_depth,
            )
            parts.append(points)
        points = np.concatenate(parts)
        cloud_path = output / f"{arm}.ply"
        write_binary_point_cloud(cloud_path, points)
        metrics, log = evaluate_cloud(
            evaluator, scan_path, cloud_path, args.tolerances, phase=arm, point_count=len(points),
        )
        (output / f"{arm}_evaluator.log").write_text(log)
        if not args.keep_clouds:
            cloud_path.unlink()
        results[arm] = {
            "auc_pct": dict(zip((f"auc{t}" for t in AUC_THRESHOLDS), map(float, aucs))),
            "scan": asdict(metrics),
            "refinement_seconds": seconds,
            "sim3_scale": float(scale),
            "camera_center_error_median_m": float(np.median(center_errors)),
            "sim3_inliers": int(inliers.sum()),
            "max_radial_distortion": max(radial_distortion(c) for c, _ in cameras.values()),
            "evaluation_seconds": time.perf_counter() - started,
            "source_mtime": source_mtime,
        }
        f1 = " ".join(f"{100 * value:5.1f}" for value in metrics.f1_score)
        print(f"{arm:<28} AUC@5 {aucs[1]:6.2f}  F1 [{f1}]  {len(points):,} points, "
              f"Sim(3) on {int(inliers.sum())}/{len(names)} cameras", flush=True)
        # Save after every arm, so a timeout keeps what is done.
        write_metrics(metrics_path, args, names, settings, results)

    write_metrics(metrics_path, args, names, settings, results)
    print(f"Metrics: {metrics_path}")


def write_metrics(path, args, names, settings, results, *, legacy_settings=()):
    """Merge ``results`` into ``path`` under a lock, keeping arms other scorers wrote.

    Several scorers may run on one scene at once (e.g. a queued job and an
    interactive run on different arms), so the file is re-read just before writing.
    """
    with open(path.with_name(path.name + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        arms = {}
        if path.is_file():
            saved = json.loads(path.read_text())
            if saved.get("settings") in (settings, *legacy_settings):
                arms = saved["arms"]
        arms.update(results)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps({
            "scene": args.scene, "base": str(args.base), "image_count": len(names),
            "settings": settings, "arms": arms,
        }, indent=2) + "\n")
        temporary.replace(path)


if __name__ == "__main__":
    main()
