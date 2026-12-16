"""Prepare a uniformly sampled ScanNet++ DSLR image set, its GT model, and cached VGGT output.

Matches the EPO paper protocol: at most 150 undistorted DSLR frames uniformly
sampled from the sorted sequence. ScanNet++ ships nerfstudio poses, so the
selected frames' poses are written as a COLMAP model to ``<output>/gt_sparse``.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from run_all_eth3d_base_models import epo_base_model, prepare_epo_base_model


def write_gt_model(path, transforms, frames):
    """Write nerfstudio camera-to-world (OpenGL) poses as a COLMAP world-to-camera model."""
    path.mkdir(parents=True, exist_ok=True)
    fx, fy, cx, cy = (transforms[key] for key in ("fl_x", "fl_y", "cx", "cy"))
    (path / "cameras.txt").write_text(
        f"1 PINHOLE {transforms['w']} {transforms['h']} {fx} {fy} {cx} {cy}\n")
    lines = []
    for image_id, frame in enumerate(frames, start=1):
        cam_to_world = np.asarray(frame["transform_matrix"], dtype=np.float64)
        cam_to_world[:3, 1:3] *= -1  # OpenGL (y up, z back) to OpenCV (y down, z forward)
        world_to_cam = np.linalg.inv(cam_to_world)
        qx, qy, qz, qw = Rotation.from_matrix(world_to_cam[:3, :3]).as_quat()
        tx, ty, tz = world_to_cam[:3, 3]
        lines += [f"{image_id} {qw} {qx} {qy} {qz} {tx} {ty} {tz} 1 {frame['file_path']}", ""]
    (path / "images.txt").write_text("\n".join(lines) + "\n")
    (path / "points3D.txt").write_text("")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="09c1414f1b")
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/scannetpp"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=150)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--include-bad", action="store_true",
                        help="Keep frames ScanNet++ flags as is_bad (blurry or unreliable)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    dslr = args.dataset_root / args.scene / "dslr"
    image_dir = dslr / "resized_undistorted_images"
    transforms_path = dslr / "nerfstudio/transforms_undistorted.json"
    if not image_dir.is_dir() or not transforms_path.is_file():
        parser.error(f"Missing ScanNet++ DSLR images or nerfstudio poses: {dslr}")
    transforms = json.loads(transforms_path.read_text())
    frames = sorted((frame for frame in transforms["frames"] + transforms.get("test_frames", [])
                     if args.include_bad or not frame.get("is_bad", False)),
                    key=lambda frame: frame["file_path"])
    if args.max_images < 2 or len(frames) < 2:
        parser.error("At least two source images and --max-images >= 2 are required")
    indices = np.linspace(0, len(frames) - 1, min(args.max_images, len(frames)), dtype=int)
    selected = [frames[index] for index in indices]
    names = [frame["file_path"] for frame in selected]
    files = [(image_dir / name).resolve() for name in names]
    if missing := [str(path) for path in files if not path.is_file()]:
        parser.error(f"Images listed in {transforms_path} are missing: {missing[:3]}")
    settings = {key: os.environ.get(key, default) for key, default in (
        ("EPO_CAMERA_MODEL", "SIMPLE_PINHOLE"), ("EPO_EARLY_STOP", "pose"),
        ("EPO_BA_QUERY_POINTS", "2048"), ("EPO_BA_QUERY_FRAMES", "10"))}
    settings["iterations"] = args.iterations
    if epo_base_model()[0] != "vggt":  # unchanged manifests for the existing VGGT runs
        settings["base_model"] = epo_base_model()[0]
    settings["include_bad"] = args.include_bad
    manifest = {"scene": args.scene, "images": [str(path) for path in files],
                "names": names, "settings": settings}
    print(f"{args.scene}: uniformly selected {len(selected)}/{len(frames)} images; "
          f"{names[0]} ... {names[-1]}", flush=True)
    print(f"Comparison settings: {settings}", flush=True)
    if args.dry_run:
        return
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "inputs.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        parser.error("Image selection or settings changed; choose a fresh output directory")
    inputs = output / "input_images"
    inputs.mkdir(exist_ok=True)
    if {p.name for p in inputs.iterdir()} - set(names):
        parser.error(f"Unexpected images in {inputs}")
    for name, source in zip(names, files):
        link = inputs / name
        if link.is_symlink() or link.exists():
            if link.resolve() != source:
                parser.error(f"Input image points to a different source: {link}")
        else:
            link.symlink_to(source)
    write_gt_model(output / "gt_sparse", transforms, selected)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    target = output / "raw/sparse_vggt"
    prepare_epo_base_model(inputs, target, set(names), parser.error)


if __name__ == "__main__":
    main()
