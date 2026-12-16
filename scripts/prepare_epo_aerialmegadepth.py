"""Prepare an AerialMegaDepth image set in the layout used by the EPO evaluator.

Read ``images/`` and ``gt_sparse/`` from a subset created by
``setup_aerialmegadepth_subsets.py``. Select up to ``--max-images`` in sorted
frame order, then write the selected reference cameras and base model.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from run_all_eth3d_base_models import epo_base_model, prepare_epo_base_model


def read_gt_images(path):
    """``{name: images.txt line}`` of a COLMAP text model with one camera."""
    lines = [line for line in (path / "images.txt").read_text().splitlines() if line.strip()]
    return {line.split()[9]: line for line in lines if len(line.split()) == 10}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, help="Name of the prepared AerialMegaDepth subset")
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="Directory containing the prepared subsets")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=150)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    scene = args.dataset_root / args.scene
    if not (scene / "gt_sparse/images.txt").is_file():
        parser.error(f"Missing reference model: {scene / 'gt_sparse/images.txt'}")
    gt = read_gt_images(scene / "gt_sparse")
    frames = sorted(gt)
    if args.max_images < 2 or len(frames) < 2:
        parser.error("At least two source images and --max-images >= 2 are required")
    indices = np.linspace(0, len(frames) - 1, min(args.max_images, len(frames)), dtype=int)
    names = [frames[index] for index in indices]
    files = [(scene / "images" / name).resolve() for name in names]
    if missing := [str(path) for path in files if not path.is_file()]:
        parser.error(f"Images in {scene / 'gt_sparse'} are missing: {missing[:3]}")
    settings = {key: os.environ.get(key, default) for key, default in (
        ("EPO_CAMERA_MODEL", "SIMPLE_PINHOLE"), ("EPO_EARLY_STOP", "pose"),
        ("EPO_BA_QUERY_POINTS", "2048"), ("EPO_BA_QUERY_FRAMES", "10"))}
    settings["base_model"] = epo_base_model()[0]
    manifest = {"scene": args.scene, "images": [str(path) for path in files],
                "names": names, "settings": settings}
    print(f"{args.scene}: selected {len(names)}/{len(frames)} images; {names[0]} ... {names[-1]}",
          flush=True)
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
    gt_out = output / "gt_sparse"
    gt_out.mkdir(exist_ok=True)
    (gt_out / "cameras.txt").write_text((scene / "gt_sparse/cameras.txt").read_text())
    (gt_out / "images.txt").write_text("".join(f"{gt[name]}\n\n" for name in names))
    (gt_out / "points3D.txt").write_text("")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    prepare_epo_base_model(inputs, output / "raw/sparse_vggt", set(names), parser.error)


if __name__ == "__main__":
    main()
