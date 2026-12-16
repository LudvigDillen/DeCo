#!/usr/bin/env python3
"""Generate cached base-model reconstructions for every processed ETH3D scene."""

import argparse
import gc
import os
import sys
import traceback
from pathlib import Path

import pycolmap
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/epo"))
from wrapper import WRAPPERS, load_wrapper_class  # noqa: E402


def image_names(image_dir):
    return {
        path.name for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }


def cache_state(output, names):
    """Distinguish complete caches, empty targets, and unsafe partial results."""
    if not output.exists() or not any(output.iterdir()):
        return "missing"
    required = ("cameras.txt", "images.txt", "points3D.txt", "depths.pth")
    if not all((output / filename).is_file() for filename in required):
        return "incomplete"
    try:
        reconstruction = pycolmap.Reconstruction(str(output))
        saved_names = {image.name for image in reconstruction.images.values()}
        if saved_names != names:
            return "incomplete"
        depths = torch.load(output / "depths.pth", map_location="cpu", weights_only=True)
        if set(depths) != {Path(name).with_suffix("").as_posix() for name in names}:
            return "incomplete"
    except Exception:
        return "incomplete"
    return "complete"


def epo_base_model():
    """Base model for the EPO comparisons: ``EPO_BASE_MODEL`` (default vggt).

    ``EPO_BASE_MODEL_PATH`` overrides the registry checkpoint, which VGGT-Omega
    needs because its Hugging Face checkpoint is gated.
    """
    name = os.environ.get("EPO_BASE_MODEL", "vggt")
    if name not in WRAPPERS:
        raise SystemExit(f"EPO_BASE_MODEL must be one of {sorted(WRAPPERS)}, got {name!r}")
    return name, os.environ.get("EPO_BASE_MODEL_PATH") or WRAPPERS[name][2]


def prepare_epo_base_model(images, target, names, error):
    """Run the EPO base model on ``images`` into ``target`` unless a complete cache is already there.

    The folder keeps the name ``raw/sparse_vggt`` for every base model, so the
    downstream scripts do not change; ``inputs.json`` records which model it is.
    VGGT-Omega also writes ``features.pth`` for the vggt-features parameterization.
    """
    name, path = epo_base_model()
    if cache_state(target, names) == "missing":
        run_base_model(load_wrapper_class(name)(path, cuda_id=0), name, images, target)
    if cache_state(target, names) != "complete":
        error(f"Incomplete {name} cache requires inspection: {target}")
    if name == "vggt_omega" and not (target / "features.pth").is_file():
        error(f"VGGT-Omega cache has no features.pth: {target}")


def run_base_model(model, model_name, images, output):
    kwargs = dict(max_images=-1, use_ba=False, save_depth=True)
    if model_name == "vggt_omega":
        kwargs["save_features"] = True
    try:
        model.forward(str(images), str(output), **kwargs)
    except ValueError as exc:
        if model_name != "vggt" or str(exc) != "need at least one array to concatenate":
            raise
        # The default 2.5 confidence cutoff selected no points. This cutoff
        # affects the saved sparse cloud, not VGGT's predicted poses or depths.
        print("No VGGT points passed confidence 2.5; retrying at 1.0", flush=True)
        model.forward(str(images), str(output), conf_thres_value=1.0, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(WRAPPERS), default="vggt")
    parser.add_argument("--model-path", help="Override the model registry's checkpoint")
    dataset_root = os.environ.get("ETH3D_ROOT") or None
    parser.add_argument("--dataset-root", type=Path, default=dataset_root,
                        required=dataset_root is None,
                        help="Directory containing eth3d_processed/ (or set ETH3D_ROOT)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "out/epo")
    parser.add_argument("--status-file", type=Path, help="Override the status report path")
    parser.add_argument("--cuda-id", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("scenes", nargs="*", help="Default: all processed ETH3D scenes")
    args = parser.parse_args()

    processed = args.dataset_root / "eth3d_processed"
    if not processed.is_dir():
        parser.error(f"Missing processed ETH3D directory: {processed}")
    scenes = args.scenes or sorted(
        path.name for path in processed.iterdir()
        if path.is_dir() and (path / "undistorted_images").is_dir()
    )
    if not scenes:
        parser.error(f"No processed ETH3D scenes found in {processed}")

    pending, status = [], {}
    for scene in scenes:
        images = processed / scene / "undistorted_images"
        names = image_names(images) if images.is_dir() else set()
        output = args.output_root / scene / f"sparse_{args.model}"
        state = cache_state(output, names) if names else "missing_images"
        status[scene] = state
        print(f"{scene:<18} {state:<15} {len(names):>3} images  {output}", flush=True)
        if state == "missing":
            pending.append((scene, images, output, names))

    if pending and not args.dry_run:
        wrapper_class = load_wrapper_class(args.model)
        checkpoint = args.model_path or WRAPPERS[args.model][2]
        model = wrapper_class(checkpoint, cuda_id=args.cuda_id)
        for scene, images, output, names in pending:
            print(f"\nRunning {args.model} on {scene} ({len(names)} images)", flush=True)
            try:
                run_base_model(model, args.model, images, output)
                status[scene] = cache_state(output, names)
            except Exception:
                traceback.print_exc()
                status[scene] = "failed"
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"{scene}: {status[scene]}", flush=True)

    if not args.dry_run:
        status_path = args.status_file or args.output_root / f"base_{args.model}_status.tsv"
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(
            "scene\tstatus\n" + "".join(
                f"{scene}\t{state}\n" for scene, state in status.items()
            )
        )
        print(f"Status: {status_path}")
    acceptable = {"complete", "missing"} if args.dry_run else {"complete"}
    failures = {scene: state for scene, state in status.items()
                if state not in acceptable}
    print(f"Complete: {sum(state == 'complete' for state in status.values())}/{len(scenes)}")
    if failures:
        print(f"Needs attention: {failures}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
