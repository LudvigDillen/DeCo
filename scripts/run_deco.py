#!/usr/bin/env python3
"""Run VGGT-Omega and DeCo refinement on a folder of overlapping images."""

import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EPO = ROOT / "third_party/epo"

DECO_OPTIONS = (
    "--depth-parameterization", "vggt-features",
    "--optimizer", "auto",
    "--depth-feature-variance-fraction", "0.95",
    "--lm-iterations", "50",
    "--lm-depth-start", "0.5",
    "--lm-edge-samples", "0",
    "--lm-clamp-iterations", "25",
    "--lm-pairs-per-image", "0",
    "--clamp-start", "10",
    "--clamp-end", "1.5",
    "--huber-delta", "0.75",
    "--save-dense-depth",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Input image folder")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local VGGT-Omega 416 weights")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    images, checkpoint, output = (
        path.expanduser() for path in (args.images, args.checkpoint, args.output)
    )

    if not images.is_dir():
        parser.error(f"Image directory does not exist: {images}")
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    if output.exists() or output.is_symlink():
        parser.error(f"Choose a new output directory: {output}")
    if not (EPO / "demo_epo.py").is_file():
        parser.error("Initialize the EPO submodule as described in docs/development-setup.md")

    import torch

    if not torch.cuda.is_available():
        parser.error("DeCo refinement requires a CUDA GPU")

    sys.path.insert(0, str(EPO))
    from wrapper import load_wrapper_class

    os.environ["VGGT_OMEGA_RESOLUTION"] = "416"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".deco-", dir=output.parent) as temp:
        result = Path(temp) / "result"
        base = result / "sparse_vggt_omega"
        model = load_wrapper_class("vggt_omega")(str(checkpoint))
        model.forward(str(images), str(base), max_images=-1, save_features=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        python_path = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
        subprocess.run(
            [
                sys.executable, str(EPO / "demo_epo.py"),
                "--images_path", str(images),
                "--model_output", str(base),
                "--model", "vggt_omega",
                "--output_path", str(result),
                "--camera_model", "SIMPLE_PINHOLE",
                "--residual-type", "dtf",
                "--depth-residual-threshold", "0.1",
                "--max_iterations", "2000",
                "--early_stop", "pose",
                *DECO_OPTIONS,
            ],
            env={**os.environ, "PYTHONPATH": python_path},
            check=True,
        )
        result.rename(output)

    print(f"DeCo outputs saved to {output}")


if __name__ == "__main__":
    main()
