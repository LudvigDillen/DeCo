#!/usr/bin/env python3
"""Run VGGSfM-tracked bundle adjustment on a cached VGGT reconstruction."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/epo"))
from wrapper.vggsfm_ba_wrapper import run_scene  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-model", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-query-pts", type=int, default=4096)
    parser.add_argument("--query-frame-num", type=int, default=30)
    parser.add_argument("--vis-thresh", type=float, default=0.3)
    parser.add_argument("--max-reproj-error", type=float, default=10.0)
    parser.add_argument("--max-points-num", type=int, default=65536)
    parser.add_argument("--shared-camera", action=argparse.BooleanOptionalAction, default=True,
                        help="One camera for all images (default); --no-shared-camera keeps one "
                             "per image, for image sets whose focal length varies")
    parser.add_argument("--camera-type", choices=("PINHOLE", "SIMPLE_PINHOLE"), default="PINHOLE")
    parser.add_argument("--refine-principal-point", action=argparse.BooleanOptionalAction,
                        default=True, help="Refine the principal point in BA (default, as vggt's BA)")
    args = parser.parse_args()
    # Check the BA-only dependencies before loading the scene onto the GPU.
    try:
        from vggt.dependency.track_predict import predict_tracks  # noqa: F401
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}. Install with: conda run -n epo python -m pip install "
                     "-r scripts/requirements_epo_ba.txt")
    torch.manual_seed(42)
    print(f"VGGT + BA: {run_scene(args.initial_model, args.images, args.output, args)}")


if __name__ == "__main__":
    main()
