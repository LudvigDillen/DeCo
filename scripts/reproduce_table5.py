#!/usr/bin/env python3
"""Run the DeCo Table 5 ETH3D ablation or summarize its three-repetition outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from reproduce_table1 import (
    CHECKPOINT_SHA256,
    CONFIDENCE,
    DATASETS,
    EPO,
    EPO_REVISION,
    ROOT,
    TOLERANCES,
    command,
    epsilon_arg,
    execute,
    finite_number,
    output_lock,
    path_arg,
    prepare_scene,
    read_json,
    verify_checkpoint,
)

SCENES = DATASETS["eth3d"][3]
F1_THRESHOLDS = DATASETS["eth3d"][2]
COLUMNS = ("Pose AUC@5°", "F1 at 2 cm (%)", "F1 at 5 cm (%)",
           "F1 at 10 cm (%)", "F1 at 20 cm (%)", "Time (s)")
REPETITIONS = (1, 2, 3)
MAX_ADAM_PAIRS = 1024
EVAL_SETTINGS = {
    "alignment": "least-squares", "confidence_threshold": CONFIDENCE["eth3d"],
    "point_stride": 4, "max_depth": math.inf, "tolerances_m": list(TOLERANCES["eth3d"]),
}


@dataclass(frozen=True)
class Variant:
    label: str
    paper: tuple[float, ...]
    optimizer: str = "auto"
    rank: int = 256
    variance: float = 0.95
    clamp_end: float = 1.5
    huber: float = 0.75
    joint_start: bool = False

    @property
    def max_iterations(self):
        return 50 if self.optimizer == "lm" else 2000

    @property
    def early_stop(self):
        return "none" if self.optimizer == "lm" else "pose"

    @property
    def depth_start(self):
        return 0.0 if self.joint_start else 0.5


# The keys and groups match the original output tree. Rows are in paper order.
VARIANTS = {
    "full": Variant("DeCo", (79.3, 26.1, 58.8, 76.4, 86.4, 2.5)),
    "adam": Variant("Adam", (76.2, 23.0, 54.0, 73.3, 84.3, 1.9), optimizer="adam"),
    "lm": Variant("LM", (79.3, 26.1, 58.9, 76.5, 86.5, 3.4), optimizer="lm"),
    "r0": Variant("Fixed rank 0", (76.6, 24.9, 57.4, 75.3, 85.4, 2.1), rank=0, variance=1.0),
    "r1": Variant("Fixed rank 1", (77.5, 24.9, 57.4, 75.1, 85.3, 2.3), rank=1, variance=1.0),
    "r16": Variant("Fixed rank 16", (80.2, 26.1, 59.1, 77.1, 86.7, 2.3), rank=16, variance=1.0),
    "r32": Variant("Fixed rank 32", (81.2, 25.7, 59.4, 78.2, 87.2, 2.5), rank=32, variance=1.0),
    "r256": Variant("Fixed rank 256", (83.5, 23.6, 57.4, 76.9, 87.1, 7.0), variance=1.0),
    "rho0.80": Variant("Adaptive (rho = 0.80)", (77.9, 25.5, 58.4, 76.1, 85.7, 2.2), variance=0.80),
    "rho0.99": Variant("Adaptive (rho = 0.99)", (81.0, 26.7, 59.7, 78.0, 87.2, 3.1), variance=0.99),
    "epo-objective": Variant("Clamp 6 px, Huber 1 px", (77.2, 22.8, 54.7, 73.8, 85.1, 2.5),
                             clamp_end=6.0, huber=1.0),
    "joint-start": Variant("Depths free at start", (79.7, 25.2, 58.4, 77.5, 87.3, 2.4), joint_start=True),
}
# Interleave variants within each group as in the original job. The archive's
# rank-8 and residual-term experiments are outside the published Table 5.
GROUPS = {
    "core": ("full", "adam", "lm", "epo-objective", "joint-start", "rho0.80"),
    "rank": ("r0", "r1", "r16", "r32", "rho0.99"),
    "allrank": ("r256",),
}


def revision(path, ref="HEAD"):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", ref], text=True).strip()


def require_checkout(path, expected, entrypoint):
    if not (path / entrypoint).is_file() or revision(path) != expected:
        raise ValueError(f"{path}: expected revision {expected}; initialize the pinned submodule")
    result = subprocess.run(
        ["git", "-C", str(path), "diff", "--quiet", "--ignore-submodules=all", "HEAD", "--"],
        check=False,
    )
    if result.returncode:
        raise ValueError(f"{path}: tracked source differs from {expected}")


def record_inputs(args):
    manifest = args.output_root / "table5-inputs.json"
    stat = args.checkpoint.stat()
    settings = {
        "eth3d_root": str(args.eth3d_root), "eth3d_evaluator": str(args.eth3d_evaluator),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_stat": [stat.st_size, stat.st_mtime_ns],
        "deco_revision": revision(ROOT), "epo_revision": EPO_REVISION,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with output_lock(args.output_root / ".table5-locks/inputs.lock"):
        if manifest.is_file():
            if read_json(manifest) != settings:
                raise ValueError(f"Inputs changed for {manifest}; choose a fresh --output-root")
            return
        verify_checkpoint(args.checkpoint)
        pending = manifest.with_suffix(".tmp")
        pending.write_text(json.dumps(settings, indent=2) + "\n")
        pending.replace(manifest)


def arm_command(variant, images, base, output):
    lm_options = ()
    if variant.optimizer != "adam":
        lm_options = ("--lm-clamp-iterations", 25, "--lm-depth-start", variant.depth_start,
                      "--lm-edge-samples", 0, "--lm-pairs-per-image", 0)
    if variant.optimizer == "auto":
        lm_options += ("--lm-iterations", 50)
    joint_options = ("--joint-from-start",) if variant.joint_start else ()
    return command(
        "third_party/epo/demo_epo.py", "--images_path", images, "--model_output", base,
        "--model", "vggt", "--output_path", output, "--camera_model", "SIMPLE_PINHOLE",
        "--single-camera-per-folder", "--save-dense-depth", "--depth-parameterization", "vggt-features",
        "--residual-type", "dtf", "--depth-residual-threshold", 0.1,
        "--optimizer", variant.optimizer, "--max_iterations", variant.max_iterations,
        "--early_stop", variant.early_stop, "--depth-feature-rank", variant.rank,
        "--depth-feature-variance-fraction", variant.variance, "--clamp-start", 10,
        "--clamp-end", variant.clamp_end, "--huber-delta", variant.huber, *lm_options, *joint_options,
    )


def timing(arm, variant):
    path = arm / "sparse_vggt_epo/training_logs.json"
    log = read_json(path)
    expected = {
        "depth_parameterization": "vggt-features", "residual_type": "dtf",
        "depth_residual_threshold": 0.1, "single_camera_per_folder": True,
        "optimizer_requested": variant.optimizer, "steps_total": variant.max_iterations,
        "early_stop": variant.early_stop, "depth_feature_rank": variant.rank,
        "depth_feature_variance_fraction": variant.variance, "edge_clamp_start": 10.0,
        "edge_clamp_end": variant.clamp_end, "edge_huber_delta": variant.huber,
        "joint_from_start": variant.joint_start,
    }
    # Forced Adam does not consume any LM flags. The historical logs record
    # whatever defaults were present at the time for those unused settings.
    if variant.optimizer != "adam":
        expected.update(
            lm_depth_start=variant.depth_start, lm_clamp_iterations=25,
            lm_edge_samples=0, lm_pairs_per_image=0,
            lm_iterations=50 if variant.optimizer == "auto" else None,
        )
    try:
        problems = [f"{key}={log[key]!r} (expected {value!r})" for key, value in expected.items()
                    if log[key] != value]
        if problems:
            raise ValueError(", ".join(problems))
        backend = variant.optimizer
        if backend == "auto":
            backend = "lm" if log["len_viewgraph"] <= MAX_ADAM_PAIRS else "adam"
        if log["optimizer"] != backend:
            raise ValueError(f"expected optimizer {backend}, found {log['optimizer']}")
        elapsed = finite_number(log["timings"]["total_optimization"])
        if elapsed <= 0:
            raise ValueError("optimization time must be positive")
        return elapsed, backend
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def run_arm(key, images, base, repetition, args):
    variant = VARIANTS[key]
    output = repetition / key
    if args.dry_run:
        execute(arm_command(variant, images, base, output), args)
        return
    if output.exists():
        if not (output / ".table5-complete").is_file() or not (output / "dense_depths.pth").is_file():
            raise ValueError(f"Incomplete output at {output}; choose a fresh --output-root")
        timing(output, variant)
        print(f"Reusing {output}", flush=True)
        return

    repetition.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{key}-", dir=repetition) as directory:
        target = Path(directory) / key
        target.mkdir()
        log = repetition / f"{key}.log"
        execute(arm_command(variant, images, base, target), args, log=log)
        timing(target, variant)
        if not (target / "dense_depths.pth").is_file():
            raise ValueError(f"{key} did not export dense_depths.pth; see {log}")
        (target / ".table5-complete").touch()
        target.rename(output)


def score(scene, base, rep1, variants, args):
    execute(command(
        "scripts/evaluate_eth3d_multiview.py", "--scene", scene, "--dataset-root", args.eth3d_root,
        "--base", base, "--runs", rep1, "--output", rep1 / "eval_stride4",
        "--alignment", EVAL_SETTINGS["alignment"], "--confidence-threshold",
        EVAL_SETTINGS["confidence_threshold"], "--point-stride", EVAL_SETTINGS["point_stride"],
        "--tolerances", *EVAL_SETTINGS["tolerances_m"], "--arms", *variants,
    ), args, log=rep1 / "evaluation.log")


def run_group(group, scene, images, base, args):
    variants = GROUPS[group]
    directory = args.output_root / group / scene
    repetitions = (1,) if args.stage == "quality" else REPETITIONS
    for rep in repetitions:
        for key in variants:
            run_arm(key, images, base, directory / f"rep{rep}", args)
    if args.stage != "timing":
        score(scene, base, directory / "rep1", variants, args)


def run(args):
    environment = {
        "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))),
        "VGGT_OMEGA_RESOLUTION": "416",
        "ETH3D_EVALUATOR": str(args.eth3d_evaluator),
    }
    args.environment = {**os.environ, **environment}
    if args.dry_run:
        for key, value in environment.items():
            print(f"export {key}={shlex.quote(value)}")
    else:
        if not (args.eth3d_root / "eth3d_processed").is_dir():
            raise ValueError(f"Expected eth3d_processed/ under {args.eth3d_root}")
        if args.stage != "timing" and not (
            args.eth3d_evaluator.is_file() and os.access(args.eth3d_evaluator, os.X_OK)
        ):
            raise ValueError(f"Missing executable ETH3D evaluator: {args.eth3d_evaluator}")
        require_checkout(EPO, EPO_REVISION, "demo_epo.py")
        require_checkout(EPO / "third_party/vggt-omega",
                         revision(EPO, "HEAD:third_party/vggt-omega"), "vggt_omega/__init__.py")
        record_inputs(args)

    groups = (args.group,) if args.group else GROUPS
    for scene in (args.scene,) if args.scene else SCENES:
        locks = args.output_root / ".table5-locks" / scene
        if args.dry_run:
            images, base, _ = prepare_scene("eth3d", scene, args.eth3d_root, args.output_root, args)
        else:
            with output_lock(locks / "base.lock"):
                images, base, _ = prepare_scene("eth3d", scene, args.eth3d_root, args.output_root, args)
                if not (base / "features.pth").is_file():
                    raise ValueError(f"Missing VGGT-Omega features in {base}")
        for group in groups:
            if args.dry_run:
                run_group(group, scene, images, base, args)
            else:
                with output_lock(locks / f"{group}.lock", wait=False):
                    run_group(group, scene, images, base, args)
    return 0


def read_quality(path, scene, keys):
    report = read_json(path)
    try:
        if report["scene"] != scene:
            raise ValueError(f"expected scene {scene}, found {report['scene']}")
        for key, expected in EVAL_SETTINGS.items():
            if report["settings"][key] != expected:
                raise ValueError(f"expected evaluator {key}={expected!r}, found {report['settings'][key]!r}")
        rows = {}
        for key in keys:
            arm = report["arms"][key]
            scan = arm["scan"]
            thresholds = [round(value, 4) for value in scan["tolerances_m"]]
            rows[key] = (
                finite_number(arm["auc_pct"]["auc5"]),
                *(100 * finite_number(scan["f1_score"][thresholds.index(value)]) for value in F1_THRESHOLDS),
            )
        return rows
    except (KeyError, ValueError, TypeError, IndexError) as error:
        raise ValueError(f"{path}: {error}") from error


def summarize(args):
    scene_values = {key: {} for key in VARIANTS}
    for group, keys in GROUPS.items():
        for scene in SCENES:
            directory = args.results_root / group / scene
            quality = read_quality(directory / "rep1/eval_stride4/metrics.json", scene, keys)
            for key in keys:
                measurements = [timing(directory / f"rep{rep}" / key, VARIANTS[key]) for rep in REPETITIONS]
                elapsed, backends = zip(*measurements)
                if len(set(backends)) != 1:
                    raise ValueError(f"{scene}/{key}: optimizer selection changed between repetitions")
                scene_values[key][scene] = {
                    "quality": quality[key], "seconds_by_repetition": elapsed, "optimizer": backends[0],
                }

    print("| Variant | " + " | ".join(COLUMNS) + " |")
    print("| --- |" + " ---: |" * len(COLUMNS))
    rows = {}
    matched = 0
    for key, variant in VARIANTS.items():
        details = scene_values[key]
        quality_means = tuple(map(mean, zip(*(entry["quality"] for entry in details.values()))))
        seconds = mean(median(entry["seconds_by_repetition"]) for entry in details.values())
        observed = (*quality_means, seconds)
        delta = [actual - paper for actual, paper in zip(observed, variant.paper, strict=True)]
        tolerances = (args.epsilon,) * len(quality_means) + (args.time_epsilon,)
        within = [abs(diff) <= tolerance + 1e-12 for diff, tolerance in zip(delta, tolerances, strict=True)]
        rows[key] = {
            "label": variant.label, "observed": observed, "paper": variant.paper,
            "delta": delta, "within_tolerance": within, "by_scene": details,
        }
        matched += sum(within)
        print(f"| {variant.label} | " + " | ".join(f"{value:.1f}" for value in observed) + " |")

    total = len(rows) * len(COLUMNS)
    adam_scenes = [name for name, entry in scene_values["full"].items() if entry["optimizer"] == "adam"]
    print(f"\nDeCo selected Adam for {', '.join(adam_scenes) or 'no scenes'} and LM for the remaining scenes.")
    print(f"{matched}/{total} cells within ±{args.epsilon:g} percentage points and ±{args.time_epsilon:g} seconds.")
    if args.output:
        summary = {
            "scenes": SCENES, "columns": COLUMNS, "repetitions": REPETITIONS,
            "epsilon_pp": args.epsilon, "time_epsilon_s": args.time_epsilon,
            "matched": matched, "total": total, "rows": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return int(args.check and matched != total)


def list_scenes(_):
    print(*SCENES, sep="\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("scenes", help="List the 13 Table 5 scenes").set_defaults(handler=list_scenes)
    compute = commands.add_parser("run", help="Generate the base, optimize and score each configuration")
    compute.add_argument("--eth3d-root", type=path_arg, required=True, help="Root containing eth3d_processed/")
    compute.add_argument("--checkpoint", type=path_arg, required=True, help="VGGT-Omega 416 reproduction checkpoint")
    compute.add_argument("--eth3d-evaluator", type=path_arg, default=(
        ROOT / "tools/eth3d_multi_view_evaluation/build/ETH3DMultiViewEvaluation"
    ))
    compute.add_argument("--output-root", type=path_arg, default=path_arg("out/table5"))
    compute.add_argument("--scene", choices=SCENES, help="Run one scene (default: all 13)")
    compute.add_argument("--group", choices=GROUPS, help="Run one job group (default: all three)")
    compute.add_argument("--stage", choices=("both", "quality", "timing"), default="both")
    compute.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    compute.set_defaults(handler=run)
    report = commands.add_parser("summarize", help="Compare all completed scenes with the paper")
    report.add_argument("--results-root", type=path_arg, default=path_arg("out/table5"))
    report.add_argument("--epsilon", type=epsilon_arg, default=0.05, help="Quality tolerance in percentage points")
    report.add_argument("--time-epsilon", type=epsilon_arg, default=0.05, help="Timing tolerance in seconds")
    report.add_argument("--output", type=path_arg, help="Write full precision results and per-scene timings as JSON")
    report.add_argument("--check", action="store_true", help="Exit nonzero if any cell is outside tolerance")
    report.set_defaults(handler=summarize)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Table 5: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
