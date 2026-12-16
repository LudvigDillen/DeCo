#!/usr/bin/env python3
"""Run the four Table 3 configurations and summarize their paper metrics."""

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile

from reproduce_table1 import (
    AMD_MANIFEST,
    CHECKPOINT_SHA256,
    DATASETS as TABLE1_DATASETS,
    ROOT,
    epsilon_arg,
    output_lock,
    path_arg,
    read_json,
    verify_checkpoint,
)

BLAST3R = ROOT / "third_party/blast3r"
BLAST3R_REVISION = "af45022b99156dee6b2dd2980e6f78c5ee1275f0"
VGGT_OMEGA = ROOT / "third_party/epo/third_party/vggt-omega"
VGGT_OMEGA_REVISION = "48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6"
MATCHER_CHECKPOINT = ("naver/blast3r-matcher", "6fdb6db1db2cd874458dd009fb5f2be0505dbec5")
DEPTH_CHECKPOINT = ("naver/blast3r-depth", "a28c2f67d97f3175639765246b8df2651264be20")

# (Label, depth backend, number of depth basis coefficients)
ARMS = {
    "ba_alpha_beta": ("BLASt3R (0 coeffs.)", "blast3r", 0),
    "ba_full": ("BLASt3R (15 coeffs.)", "blast3r", 15),
    "vggt_alpha_beta": ("VGGT-Omega (0 coeffs.)", "vggt_omega", 0),
    "vggt_rank15": ("VGGT-Omega (15 coeffs.)", "vggt_omega", 15),
}

# (Table 1 scene-list key, warm-up source scene, paper table, F1 columns)
DATASETS = {
    "eth3d": ("eth3d", "pipes", 3, ("5 cm", "20 cm")),
    "scannetpp": ("scannetpp", "09c1414f1b", 3, ("5 cm", "20 cm")),
    "aerialmegadepth": ("amd", "0015_n150_d0", 7, ("0.5 m", "1 m", "2 m", "5 m")),
}

# Rows follow ARMS order. Pose at 1 degree and F1 are percentages. Time is in seconds.
REFERENCE = {
    "eth3d": (
        (84.2, 66.1, 89.8, 60.6),
        (83.9, 72.3, 92.0, 69.0),
        (84.2, 64.1, 88.8, 42.2),
        (84.3, 65.9, 89.1, 48.9),
    ),
    "scannetpp": (
        (91.6, 92.7, 99.3, 334.3),
        (91.0, 95.1, 99.5, 376.1),
        (91.6, 86.0, 98.8, 265.3),
        (91.6, 88.8, 99.0, 315.5),
    ),
    "aerialmegadepth": (
        (85.1, 24.6, 40.5, 56.7, 77.5, 319.6),
        (85.2, 31.4, 48.5, 64.2, 82.6, 323.8),
        (85.5, 22.9, 40.0, 58.3, 80.6, 228.6),
        (85.6, 25.9, 43.9, 62.1, 83.2, 242.5),
    ),
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def scenes(dataset):
    return TABLE1_DATASETS[DATASETS[dataset][0]][3]


def require_checkout(path, expected, script):
    if not (path / script).is_file():
        raise ValueError(f"{path} is missing {script}. Initialize the pinned submodule or pass its path.")
    revision = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != expected:
        raise ValueError(f"{path} is at {revision}, expected {expected}")
    if subprocess.run(["git", "-C", str(path), "diff", "--quiet", "HEAD", "--"]).returncode:
        raise ValueError(f"{path} has tracked changes. Use a clean checkout of {expected}.")


def load_evaluator(blast3r):
    spec = importlib.util.spec_from_file_location(
        "blast3r_table_summary", blast3r / "scripts/summarize_final_table.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def image_paths(directory):
    return sorted(
        path for path in directory.iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
    )


def run_inputs(args, use_vggt):
    dataset, scene = args.dataset, args.scene
    if scene not in scenes(dataset):
        raise ValueError(f"{scene!r} is outside the paper split for {dataset}")
    prepared = args.prepared_root / scene
    warmup_scene = DATASETS[dataset][1]
    warmup_source = args.prepared_root / warmup_scene
    for directory in {prepared, warmup_source}:
        if not (directory / "gt.pkl").is_file():
            raise ValueError(f"Missing prepared ground truth {directory / 'gt.pkl'}")

    images = image_paths(prepared)
    warmup = image_paths(warmup_source)[:12]
    if len(warmup) != 12:
        raise ValueError(f"Expected at least 12 warm-up frames in {warmup_source}")
    if not images or (dataset != "eth3d" and len(images) != 150):
        raise ValueError(f"Unexpected image count ({len(images)}) in {prepared}")

    if dataset == "eth3d":
        for option in ("eth3d_scans_dir", "eth3d_evaluator"):
            if getattr(args, option) is None:
                raise ValueError(f"ETH3D requires --{option.replace('_', '-')}")
        alignment = args.eth3d_scans_dir / scene / "dslr_scan_eval/scan_alignment.mlp"
        if not alignment.is_file():
            raise ValueError(f"Missing ETH3D scan alignment {alignment}")
        if not args.eth3d_evaluator.is_file() or not os.access(args.eth3d_evaluator, os.X_OK):
            raise ValueError(f"ETH3D evaluator is missing or not executable: {args.eth3d_evaluator}")
    if dataset == "scannetpp":
        if args.scannetpp_root is None:
            raise ValueError("ScanNet++ requires --scannetpp-root")
        if not (args.scannetpp_root / scene).is_dir():
            raise ValueError(f"Missing ScanNet++ ground truth directory {args.scannetpp_root / scene}")
    if dataset == "aerialmegadepth":
        if args.amd_subsets is None:
            raise ValueError("AerialMegaDepth requires --amd-subsets")
        manifest = {entry["name"]: entry["images"] for entry in read_json(AMD_MANIFEST)}
        for name in {scene, warmup_scene}:
            source = args.amd_subsets / name
            if read_json(source / "images.json") != manifest[name]:
                raise ValueError(f"Image selection differs from the paper: {source / 'images.json'}")
            if [path.name for path in image_paths(args.prepared_root / name)] != sorted(manifest[name]):
                raise ValueError(f"Prepared images differ from the paper: {args.prepared_root / name}")

    if use_vggt and (args.checkpoint is None or not args.checkpoint.is_file()):
        raise ValueError("VGGT-Omega requires --checkpoint pointing to vggt_omega_1b_416_reproduce.pt")

    return prepared, images, warmup


def model_path(model, dry_run):
    repo, revision = model
    if dry_run:
        return f"{repo}@{revision}"
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo, revision=revision)


def inference_command(args, arm, output, matcher, depth):
    _, backend, rank = ARMS[arm]
    options = [
        "--images", output / "_warmup", output / "_gt" / args.scene, "--output", output,
        "--ckpt_match", matcher, "--ckpt_depth", depth, "--size", 512, "--seed", 0,
        "--export_mode", "full", "--skip_failures", "--max_iters", 100, "--weight_z", "1e-4",
        "--optim_K", True, "--optim_P", True, "--optim_Z", True, "--n_zcfs", rank + 2,
    ]
    if args.dataset != "aerialmegadepth":
        options.append("--mono_cam")
    if backend == "vggt_omega":
        options.extend(["--depth_backend", backend])
        if rank:
            options.extend(["--vggt_feature_rank", rank, "--vggt_whitening", 1])
    return [sys.executable, args.blast3r_root / "scripts/run_offline.py", *options]


def evaluation_command(args, prepared, output):
    if args.dataset == "scannetpp":
        return [
            sys.executable, args.blast3r_root / "src/blast3r/eval/evaluate_scannetpp_multiview.py",
            "--scene", args.scene, "--dataset-root", args.scannetpp_root,
            "--prepared-scene", prepared, "--prediction", output / f"{args.scene}.pth",
            "--point-stride", 4, "--confidence-threshold", 0,
            "--tolerances", 0.01, 0.02, 0.05, 0.1, 0.2, 0.5,
        ]
    gt = ["--gt_dir", output / "_gt", "--preds_dir", output]
    if args.dataset == "eth3d":
        return [
            sys.executable, args.blast3r_root / "scripts/eval_offline.py", *gt,
            "--eval_pointcloud", "--eth3d_scans_dir", args.eth3d_scans_dir,
            "--eth3d_evaluator", args.eth3d_evaluator,
        ]
    return [
        sys.executable, args.blast3r_root / "scripts/eval_aerialmegadepth.py", *gt,
        "--subsets_dir", args.amd_subsets,
    ]


def chunk_metrics(evaluator, dataset, chunk):
    _, _, keys, csv = evaluator.DATASETS[dataset]
    reported = evaluator.scene_metrics(chunk, dataset, keys, csv)
    values = {}
    for scene, row in reported.items():
        # Table 3 shows only the final two F1 columns from the original evaluator.
        selected = row if dataset == "aerialmegadepth" else [row[0], *row[3:]]
        metrics = [float(value) for value in selected]
        if not all(math.isfinite(value) for value in metrics):
            raise ValueError(f"Nonfinite metrics for {scene} in {chunk}")
        values[scene] = metrics
    return values


def extract_timing(output, scene):
    import torch

    prediction = output / f"{scene}.pth"
    if not (output / "_warmup.pth").is_file():
        raise ValueError("Warm-up reconstruction failed")
    if not prediction.is_file():
        raise ValueError(f"Reconstruction produced no prediction for {scene}")
    timing = torch.load(prediction, map_location="cpu", weights_only=False)["timing"]
    timing = {
        key: float(entry["total_time"]) for key, entry in timing.items()
        if isinstance(entry, dict) and "total_time" in entry
    }
    if "total" not in timing or not math.isfinite(timing["total"]) or timing["total"] <= 0:
        raise ValueError(f"Missing or invalid timing for {scene}")
    (output / "timing.json").write_text(json.dumps({scene: timing}, indent=2) + "\n")
    (output / "_warmup.pth").unlink()


def execute(argv, args, env, log=None):
    command = [str(part) for part in argv]
    print(shlex.join(command), flush=True)
    if log is not None:
        with log.open("a") as stream:
            print(shlex.join(command), file=stream, flush=True)
            subprocess.run(
                command, cwd=args.blast3r_root, env=env, stdout=stream,
                stderr=subprocess.STDOUT, check=True,
            )


def run_arm(args, arm, prepared, images, warmup, matcher, depth, env, evaluator):
    parent = args.output_root / args.dataset / arm / "seed_0"
    output = parent / f"c{args.scene}"
    if args.dry_run:
        execute(inference_command(args, arm, output, matcher, depth), args, env)
        execute(evaluation_command(args, prepared, output), args, env)
        return

    uses_vggt = ARMS[arm][1] == "vggt_omega"
    dataset_options = ("eth3d_scans_dir", "eth3d_evaluator", "scannetpp_root", "amd_subsets")
    inputs = {
        "dataset": args.dataset, "scene": args.scene, "arm": arm, "seed": 0,
        "prepared_scene": str(prepared), "images": [path.name for path in images],
        "warmup_frames": [str(path) for path in warmup],
        "blast3r_revision": BLAST3R_REVISION, "matcher_checkpoint": list(MATCHER_CHECKPOINT),
        "depth_checkpoint": (
            [str(args.checkpoint), CHECKPOINT_SHA256] if uses_vggt else list(DEPTH_CHECKPOINT)
        ),
        **{option: str(getattr(args, option)) for option in dataset_options if getattr(args, option)},
    }
    if uses_vggt:
        inputs["vggt_omega_revision"] = VGGT_OMEGA_REVISION

    with output_lock(parent / f".{args.scene}.lock", wait=False):
        if output.exists():
            if ((output / "DONE").is_file() and read_json(output / "inputs.json") == inputs
                    and args.scene in chunk_metrics(evaluator, args.dataset, output)):
                print(f"Already complete: {output}", flush=True)
                return
            raise ValueError(f"Existing output has different or incomplete inputs: {output}")

        log = parent / f"{args.scene}.log"
        log.write_text("")
        try:
            with tempfile.TemporaryDirectory(prefix=f".{args.scene}-", dir=parent) as staging:
                work = Path(staging)
                (work / "_warmup").mkdir()
                for path in warmup:
                    (work / "_warmup" / path.name).symlink_to(path)
                (work / "_gt").mkdir()
                (work / "_gt" / args.scene).symlink_to(prepared, target_is_directory=True)
                execute(inference_command(args, arm, work, matcher, depth), args, env, log)
                extract_timing(work, args.scene)
                execute(evaluation_command(args, prepared, work), args, env, log)
                metrics = chunk_metrics(evaluator, args.dataset, work)
                if set(metrics) != {args.scene}:
                    raise ValueError(f"Missing or unexpected evaluation metrics for {args.scene}")
                (work / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
                (work / "DONE").touch()
                work.rename(output)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            raise ValueError(f"{arm} failed for {args.scene}. See {log}. {error}") from error
    print(f"Complete: {output}", flush=True)


def run(args):
    arms = [args.arm] if args.arm else list(ARMS)
    use_vggt = any(ARMS[arm][1] == "vggt_omega" for arm in arms)
    use_blast_depth = any(ARMS[arm][1] == "blast3r" for arm in arms)
    prepared, images, warmup = run_inputs(args, use_vggt)

    evaluator = None
    if not args.dry_run:
        require_checkout(args.blast3r_root, BLAST3R_REVISION, "scripts/run_offline.py")
        if use_vggt:
            require_checkout(args.vggt_omega_root, VGGT_OMEGA_REVISION, "vggt_omega/__init__.py")
            verify_checkpoint(args.checkpoint)
        evaluator = load_evaluator(args.blast3r_root)
    else:
        print("Warm-up:", shlex.join(str(path) for path in warmup), flush=True)

    matcher = model_path(MATCHER_CHECKPOINT, args.dry_run)
    blast_depth = model_path(DEPTH_CHECKPOINT, args.dry_run) if use_blast_depth else None
    env = os.environ.copy()
    # Match the archived job's module search path.
    env["PYTHONPATH"] = os.pathsep.join(map(str, (args.blast3r_root / "src", args.vggt_omega_root)))
    for arm in arms:
        depth = args.checkpoint if ARMS[arm][1] == "vggt_omega" else blast_depth
        run_arm(args, arm, prepared, images, warmup, matcher, depth, env, evaluator)


def collect_row(evaluator, root, dataset, arm):
    expected = scenes(dataset)
    result = {}
    for chunk in sorted((root / dataset / arm / "seed_0").glob("c*")):
        if not (chunk / "DONE").is_file():
            continue
        for scene, metrics in chunk_metrics(evaluator, dataset, chunk).items():
            if scene in result:
                raise ValueError(f"Duplicate result for {dataset}/{arm}/{scene}")
            result[scene] = metrics
    missing = set(expected) - result.keys()
    unexpected = result.keys() - set(expected)
    if missing or unexpected:
        raise ValueError(
            f"{dataset}/{arm} has missing scenes {sorted(missing)} "
            f"and unexpected scenes {sorted(unexpected)}"
        )
    return [statistics.fmean(values) for values in zip(*(result[scene] for scene in expected))]


def summarize(args):
    require_checkout(
        args.blast3r_root, BLAST3R_REVISION, "scripts/summarize_final_table.py"
    )
    evaluator = load_evaluator(args.blast3r_root)
    datasets = [args.dataset] if args.dataset else DATASETS
    report = {}
    outside = 0
    total = 0
    lines = []
    for dataset in datasets:
        scene_key, _, table, thresholds = DATASETS[dataset]
        name = TABLE1_DATASETS[scene_key][0]
        columns = ["Pose 1° (%)", *(f"F1 {threshold} (%)" for threshold in thresholds), "Time (s)"]
        rows = {}
        lines += [
            f"\n### Table {table} · {name} ({len(scenes(dataset))} scenes)",
            "| Depth and coefficients | " + " | ".join(columns) + " |",
            "| " + " | ".join(["---", *(["---:"] * len(columns))]) + " |",
        ]
        for arm, reference in zip(ARMS, REFERENCE[dataset], strict=True):
            measured = collect_row(evaluator, args.results_root, dataset, arm)
            delta = [actual - paper for actual, paper in zip(measured, reference, strict=True)]
            tolerances = [args.epsilon] * (len(columns) - 1) + [args.time_epsilon]
            within = [
                abs(diff) <= tolerance + 1e-12
                for diff, tolerance in zip(delta, tolerances, strict=True)
            ]
            outside += within.count(False)
            total += len(within)
            label = ARMS[arm][0]
            lines.append(f"| {label} | " + " | ".join(f"{value:.1f}" for value in measured) + " |")
            rows[arm] = {
                "label": label, "measured": measured, "reference": reference,
                "delta": delta, "within_epsilon": within,
            }
        report[dataset] = {"table": table, "columns": columns, "scenes": scenes(dataset), "rows": rows}

    print("\n".join(lines))
    print(
        f"\n{total - outside}/{total} cells within ±{args.epsilon:g} percentage points "
        f"and ±{args.time_epsilon:g} seconds of the paper."
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "epsilon_pp": args.epsilon, "time_epsilon_s": args.time_epsilon,
            "cells_within_epsilon": total - outside, "cells_total": total, "datasets": report,
        }, indent=2) + "\n")
    return int(args.check and outside > 0)


def list_scenes(args):
    for dataset in [args.dataset] if args.dataset else DATASETS:
        for scene in scenes(dataset):
            print(dataset, scene, sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    listing = subcommands.add_parser("scenes", help="List paper scenes for job submission")
    listing.add_argument("--dataset", choices=DATASETS)
    listing.set_defaults(action=list_scenes)

    compute = subcommands.add_parser("run", help="Reconstruct and evaluate one scene")
    compute.add_argument("--dataset", choices=DATASETS, required=True)
    compute.add_argument("--scene", required=True)
    compute.add_argument("--arm", choices=ARMS, help="Run one configuration (default: all four serially)")
    compute.add_argument("--prepared-root", type=path_arg, required=True)
    compute.add_argument("--output-root", type=path_arg, default=path_arg("out/table3"))
    compute.add_argument("--blast3r-root", type=path_arg, default=BLAST3R)
    compute.add_argument("--vggt-omega-root", type=path_arg, default=VGGT_OMEGA)
    compute.add_argument("--checkpoint", type=path_arg, help="VGGT-Omega 416 reproduction checkpoint")
    compute.add_argument("--eth3d-scans-dir", type=path_arg)
    compute.add_argument("--eth3d-evaluator", type=path_arg)
    compute.add_argument("--scannetpp-root", type=path_arg)
    compute.add_argument("--amd-subsets", type=path_arg)
    compute.add_argument("--dry-run", action="store_true", help="Print the commands without running them")
    compute.set_defaults(action=run)

    summary = subcommands.add_parser("summarize", help="Compare completed scenes with the paper")
    summary.add_argument("--dataset", choices=DATASETS)
    summary.add_argument("--results-root", type=path_arg, default=path_arg("out/table3"))
    summary.add_argument("--blast3r-root", type=path_arg, default=BLAST3R)
    summary.add_argument("--epsilon", type=epsilon_arg, default=0.05, help="Quality tolerance in pp")
    summary.add_argument("--time-epsilon", type=epsilon_arg, default=0.05, help="Time tolerance in seconds")
    summary.add_argument("--output", type=path_arg, help="Write detailed measurements and deltas as JSON")
    summary.add_argument("--check", action="store_true", help="Exit nonzero when any cell is outside tolerance")
    summary.set_defaults(action=summarize)

    args = parser.parse_args()
    try:
        return args.action(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
