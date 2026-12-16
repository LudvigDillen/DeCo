#!/usr/bin/env python3
"""Run the DeCo Table 1 protocol and compare its results with the paper.

Run on a GPU in the EPO environment, using prepared ETH3D and ScanNet++ roots
and the 416 VGGT-Omega checkpoint. For AerialMegaDepth, supply the raw dataset
or the prepared subsets. See 'run --help' for input paths and scene selection.

The 'summarize' command uses only the Python standard library. It can check a
new run or the original output tree. Numbers come from per-scene metrics and
three timing repetitions. The published values are the comparison targets.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from statistics import mean, median

if __package__:
    from .run_deco import DECO_OPTIONS
else:
    from run_deco import DECO_OPTIONS

ROOT = Path(__file__).resolve().parents[1]
EPO = ROOT / "third_party/epo"
EPO_REVISION = "5b077ab1b22a34185c380397a482b9148cea5f18"
CHECKPOINT_SHA256 = "e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896"
AMD_MANIFEST = ROOT / "scripts/table1_amd_subsets.json"
DECO_ARM = "auto-features-v95-c1.5h0.75"

# Order matches Table 1. F1 thresholds are in metres.
DATASETS = {
    "eth3d": ("ETH3D", "eth3d_multiview", (0.02, 0.05, 0.10, 0.20), (
        "courtyard", "delivery_area", "electro", "facade", "kicker", "meadow",
        "office", "pipes", "playground", "relief", "relief_2", "terrace", "terrains",
    )),
    "scannetpp": ("ScanNet++", "scannetpp_multiview", (0.02, 0.05, 0.10, 0.20), (
        "09c1414f1b", "1ada7a0617", "21d970d8de", "286b55a2bf", "38d58a7a31",
        "3e8bba0176", "40aec5fffa", "578511c8a9", "5f99900f09", "7831862f02",
        "7bc286c1b6", "9071e139d9", "acd95847c5", "bcd2436daf", "bde1e479ad",
        "c4c04e6d6c", "c5439f4607", "cc5237fd77", "f3d64c30f8", "fb5a96b1a2",
    )),
    "amd": ("AerialMegaDepth", "aerialmegadepth_val", (0.5, 1.0, 2.0, 5.0), (
        "0015_n150_d0", "0015_n150_d1", "0015_n150_d2", "0015_n150_d3",
        "0022_n150_d0", "0022_n150_d1", "0022_n150_d2", "0022_n150_d3",
    )),
}
# (Table row, evaluator arm, reconstruction directory)
METHODS = (
    ("VGGT-Omega", "vggt-omega", None),
    ("VGGT-Omega + BA", "vggt-ba", "vggt-ba"),
    ("EPO", "affine-es-raw", "affine-es"),
    ("EPO + Any2Full", "affine-es-a2f", "affine-es-a2f"),
    ("DeCo", DECO_ARM, DECO_ARM),
)
# PDF Table 1. AUC and F1 are percentages. Time is in seconds.
REFERENCE = {
    "eth3d": (
        (66.3, 24.0, 53.4, 72.8, 84.6, None),
        (84.6, 23.5, 55.2, 75.7, 85.8, 90.8),
        (78.2, 21.4, 54.4, 74.9, 85.2, 1.9),
        (78.2, 19.3, 48.5, 68.6, 80.7, 6.6),
        (79.3, 26.1, 58.8, 76.4, 86.4, 2.5),
    ),
    "scannetpp": (
        (47.8, 48.8, 68.5, 77.0, 86.7, None),
        (67.2, 53.5, 83.5, 93.7, 97.9, 93.5),
        (87.6, 60.4, 89.6, 97.3, 99.4, 5.0),
        (87.6, 50.9, 78.2, 90.4, 96.3, 24.6),
        (87.6, 67.5, 90.2, 96.9, 99.2, 5.1),
    ),
    "amd": (
        (70.9, 23.9, 47.2, 71.8, 90.2, None),
        (77.8, 23.6, 42.0, 59.8, 79.0, 169.4),
        (86.5, 30.2, 52.5, 72.3, 89.3, 5.9),
        (86.5, 33.5, 55.4, 74.2, 89.2, 30.3),
        (87.8, 38.6, 62.1, 79.6, 91.6, 5.0),
    ),
}
TOLERANCES = {
    "eth3d": (0.01, 0.02, 0.05, 0.10, 0.20, 0.50),
    "scannetpp": (0.01, 0.02, 0.05, 0.10, 0.20, 0.50),
    "amd": (0.5, 1.0, 2.0, 5.0, 10.0, 20.0),
}
CONFIDENCE = {"eth3d": 2.5, "scannetpp": 0.0, "amd": 0.0}
REQUIRED_OUTPUTS = {
    "vggt-ba": "sparse_vggt_ba/images.txt",
    "affine-es": "dense_depths.pth",
    "affine-es-a2f": "dense_vggt_epo/depths.pth",
    DECO_ARM: "dense_depths.pth",
}


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Expected a finite value, got {value!r}")
    return number


def metrics(directory, dataset, scene, tolerances):
    path = directory / "runs" / scene / "eval_stride4/metrics.json"
    document = read_json(path)
    try:
        if document["scene"] != scene:
            raise ValueError(f"expected scene {scene}, found {document['scene']}")
        settings = document["settings"]
        expected = {"point_stride": 4, "confidence_threshold": CONFIDENCE[dataset]}
        if dataset == "eth3d":
            expected.update(alignment="least-squares", max_depth=math.inf)
        elif dataset == "amd":
            if settings.get("ground_truth") not in ("aerialmegadepth_depth", "hypersim_depth"):
                raise ValueError(f"expected AerialMegaDepth ground truth, found {settings.get('ground_truth')!r}")
        else:
            expected["ground_truth"] = "rendered_depth"
        for key, value in expected.items():
            if settings.get(key) != value:
                raise ValueError(f"expected {key}={value!r}, found {settings.get(key)!r}")
        if dataset == "amd" and document["image_count"] != 150:
            raise ValueError(f"expected 150 images, found {document['image_count']}")
        rows = {}
        for label, arm, _ in METHODS:
            result = document["arms"][arm]
            scan = result["scan"]
            indices = [round(t, 4) for t in scan["tolerances_m"]]
            rows[label] = (
                finite_number(result["auc_pct"]["auc5"]),
                *(100 * finite_number(scan["f1_score"][indices.index(t)]) for t in tolerances),
            )
        return rows
    except (KeyError, ValueError, TypeError, IndexError) as error:
        raise ValueError(f"{path}: {error}") from error


def seconds(arm_path, arm):
    """Read the same timed stages as the paper."""
    try:
        if arm == "vggt-ba":
            path = arm_path / "sparse_vggt_ba/timings.txt"
            values = dict(line.split(": ", 1) for line in path.read_text().splitlines() if line)
            return sum(finite_number(values[key].removesuffix(" s"))
                       for key in ("track_establishment", "bundle_adjustment"))
        path = arm_path / "sparse_vggt_epo/training_logs.json"
        log = read_json(path)
        if arm == DECO_ARM:
            for key, target in (("edge_clamp_start", 10.0), ("edge_clamp_end", 1.5),
                                ("edge_huber_delta", 0.75)):
                if log.get(key) != target:
                    raise ValueError(f"DeCo timing requires {key}={target}")
        elapsed = finite_number(log["timings"]["total_optimization"])
        if arm == "affine-es-a2f":
            path = arm_path / "dense_vggt_epo/timings.txt"
            values = dict(line.split(": ", 1) for line in path.read_text().splitlines() if line)
            elapsed += finite_number(values["any2full_forward"].removesuffix(" s"))
        return elapsed
    except (OSError, KeyError, ValueError, TypeError) as error:
        raise ValueError(f"{arm_path}: {error}") from error


def scene_time(timing_root, dataset, scene, arm):
    repetitions = []
    for rep in range(1, 4):
        parent = timing_root / dataset / scene / f"rep{rep}"
        path = parent / arm
        if arm == DECO_ARM and not path.exists():
            # The original timing archive used this name with the same tuned settings.
            path = parent / "auto-features-v95"
        repetitions.append(seconds(path, arm))
    return median(repetitions)


def summarize(args):
    timing_root = args.timings_root or args.results_root / "timing_40gb"
    output = {"epsilon_pp": args.epsilon, "time_epsilon_s": args.time_epsilon, "datasets": {}}
    failures = []
    count = 0
    for dataset, (title, folder, tolerances, scenes) in DATASETS.items():
        by_scene = [metrics(args.results_root / folder, dataset, scene, tolerances)
                    for scene in scenes]
        columns = ["AUC@5", *(f"F1@{t:g} m" for t in tolerances), "Time (s)"]
        rows = {}
        for (label, _, arm), reference in zip(METHODS, REFERENCE[dataset]):
            performance = [mean(values) for values in zip(*(row[label] for row in by_scene))]
            elapsed = None if arm is None else mean(
                scene_time(timing_root, dataset, scene, arm) for scene in scenes
            )
            observed = [*performance, elapsed]
            for index, (actual, target) in enumerate(zip(observed, reference)):
                if target is None:
                    continue
                count += 1
                epsilon = args.time_epsilon if index == 5 else args.epsilon
                if abs(actual - target) > epsilon + 1e-12:
                    failures.append(f"{title} / {label} / {columns[index]}: "
                                    f"{actual:.4f} vs {target:.1f} (epsilon {epsilon:g})")
            differences = [actual - target if target is not None else None
                           for actual, target in zip(observed, reference)]
            rows[label] = {"observed": observed, "paper": reference, "delta": differences}
        output["datasets"][dataset] = {"scenes": scenes, "columns": columns, "rows": rows}

    for dataset, result in output["datasets"].items():
        print(f"\n{DATASETS[dataset][0]} ({len(result['scenes'])} scenes or image sets)")
        print("| " + " | ".join(["Method", *result["columns"]]) + " |")
        print("|" + "|".join(["---"] * 7) + "|")
        for label, row in result["rows"].items():
            print("| " + " | ".join([label, *(
                f"{value:.1f}" if value is not None else "—" for value in row["observed"]
            )]) + " |")
    output["cells_checked"] = count
    output["failures"] = failures
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for failure in failures:
        print(f"Outside tolerance: {failure}", file=sys.stderr)
    print(f"\n{count - len(failures)}/{count} numeric cells within tolerance.")
    return int(bool(failures))


def command(script, *arguments):
    return [sys.executable, str(ROOT / script), *map(str, arguments)]


def execute(argv, args, log=None):
    line = shlex.join(argv)
    print(line, flush=True)
    if args.dry_run:
        return
    if log is None:
        subprocess.run(argv, cwd=ROOT, env=args.environment, check=True)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        handle.write(line + "\n")
        handle.flush()
        result = subprocess.run(argv, cwd=ROOT, env=args.environment,
                                stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f"Command failed with status {result.returncode}. See {log}")


def prepare_scene(dataset, scene, data_root, output, args):
    folder = output / DATASETS[dataset][1]
    if dataset == "eth3d":
        base_root = folder / "base"
        execute(command("scripts/run_all_eth3d_base_models.py", "--model", "vggt_omega",
                        "--model-path", args.checkpoint, "--dataset-root", data_root,
                        "--output-root", base_root, "--status-file",
                        base_root / scene / "status.tsv", scene), args)
        return (data_root / "eth3d_processed" / scene / "undistorted_images",
                base_root / scene / "sparse_vggt_omega", None)
    prepared = folder / "prepared" / scene
    script = ("scripts/prepare_epo_aerialmegadepth.py" if dataset == "amd"
              else "scripts/prepare_epo_scannetpp.py")
    execute(command(script, "--scene", scene, "--dataset-root", data_root,
                    "--output-dir", prepared, "--max-images", 150), args)
    return prepared / "input_images", prepared / "raw/sparse_vggt", prepared / "gt_sparse"


def arm_command(arm, dataset, images, base, output):
    if arm == "vggt-ba":
        points, frames = (4096, 30) if dataset == "eth3d" else (2048, 10)
        camera = ("--no-shared-camera", "--camera-type", "SIMPLE_PINHOLE",
                  "--no-refine-principal-point") if dataset == "amd" else ()
        return command("scripts/run_epo_eth3d_ba.py", "--initial-model", base, "--images", images,
                       "--output", output / "sparse_vggt_ba", "--max-query-pts", points,
                       "--query-frame-num", frames, *camera)
    camera = ("--no-single-camera-per-folder",) if dataset == "amd" else ()
    if arm == DECO_ARM:
        options = DECO_OPTIONS
    else:
        export = "--densify" if arm == "affine-es-a2f" else "--save-dense-depth"
        options = ("--depth-parameterization", "affine", "--clamp-start", 10,
                   "--clamp-end", 6, "--huber-delta", 1, export)
    return command("third_party/epo/demo_epo.py", "--images_path", images,
                   "--model_output", base, "--model", "vggt", "--output_path", output,
                   "--residual-type", "dtf", "--depth-residual-threshold", 0.1,
                   "--max_iterations", 2000, "--early_stop", "pose",
                   "--camera_model", "SIMPLE_PINHOLE", *camera, *options)


def run_arm(arm, dataset, images, base, parent, args):
    output = parent / arm
    if args.dry_run:
        execute(arm_command(arm, dataset, images, base, output), args)
        return
    required = REQUIRED_OUTPUTS[arm]
    if (output / ".table1-complete").is_file() and (output / required).is_file():
        seconds(output, arm)
        print(f"Reusing {output}", flush=True)
        return
    if output.exists():
        raise ValueError(f"Existing output is incomplete: {output}; use a fresh output root")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{arm}-", dir=parent) as directory:
        target = Path(directory) / arm
        target.mkdir()
        execute(arm_command(arm, dataset, images, base, target), args,
                log=parent / f"{arm}.log")
        seconds(target, arm)
        if not (target / required).is_file():
            raise ValueError(f"{arm} completed without writing {required}. See {parent / (arm + '.log')}")
        (target / ".table1-complete").touch()
        target.rename(output)


def score(dataset, scene, data_root, base, truth, runs, args):
    if dataset == "eth3d":
        script, gt_options = "scripts/evaluate_eth3d_multiview.py", ("--alignment", "least-squares")
    else:
        script = "scripts/evaluate_multiview.py"
        gt_options = ("--dataset", "aerialmegadepth" if dataset == "amd" else "scannetpp",
                      "--gt-model", truth)
    execute(command(script, "--scene", scene, "--dataset-root", data_root,
                    "--base", base, "--runs", runs, "--output", runs / "eval_stride4",
                    "--point-stride", 4, "--confidence-threshold", CONFIDENCE[dataset],
                    *gt_options, "--tolerances", *TOLERANCES[dataset], "--arms",
                    *(arm for _, arm, _ in METHODS)), args)


def run_scene(dataset, scene, data_root, args):
    output = args.output_root
    images, base, truth = prepare_scene(dataset, scene, data_root, output, args)
    if args.stage in ("quality", "both"):
        path = output / DATASETS[dataset][1] / "runs" / scene
        for _, _, arm in METHODS[1:]:
            run_arm(arm, dataset, images, base, path, args)
        score(dataset, scene, data_root, base, truth, path, args)
    if args.stage in ("timing", "both"):
        for rep in range(1, 4):
            path = output / "timing_40gb" / dataset / scene / f"rep{rep}"
            for _, _, arm in METHODS[1:]:
                run_arm(arm, dataset, images, base, path, args)


def verify_checkpoint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(f"{path} does not match the Table 1 VGGT-Omega 416 checkpoint")


def run(args):
    if args.scene and not args.dataset:
        raise ValueError("--scene requires --dataset")
    datasets = [args.dataset] if args.dataset else list(DATASETS)
    if args.scene and args.scene not in DATASETS[args.dataset][3]:
        raise ValueError(f"{args.scene!r} is not a Table 1 scene for {args.dataset}")
    paths = {"eth3d": args.eth3d_root, "scannetpp": args.scannetpp_root, "amd": args.amd_subsets}
    if "amd" in datasets and args.amd_root:
        paths["amd"] = args.output_root / "aerialmegadepth_val/subsets"
    for dataset in datasets:
        path = paths[dataset]
        if path is None:
            required = "--amd-root or --amd-subsets" if dataset == "amd" else f"--{dataset}-root"
            raise ValueError(f"{dataset} requires {required}")
        if not args.dry_run and not (dataset == "amd" and args.amd_root) and not path.is_dir():
            raise ValueError(f"Missing dataset root: {path}")

    python_path = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    environment = {
        "PYTHONPATH": python_path,
        "EPO_BASE_MODEL": "vggt_omega",
        "EPO_BASE_MODEL_PATH": str(args.checkpoint),
        "EPO_CAMERA_MODEL": "SIMPLE_PINHOLE",
        "EPO_EARLY_STOP": "pose",
        "EPO_BA_QUERY_POINTS": "2048",
        "EPO_BA_QUERY_FRAMES": "10",
        "VGGT_OMEGA_RESOLUTION": "416",
    }
    if args.eth3d_evaluator:
        environment["ETH3D_EVALUATOR"] = str(args.eth3d_evaluator)
    args.environment = {**os.environ, **environment}
    if args.dry_run:
        for name, value in environment.items():
            print(f"export {name}={shlex.quote(value)}")
        run_selected(datasets, paths, args)
        return
    if not args.checkpoint.is_file():
        raise ValueError(f"Missing VGGT-Omega 416 checkpoint: {args.checkpoint}")
    if not (EPO / "demo_epo.py").is_file() or subprocess.check_output(
        ["git", "-C", str(EPO), "rev-parse", "HEAD"], text=True
    ).strip() != EPO_REVISION:
        raise ValueError(f"Expected EPO {EPO_REVISION}; initialize the main-branch submodule")
    if subprocess.run(["git", "-C", str(EPO), "diff", "--quiet", "HEAD"]).returncode:
        raise ValueError("The EPO checkout differs from its pinned source; use a clean checkout")
    record_inputs(paths, args)
    run_selected(datasets, paths, args)


@contextmanager
def output_lock(path, *, wait=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        flags = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:
            fcntl.flock(handle, flags)
        except BlockingIOError as error:
            raise ValueError(f"Another run already holds {path}") from error
        yield


def record_inputs(paths, args):
    manifest = args.output_root / "table1-inputs.json"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    inputs = {
        **paths, "checkpoint": args.checkpoint, "amd_root": args.amd_root,
        "eth3d_evaluator": args.eth3d_evaluator,
    }
    settings = {name: str(value) for name, value in inputs.items() if value is not None}
    settings.update(deco_revision=revision, epo_revision=EPO_REVISION,
                    checkpoint_sha256=CHECKPOINT_SHA256)
    with output_lock(args.output_root / ".table1-locks/inputs.lock"):
        previous = read_json(manifest) if manifest.is_file() else {}
        if any(previous[key] != value for key, value in settings.items() if key in previous):
            raise ValueError(f"Inputs changed for {manifest}; use a fresh output root")
        checkpoint_stat = args.checkpoint.stat()
        fingerprint = [checkpoint_stat.st_size, checkpoint_stat.st_mtime_ns]
        if (previous.get("checkpoint_sha256") != CHECKPOINT_SHA256
                or previous.get("checkpoint_stat") != fingerprint):
            verify_checkpoint(args.checkpoint)
        settings = {**previous, **settings, "checkpoint_stat": fingerprint}
        if settings != previous:
            pending = manifest.with_suffix(".tmp")
            pending.write_text(json.dumps(settings, indent=2) + "\n")
            pending.replace(manifest)


def prepare_amd_subsets(subsets, args):
    argv = command("scripts/setup_aerialmegadepth_subsets.py", "--dataset-root", args.amd_root,
                   "--output", subsets.parent, "--manifest", AMD_MANIFEST)
    if args.dry_run:
        execute(argv, args)
        return
    with output_lock(args.output_root / ".table1-locks/amd-preparation.lock"):
        expected = [subsets / scene / "images.json" for scene in DATASETS["amd"][3]]
        if not all(path.is_file() for path in expected):
            execute(argv, args)


def run_selected(datasets, paths, args):
    if "amd" in datasets:
        if args.amd_root:
            prepare_amd_subsets(paths["amd"], args)
        if not args.dry_run:
            for entry in read_json(AMD_MANIFEST):
                if args.scene and args.scene != entry["name"]:
                    continue
                image_list = paths["amd"] / entry["name"] / "images.json"
                if read_json(image_list) != entry["images"]:
                    raise ValueError(f"Image selection differs from the paper: {image_list}")
    for dataset in datasets:
        scenes = (args.scene,) if args.scene else DATASETS[dataset][3]
        for scene in scenes:
            if args.dry_run:
                run_scene(dataset, scene, paths[dataset], args)
                continue
            lock_path = args.output_root / ".table1-locks" / dataset / f"{scene}.lock"
            with output_lock(lock_path, wait=False):
                run_scene(dataset, scene, paths[dataset], args)


def list_scenes(task_id):
    scenes = [(dataset, scene) for dataset, entries in DATASETS.items() for scene in entries[3]]
    if task_id is not None:
        if not 0 <= task_id < len(scenes):
            raise ValueError(f"Task ID must be between 0 and {len(scenes) - 1}")
        print(*scenes[task_id], sep="\t")
        return
    for index, (dataset, scene) in enumerate(scenes):
        print(index, dataset, scene, sep="\t")


def path_arg(value):
    return Path(value).expanduser().resolve()


def epsilon_arg(value):
    try:
        number = finite_number(value)
        if number >= 0:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("epsilon must be finite and nonnegative")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    subcommands = parser.add_subparsers(dest="action", required=True)
    scenes = subcommands.add_parser("scenes", help="List the Table 1 Slurm task IDs")
    scenes.add_argument("--task-id", type=int, help="Print only the dataset and scene for this task")
    compute = subcommands.add_parser("run", help="Run quality evaluation and three timing repetitions")
    compute.add_argument("--output-root", type=path_arg, default=path_arg("out/table1"))
    compute.add_argument("--checkpoint", type=path_arg, required=True,
                         help="VGGT-Omega vggt_omega_1b_416_reproduce.pt")
    compute.add_argument("--eth3d-root", type=path_arg,
                         help="Prepared ETH3D root containing eth3d_processed/")
    compute.add_argument("--eth3d-evaluator", type=path_arg)
    compute.add_argument("--scannetpp-root", type=path_arg,
                         help="ScanNet++ test root containing the undistorted DSLR images and rendered depth")
    amd = compute.add_mutually_exclusive_group()
    amd.add_argument("--amd-root", type=path_arg, help="Raw AerialMegaDepth root with scenes 0015 and 0022")
    amd.add_argument("--amd-subsets", type=path_arg, help="Already prepared Table 1 subsets directory")
    compute.add_argument("--dataset", choices=DATASETS, help="Default: all three datasets")
    compute.add_argument("--scene", help="Run just this Table 1 scene or set within --dataset")
    compute.add_argument("--stage", choices=("both", "quality", "timing"), default="both")
    compute.add_argument("--dry-run", action="store_true", help="Print all commands without creating files")
    report = subcommands.add_parser("summarize", help="Build and check Table 1 from completed outputs")
    report.add_argument("--results-root", type=path_arg, default=path_arg("out/table1"))
    report.add_argument("--timings-root", type=path_arg, help="Default: <results-root>/timing_40gb")
    report.add_argument("--epsilon", type=epsilon_arg, default=0.05,
                        help="AUC and F1 tolerance in percentage points (default: 0.05)")
    report.add_argument("--time-epsilon", type=epsilon_arg, default=0.05,
                        help="Timing tolerance in seconds (default: 0.05)")
    report.add_argument("--output", type=path_arg, help="Write full-precision values and deviations as JSON")
    args = parser.parse_args()
    try:
        if args.action == "scenes":
            list_scenes(args.task_id)
            return 0
        if args.action == "run":
            run(args)
            return 0
        return summarize(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Table 1: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
