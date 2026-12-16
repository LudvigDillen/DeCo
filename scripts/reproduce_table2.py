#!/usr/bin/env python3
"""Run and summarize DeCo Table 2: depth refinement in MP-SfM on ETH3D and SMERF.

All three rows run MP-SfM (third_party/mpsfm) with SuperPoint+LightGlue and
MoGe-2 depth and differ only in the depth refinement. Each row is run three
times; the copies ``<config>``, ``<config>-rep1`` and ``<config>-rep2`` are
identical and only give each repetition its own output directory.

    python scripts/reproduce_table2.py run --output-root out/table2
    python scripts/reproduce_table2.py summarize --results-root out/table2

``run`` works in two phases. Phase 1 runs the first repetition of every row,
one job per scene at a time, so feature, match and prior caches are written
by a single process (MP-SfM keeps one HDF5 file per scene). Phase 2 runs the
remaining repetitions in parallel from the filled caches. Finished test sets
are skipped, so an interrupted run can be restarted with the same command.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
MPSFM = REPO / "third_party" / "mpsfm"
TESTSETS = MPSFM / "local" / "testsets"

VARIANTS = {  # row -> MP-SfM config under configs/paper/
    "scale": "repr-sp-lg_moge2-noint",
    "dense": "repr-sp-lg_moge2",
    "deco": "repr-sp-lg_moge2-basis-ridge-freeoff",
}
ROW_NAMES = {"scale": "Scale", "dense": "Dense", "deco": "DeCo"}
REPS = ("", "-rep1", "-rep2")
GROUPS = (("eth3d", "leq30"), ("eth3d", "all"), ("smerf", "low"), ("smerf", "high"))
ALL_MODES = {"eth3d": ("minimal", "leq5", "leq10", "leq30", "all"),
             "smerf": ("minimal", "low", "medium", "high")}
THRESHOLDS = (1, 5, 20)
# Paper Table 2 (AUC@1, AUC@5) with AUC@20 from supplementary Table 8, in percent.
PAPER = {
    ("eth3d", "leq30"): {"scale": (53.2, 77.4, 85.2), "dense": (56.9, 79.5, 86.2), "deco": (59.9, 79.9, 86.1)},
    ("eth3d", "all"): {"scale": (70.6, 87.2, 91.8), "dense": (73.9, 88.3, 92.1), "deco": (74.5, 88.0, 91.6)},
    ("smerf", "low"): {"scale": (5.5, 25.1, 45.2), "dense": (5.6, 25.2, 43.3), "deco": (6.8, 26.4, 44.4)},
    ("smerf", "high"): {"scale": (33.6, 63.0, 77.8), "dense": (43.2, 68.1, 80.5), "deco": (53.5, 74.8, 82.4)},
}
CHECKED_THRESHOLDS = (1, 5)  # the columns shown in Table 2
_PRINT_LOCK = threading.Lock()  # job threads share stdout


def report(line):
    with _PRINT_LOCK:
        print(line, flush=True)


def testsets(dataset, mode, scenes=None, testset_id=None):
    """Return {scene: {testset id: image ids}} from MP-SfM's test-set lists."""
    out = {}
    for path in sorted((TESTSETS / dataset).glob(f"*/{mode}.yaml")):
        scene = path.parent.name
        if scenes and scene not in scenes:
            continue
        sets = yaml.safe_load(path.read_text()) or {}
        if testset_id is not None:
            sets = {testset_id: sets[testset_id]} if testset_id in sets else {}
        if sets:
            out[scene] = sets
    return out


def mpsfm_env(args):
    env = dict(os.environ)
    root = args.output_root.resolve()
    env["MPSFM_BENCHMARKS_DIR"] = str(root)
    env["MPSFM_WEIGHTS_DIR"] = str((args.weights_dir or root / "weights").resolve())
    for dataset in ALL_MODES:
        prefix = f"MPSFM_{dataset.upper()}"
        data = getattr(args, f"{dataset}_data") or env.get(f"{prefix}_DATA_DIR") or root / dataset / "data"
        env[f"{prefix}_DATA_DIR"] = str(Path(data).resolve())
        env[f"{prefix}_EXP_DIR"] = str(root / dataset / "experiments")
        env[f"{prefix}_CACHE_DIR"] = str(root / dataset / "cache_dir")
    env.setdefault("KMP_BLOCKTIME", "0")  # avoids OpenMP spin-waiting with parallel jobs
    env.setdefault("OMP_NUM_THREADS", "2")
    return env


def selected_testsets(args):
    groups = GROUPS if not args.mode else (
        (dataset, mode) for dataset, modes in ALL_MODES.items() for mode in dict.fromkeys(args.mode)
        if mode in modes
    )
    selected = {}
    for dataset, mode in groups:
        if args.dataset and dataset not in args.dataset:
            continue
        if not (TESTSETS / dataset).is_dir():
            raise ValueError(f"Missing test-set lists in {TESTSETS / dataset}. Initialize third_party/mpsfm.")
        sets = testsets(dataset, mode, args.scene, args.testset_id)
        if sets:
            selected[dataset, mode] = sets
        elif args.scene is None and args.testset_id is None:
            raise ValueError(f"Missing test-set lists for {dataset} {mode} in {TESTSETS / dataset}.")
    if not selected:
        raise ValueError("No test sets match the dataset, mode, scene and test set selection.")
    return selected


def require_prepared_data(dataset, data_dir):
    """Check all scene directories used by MP-SfM's auto-download check."""
    scenes = {path.name for path in (TESTSETS / dataset).iterdir()}
    if data_dir.is_dir():
        scenes.update(path.name for path in data_dir.iterdir() if path.is_dir())
    required_dirs = (data_dir / scene / part for scene in sorted(scenes) for part in ("images", "rec"))
    missing = [str(path) for path in required_dirs if not path.is_dir() or not any(path.iterdir())]
    if missing:
        msg = "\n  ".join(missing)
        raise ValueError(f"Incomplete prepared {dataset} dataset (missing or empty directories):\n  {msg}\n"
                         "Prepare the dataset separately as described in docs/reproduce-table2.md.")


def job_command(dataset, mode, scene, config, testset_id):
    cmd = [sys.executable, "scripts/benchmark.py", "-d", dataset, "-m", mode, "-s", scene, "-c", f"paper/{config}"]
    if testset_id is not None:
        cmd += ["--testset_id", str(testset_id)]
    return cmd


def result_file(results_root, dataset, mode, scene, testset_id, config):
    return (Path(results_root, dataset, "experiments", "reconstruction", mode, scene, str(testset_id), config,
                 "results", "full_results.yaml"))


def run_jobs(jobs, env, args, workers):
    """Run (name, command, expected results) jobs; each list in ``jobs`` runs serially, the lists in parallel.

    MP-SfM catches reconstruction errors and exits with status 0, so a job only
    counts as done when it has written the results of all its test sets.
    """
    log_dir = args.output_root / "logs"
    if not args.dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)

    def run_chain(chain):
        failed = []
        for name, cmd, expected in chain:
            if args.dry_run:
                report(" ".join(cmd))
                continue
            with open(log_dir / f"{name}.log", "a") as log:
                status = subprocess.run(cmd, cwd=MPSFM, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            missing = sum(not path.is_file() for path in expected)
            if status == 0 and missing:
                status = f"{missing}/{len(expected)} test sets without results"
            report(f"DONE {name}" if status == 0 else f"FAIL {name} ({status})")
            if status:
                failed.append(name)
        return failed

    if args.dry_run:
        workers = 1  # print the commands in order
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [name for failed in pool.map(run_chain, jobs) for name in failed]


def cmd_run(args):
    env = mpsfm_env(args)
    variants = dict.fromkeys(args.variant or VARIANTS)
    reps = REPS[: args.reps]
    selections = selected_testsets(args)
    if not args.dry_run:
        for dataset in dict.fromkeys(dataset for dataset, _ in selections):
            require_prepared_data(dataset, Path(env[f"MPSFM_{dataset.upper()}_DATA_DIR"]))
    phase1, phase2 = defaultdict(list), []
    for (dataset, mode), scenes in selections.items():
        for scene, sets in scenes.items():
            for variant in variants:
                for rep in reps:
                    config = VARIANTS[variant] + rep
                    name = f"{dataset}_{mode}_{scene}_{config}" + (
                        f"_{args.testset_id}" if args.testset_id is not None else "")
                    expected = [result_file(args.output_root, dataset, mode, scene, tid, config) for tid in sets]
                    job = (name, job_command(dataset, mode, scene, config, args.testset_id), expected)
                    if rep == reps[0]:
                        phase1[(dataset, scene)].append(job)  # one stream per scene fills the caches
                    else:
                        phase2.append([job])
    if args.dry_run:
        print(f"# MPSFM_BENCHMARKS_DIR={env['MPSFM_BENCHMARKS_DIR']} MPSFM_WEIGHTS_DIR={env['MPSFM_WEIGHTS_DIR']}"
              + "".join(f" {k}={env[k]}" for k in env if k.endswith("_DATA_DIR") and k.startswith("MPSFM_")))
    failed = run_jobs(list(phase1.values()), env, args, args.warmup_jobs)
    if failed:
        print(f"{len(failed)} warm-up jobs failed; later repetitions were skipped. "
              f"See {args.output_root / 'logs'}.", file=sys.stderr)
        return 1
    if phase2 and (failed := run_jobs(phase2, env, args, args.jobs)):
        print(f"{len(failed)} repeat jobs failed; see {args.output_root / 'logs'}.", file=sys.stderr)
        return 1
    return 0


def aggregate(results_root, dataset, mode, config, recdescs):
    """AUC (fractions at THRESHOLDS) of one run with MP-SfM's aggregator, or None if it is incomplete."""
    exp_dir = Path(results_root, dataset, "experiments")
    expected = sum(len(sets) for sets in recdescs.values())
    done = sum(result_file(results_root, dataset, mode, scene, tid, config).is_file()
               for scene, sets in recdescs.items() for tid in sets)
    if not expected or done < expected:
        return None, done, expected
    from mpsfm.eval.sfm.relative_pose import AggregateRelativePose
    from mpsfm.test.basetest import BaseTest

    aggregator = AggregateRelativePose({"thresholds": list(THRESHOLDS)})
    aggregator.setup(BaseTest.sfm_outputs_dir_template, exp_dir, "*", mode, config, recdescs=recdescs)
    done = len(aggregator.aggregated_evals)
    if done != expected:
        return None, done, expected
    aggregator.aggregate(recdescs)
    auc = [float(x) for x in aggregator.results["AUC-mmax"]]
    if len(auc) != len(THRESHOLDS) or not all(math.isfinite(x) for x in auc):
        return None, done, expected
    return auc, done, expected


def cmd_summarize(args):
    sys.path.insert(0, str(MPSFM))
    report = {"results_root": str(args.results_root), "cells": []}
    full_split = args.scene is None and args.testset_id is None
    selections = selected_testsets(args)
    if args.check:
        if not full_split or any(group not in PAPER for group in selections):
            raise ValueError("--check requires complete Table 2 splits. Select Table 2 groups without scene or test set filters.")
        if not math.isfinite(args.epsilon) or args.epsilon < 0:
            raise ValueError("--epsilon must be finite and nonnegative.")
    lines = []
    ok = True
    for (dataset, mode), recdescs in selections.items():
        for variant in dict.fromkeys(args.variant or VARIANTS):
            runs = []
            for root_name, root in (("rerun", args.results_root), ("reference", args.reference_root)):
                if root is None:
                    continue
                per_rep = []
                for rep in REPS:
                    auc, done, expected = aggregate(root, dataset, mode, VARIANTS[variant] + rep, recdescs)
                    per_rep.append({"rep": rep or "base", "done": done, "expected": expected,
                                    "auc": None if auc is None else [100 * x for x in auc]})
                complete = [r["auc"] for r in per_rep if r["auc"] is not None]
                # The paper averages the per-run AUCs after rounding each to one decimal.
                mean = [sum(v) / len(complete) for v in zip(*complete)] if complete else None
                mean_rounded = ([sum(round(x, 1) for x in v) / len(complete) for v in zip(*complete)]
                                if complete else None)
                runs.append((root_name, {"runs": per_rep, "n_complete": len(complete), "mean": mean,
                                         "mean_of_rounded_runs": mean_rounded}))
            cell = {"dataset": dataset, "mode": mode, "variant": variant, "config": VARIANTS[variant],
                    **dict(runs)}
            rerun = cell["rerun"]
            paper = PAPER.get((dataset, mode), {}).get(variant) if full_split else None
            if paper is not None:
                cell["paper"] = list(paper)
            base = cell.get("reference", {}).get("mean_of_rounded_runs") or paper
            if rerun["mean_of_rounded_runs"] is not None and base is not None:
                cell["delta"] = [a - b for a, b in zip(rerun["mean_of_rounded_runs"], base)]
            if args.check:
                cell_name = f"{dataset} {mode} {ROW_NAMES[variant]}"
                if rerun["n_complete"] != len(REPS):
                    print(f"{cell_name}: {rerun['n_complete']}/{len(REPS)} complete runs with finite AUCs.",
                          file=sys.stderr)
                    ok = False
                else:
                    for k, threshold in enumerate(THRESHOLDS):
                        if threshold not in CHECKED_THRESHOLDS:
                            continue
                        value = round(rerun["mean_of_rounded_runs"][k], 1)
                        if abs(value - paper[k]) > args.epsilon + 1e-9:
                            print(f"{cell_name} AUC@{threshold}°: {value:.1f} vs {paper[k]:.1f} in the paper "
                                  f"(tolerance {args.epsilon:g} pp).", file=sys.stderr)
                            ok = False
            report["cells"].append(cell)
            fmt = lambda v: "-" if v is None else "/".join(f"{x:5.2f}" for x in v)
            reps = " | ".join(fmt(r["auc"]) for r in rerun["runs"])
            lines.append(f"{dataset:5} {mode:6} {ROW_NAMES[variant]:5}  mean {fmt(rerun['mean_of_rounded_runs'])}"
                         f"  ref {fmt(base)}  delta {fmt(cell.get('delta'))}"
                         f"   runs ({rerun['n_complete']}/{len(REPS)}): {reps}")
    print(f"AUC@{'/'.join(map(str, THRESHOLDS))} in percent; mean of the per-run values rounded to 0.1 as in the paper")
    print("\n".join(lines))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(f"Wrote {args.output}")
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def selection(p):
        p.add_argument("--dataset", nargs="+", choices=("eth3d", "smerf"))
        p.add_argument("--mode", nargs="+", choices=tuple(dict.fromkeys(m for modes in ALL_MODES.values() for m in modes)),
                       help="Test-set groups; default: eth3d leq30/all, smerf low/high")
        p.add_argument("--variant", nargs="+", choices=tuple(VARIANTS))
        p.add_argument("--scene", nargs="+")
        p.add_argument("--testset-id", type=int)

    run = sub.add_parser("run", help="Run MP-SfM benchmarks")
    selection(run)
    run.add_argument("--output-root", type=Path, default=REPO / "out" / "table2",
                     help="Caches, results and logs (<root>/<dataset>/{cache_dir,experiments}, <root>/logs)")
    run.add_argument("--eth3d-data", type=Path, help="Prepared ETH3D data; default: <output-root>/eth3d/data")
    run.add_argument("--smerf-data", type=Path, help="Prepared SMERF data; default: <output-root>/smerf/data")
    run.add_argument("--weights-dir", type=Path, help="Metric3D-v2 and sky-segmentation weights; default <root>/weights")
    run.add_argument("--reps", type=int, default=3, choices=(1, 2, 3))
    run.add_argument("--warmup-jobs", type=int, default=1, help="Parallel scenes in phase 1 (GPU extraction)")
    run.add_argument("-j", "--jobs", type=int, default=8, help="Parallel jobs in phase 2")
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(func=cmd_run)

    summ = sub.add_parser("summarize", help="Aggregate results and compare with the paper")
    selection(summ)
    summ.add_argument("--results-root", type=Path, default=REPO / "out" / "table2")
    summ.add_argument("--reference-root", type=Path,
                      help="Compare against another results tree instead of the paper")
    summ.add_argument("--output", type=Path)
    summ.add_argument("--check", action="store_true", help="Require three complete runs per cell within tolerance of Table 2")
    summ.add_argument("--epsilon", type=float, default=0.05, help="Tolerance in percentage points for --check")
    summ.set_defaults(func=cmd_summarize)

    args = parser.parse_args()
    try:
        status = args.func(args)
    except ValueError as exc:
        parser.error(str(exc))
    sys.exit(status)


if __name__ == "__main__":
    main()
