#!/usr/bin/env python3
"""Reproduce the ETH3D sparse-depth fitting results in DeCo Table 4.

For each image and seed, use the same shuffled valid pixels for all methods.
Fit on the first 100 or 500 pixels and evaluate on the pixels after the first
500. For the all-pixels column, fit and evaluate on every valid pixel.

The reported affine baseline fits a scale and shift, and DeCo fits the scale
and 16 whitened depth-head feature directions. Both use a Huber loss on the
log-depth residuals. MoGe-2's correction acts before its recovered shift.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth_refinement.optimization.features import load_head_features, whiten_features  # noqa: E402
from depth_refinement.optimization.lm import feature_basis  # noqa: E402
from reproduce_table1 import CHECKPOINT_SHA256, DATASETS  # noqa: E402

_LOGGER = logging.getLogger(__name__)
_CACHE_ROOT = Path(__file__).resolve().parents[1] / "datasets" / "eth3d_depth_cache"
_MIN_DEPTH = 1e-3  # predictions are clamped to this before scoring
SCENES = DATASETS["eth3d"][3]
SAMPLES = (100, 500)
SEEDS = 5
RANK = 16
RIDGE = 10.0
LM_ITERATIONS = 20
EIGENVALUE_FLOOR = 1e-6
MIN_EVAL_PIXELS = 500


@dataclass(frozen=True)
class Model:
    label: str
    cache_name: str
    output_space: str = "log"
    resolution: int | None = None
    checkpoint_sha256: str | None = None


MODELS = {
    "vggt-omega-416": Model("VGGT-Omega (416)", "vggt-omega-1b-416", resolution=416,
                            checkpoint_sha256=CHECKPOINT_SHA256),
    "vggt-omega-512": Model("VGGT-Omega (512)", "vggt-omega-1b-512", resolution=512,
                            checkpoint_sha256="c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934"),
    "da3-mono": Model("DA3-Mono", "da3mono-large"),
    "unidepth-v2": Model("UniDepth v2", "unidepth-v2-vitl14"),
    "moge-2": Model("MoGe-2", "moge-2-vitl", output_space="log-before-shift"),
}


def huber_delta(d0, g):
    """Huber threshold 1.345 σ̂ for one fit, σ̂ = 1.4826 MAD of its log residuals after scale.

    The usual 95%-efficiency constant with a robust noise estimate from the K samples
    themselves, so it adapts to each model and image without tuning.
    """
    residual = g.log() - d0.log()
    mad = (residual - residual.median()).abs().median()
    return float((1.345 * 1.4826 * mad).clamp_min(1e-4))


def levenberg_marquardt(residuals, theta, ridge, iterations, delta=None):
    """Minimize Σ ρ(r_k(θ)) + ½ Σ ridge_k θ_k² with Nielsen's damping on diag(H).

    ρ is ½r² or, with ``delta``, Huber's loss, handled by reweighting each step with
    w = min(1, δ/|r|) (iteratively reweighted least squares inside LM).
    ``residuals(θ)`` returns ``(r [K], J [K, P])``, or None where θ is infeasible.
    """
    def cost_of(r, theta):
        if delta is None:
            data = 0.5 * (r @ r)
        else:
            a = r.abs()
            data = torch.where(a <= delta, 0.5 * r.square(), delta * (a - 0.5 * delta)).sum()
        return data + 0.5 * (ridge * theta.square()).sum()

    r, J = residuals(theta)
    cost = cost_of(r, theta)
    mu, nu = 1e-3, 2.0
    for _ in range(iterations):
        w = torch.ones_like(r) if delta is None else (delta / r.abs().clamp_min(1e-12)).clamp_max(1)
        g = J.T @ (w * r) + ridge * theta
        H = J.T @ (w[:, None] * J) + torch.diag(ridge)
        D = torch.diag(H.diagonal().clamp_min(1e-12))
        step = torch.linalg.solve(H + mu * D, -g)
        predicted = -(g @ step) - 0.5 * (step @ (H @ step))
        trial = residuals(theta + step)
        gain = -1.0
        if trial is not None and predicted > 0:
            new_cost = cost_of(trial[0], theta + step)
            gain = float((cost - new_cost) / predicted)
        if gain > 0:
            converged = cost - new_cost <= 1e-12 * cost
            theta, (r, J), cost = theta + step, trial, new_cost
            mu *= max(1 / 3, 1 - (2 * gain - 1) ** 3)
            nu = 2.0
            if converged:
                break
        else:
            mu *= nu
            nu *= 2
        if step.norm() <= 1e-12 * (theta.norm() + 1e-12):
            break
    return theta


def fit_affine(d0, g):
    """Least-squares ``a d0 + b`` to ``g`` in depth; returns ``[a, b]``."""
    A = torch.stack((d0, torch.ones_like(d0)), dim=1)  # [K, 2]
    return torch.linalg.lstsq(A, g[:, None]).solution[:, 0]


def fit_affine_log(d0, g, iterations, delta=None):
    """``a d0 + b`` minimizing squared (or Huber) log-depth error; starts at the median log ratio."""
    log_g = g.log()

    def residuals(theta):
        pred = theta[0] * d0 + theta[1]
        if not bool((pred > 0).all()):
            return None
        return pred.log() - log_g, torch.stack((d0 / pred, 1 / pred), dim=1)

    theta = torch.stack((torch.exp((log_g - d0.log()).median()), d0.new_zeros(())))
    return levenberg_marquardt(residuals, theta, d0.new_zeros(2), iterations, delta)


def ours_depth(phi, r, offset, theta):
    """``d = e^c (r e^{beta^T z} + t)``; ``phi`` is ``[P, K]`` with the ones row (c) last."""
    return theta[-1].exp() * (r * torch.exp(phi[:-1].T @ theta[:-1]) + offset)


def fit_ours(phi, r, offset, log_g, ridge, iterations, delta=None):
    """``theta = [beta; c]`` for ``d = e^c (r e^{beta^T z} + t)``, ``r = d0 - t``.

    With ``t = 0`` (output space ``log``) this is ``log d = log d0 + phi^T theta``,
    linear in theta. With MoGe's shift ``t``, the correction acts on its log z.
    """
    J_features = phi[:-1].T  # [K, P-1]
    weights = torch.full((phi.shape[0],), ridge, dtype=phi.dtype, device=phi.device)
    weights[-1] = 0  # no ridge on the log scale, as in the LM path of ours

    def residuals(theta):
        shaped = r * torch.exp(J_features @ theta[:-1])
        inner = shaped + offset
        if not bool((inner > 0).all()):
            return None
        jacobian = torch.cat(((shaped / inner)[:, None] * J_features, torch.ones_like(r)[:, None]), 1)
        return theta[-1] + inner.log() - log_g, jacobian

    return levenberg_marquardt(residuals, phi.new_zeros(phi.shape[0]), weights, iterations, delta)


def score(pred, g):
    pred = pred.clamp_min(_MIN_DEPTH)
    ratio = pred / g
    return {
        "absrel": float(((pred - g).abs() / g).mean()),
        "delta1": float((torch.maximum(ratio, 1 / ratio) < 1.25).double().mean()),
    }


def load_image(scene, stem, cache_dir, gt_dir, rank, eigenvalue_floor, output_space, device):
    """Valid-pixel d0, g, feature basis ``[r+1, V]`` (ones row last) and the offset t."""
    g = np.load(gt_dir / f"{stem}.npy")
    d0 = np.load(cache_dir / "depth_float" / f"{stem}.npy")
    mask = np.array(Image.open(cache_dir / "mask" / f"{stem}.png")) > 0
    if g.shape != d0.shape or mask.shape != d0.shape:
        raise ValueError(f"{scene}/{stem}: GT {g.shape}, depth {d0.shape}, mask {mask.shape}")
    offset = 0.0
    if output_space == "log-before-shift":
        offset = float(np.load(cache_dir / "offset" / f"{stem}.npy"))
    valid = np.isfinite(g) & (g > 0) & np.isfinite(d0) & (d0 > 0) & mask & (d0 - offset > 0)
    valid_t = torch.from_numpy(valid).to(device)

    features = load_head_features(cache_dir / "features" / f"{stem}.npy", device)
    whitened = whiten_features(features, rank, eigenvalue_floor)  # [r, h, w]
    basis = feature_basis(whitened[None], d0.shape)[0]  # [r+1, H, W]
    phi = basis[:, valid_t].double()  # [r+1, V]
    to_t = lambda a: torch.from_numpy(a[valid]).to(device=device, dtype=torch.float64)
    return to_t(d0), to_t(g), phi, offset


def run_image(scene, stem, d0, g, phi, offset):
    records = []
    log_g = g.log()
    r = d0 - offset  # > 0 at every valid pixel
    max_k = max(SAMPLES)
    if d0.numel() < max_k + MIN_EVAL_PIXELS:
        _LOGGER.warning("%s/%s: only %d valid pixels, skipped", scene, stem, d0.numel())
        return records

    def predictions(fit, method):
        if method == "affine":
            return lambda idx: fit[0] * d0[idx] + fit[1]
        if method == "affine-log":
            return lambda idx: fit[0] * d0[idx] + fit[1]
        return lambda idx: ours_depth(phi[:, idx], r[idx], offset, fit)

    def fit(method, idx):
        if method == "affine":
            return fit_affine(d0[idx], g[idx])
        # One Huber threshold per fit, from the K samples, shared by affine-log and ours.
        delta = huber_delta(d0[idx], g[idx])
        if method == "affine-log":
            return fit_affine_log(d0[idx], g[idx], LM_ITERATIONS, delta)
        return fit_ours(phi[:, idx], r[idx], offset, log_g[idx], RIDGE,
                        LM_ITERATIONS, delta)

    methods = ("affine", "affine-log", "ours")
    base = dict(scene=scene, image=stem, rank=phi.shape[0] - 1)
    every = torch.arange(d0.numel(), device=d0.device)
    for method in methods:  # ceilings: fit and score on every valid pixel
        theta = fit(method, every)
        records.append(dict(base, method=f"{method}-oracle", k="all", seed=-1,
                            eval_pixels=d0.numel(), **score(predictions(theta, method)(every), g)))

    for seed in range(SEEDS):
        generator = torch.Generator().manual_seed(zlib.crc32(f"{scene}/{stem}/{seed}".encode()))
        order = torch.randperm(d0.numel(), generator=generator).to(d0.device)
        held_out = order[max_k:]
        for k in SAMPLES:
            idx = order[:k]
            for method in methods:
                theta = fit(method, idx)
                records.append(dict(base, method=method, k=k, seed=seed,
                                    eval_pixels=held_out.numel(), **score(predictions(theta, method)(held_out), g[held_out])))
    return records


def summarize(records, samples):
    """Mean over images per seed, then mean ± std over seeds."""
    by_key = defaultdict(list)
    per_scene = defaultdict(list)
    for r in records:
        by_key[(r["method"], str(r["k"]), r["seed"])].append(r)
        per_scene[(r["method"], str(r["k"]), r["scene"])].append(r)

    ks = [str(k) for k in samples]
    methods = ("affine", "affine-log", "ours")
    lines = []
    images = len({(r["scene"], r["image"]) for r in records})
    scenes = sorted({r["scene"] for r in records})
    lines.append(f"{images} images, {len(scenes)} scenes; held-out pixels only (except oracle).")
    lines.append("Values: mean over images, then mean ± std over seeds.\n")
    for metric, label, scale in (("absrel", "AbsRel (%) ↓", 100), ("delta1", "δ<1.25 (%) ↑", 100)):
        lines.append(label)
        lines.append(f"{'method':<12}" + "".join(f"{'K=' + k:>14}" for k in ks) + f"{'oracle':>10}")
        for method in methods:
            cells = []
            for k in ks:
                seeds = sorted({s for (m, kk, s) in by_key if m == method and kk == k})
                means = [scale * np.mean([r[metric] for r in by_key[(method, k, s)]]) for s in seeds]
                cells.append(f"{np.mean(means):8.2f} ±{np.std(means):4.2f}" if means else f"{'-':>14}")
            oracle = by_key.get((f"{method}-oracle", "all", -1), [])
            oracle_cell = f"{scale * np.mean([r[metric] for r in oracle]):10.2f}" if oracle else f"{'-':>10}"
            lines.append(f"{method:<12}" + "".join(f"{c:>14}" for c in cells) + oracle_cell)
        lines.append("")

    lines.append("Per scene, AbsRel (%), mean over images and seeds")
    for k in ks + ["all"]:
        names = methods if k != "all" else tuple(f"{m}-oracle" for m in methods)
        lines.append(f"K={k}")
        lines.append(f"{'scene':<15}" + "".join(f"{m:>16}" for m in names))
        for scene in scenes:
            values = [per_scene.get((m, k, scene), []) for m in names]
            lines.append(f"{scene:<15}" + "".join(
                f"{100 * np.mean([r['absrel'] for r in v]):16.2f}" if v else f"{'-':>16}" for v in values))
        lines.append("")
    return "\n".join(lines)



def scene_inputs(cache_root, gt_root, scene, model_name):
    model = MODELS[model_name]
    cache = cache_root / scene / model.cache_name
    gt = gt_root / scene / "undistorted_depths"
    metadata = json.loads((cache / "meta.json").read_text())
    if model.resolution is not None:
        if metadata.get("image_resolution") != model.resolution:
            raise ValueError(f"{cache} does not record {model.resolution}-pixel inference")
        if metadata.get("checkpoint_sha256") != model.checkpoint_sha256:
            raise ValueError(f"{cache} does not record the expected checkpoint SHA-256")
        if not metadata.get("saved_features"):
            raise ValueError(f"{cache} has no saved depth head features")
    else:
        expected_focal = model_name in {"moge-2", "unidepth-v2"}
        if metadata.get("model") != model_name or metadata.get("focal_given_to_model") != expected_focal:
            raise ValueError(f"{cache} does not record the correct model and focal-length settings")
    stems = {p.stem for p in gt.glob("*.npy")}
    cached = {p.stem for p in (cache / "depth_float").glob("*.npy")}
    if not stems or cached != stems:
        raise ValueError(f"{scene}: expected {len(stems)} GT frames in {gt}, found {len(cached)} cached "
                         f"frames in {cache} ({len(stems - cached)} missing and {len(cached - stems)} extra)")
    if metadata.get("image_count") != len(stems):
        raise ValueError(f"{cache}: cache metadata does not cover all {len(stems)} frames")
    return cache, gt, sorted(stems)


def run(args):
    model = MODELS[args.model]
    if len(set(args.scenes)) != len(args.scenes):
        raise ValueError("--scenes must not contain duplicates")
    scenes = {scene: scene_inputs(args.cache_root, args.gt_root, scene, args.model)
              for scene in args.scenes}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = args.results_root / args.model
    output.mkdir(parents=True, exist_ok=True)
    records = []
    start = time.perf_counter()
    for scene, (cache, gt, stems) in scenes.items():
        scene_start = time.perf_counter()
        for stem in stems:
            inputs = load_image(scene, stem, cache, gt, RANK, EIGENVALUE_FLOOR, model.output_space, device)
            image_records = run_image(scene, stem, *inputs)
            if not image_records:
                raise ValueError(f"{scene}/{stem} does not have enough valid depth samples")
            records.extend(image_records)
        _LOGGER.info("%s: %d images in %.1f s", scene, len(stems), time.perf_counter() - scene_start)

    with (output / "records.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    summary = summarize(records, SAMPLES)
    (output / "summary.txt").write_text(summary + "\n")
    config = {
        "model": args.model,
        "cache_name": model.cache_name,
        "checkpoint_sha256": model.checkpoint_sha256,
        "image_resolution": model.resolution,
        "cache_root": str(args.cache_root.resolve()),
        "gt_root": str(args.gt_root.resolve()),
        "scenes": {scene: len(stems) for scene, (_, _, stems) in scenes.items()},
        "samples": SAMPLES,
        "seeds": list(range(SEEDS)),
        "rank": RANK,
        "ridge": RIDGE,
        "loss": "huber",
        "device": str(device),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(summary)
    _LOGGER.info("Done in %.1f s: %s", time.perf_counter() - start, output)


# The paper reports two-decimal AbsRel percentages for affine-log and DeCo.
PAPER = {
    "vggt-omega-512": ((1.66, 1.38), (1.64, 1.28), (1.64, 1.23)),
    "da3-mono": ((4.28, 4.03), (4.25, 3.48), (4.24, 3.35)),
    "unidepth-v2": ((3.02, 2.57), (3.00, 2.31), (2.99, 2.13)),
    "moge-2": ((2.84, 2.07), (2.81, 1.90), (2.81, 1.83)),
}
TABLE_METHODS = ("affine-log", "ours")
TABLE_COLUMNS = (*SAMPLES, "all")


def collect_results(root, model_name):
    result_dir = root / model_name
    config = json.loads((result_dir / "config.json").read_text())
    model = MODELS[model_name]
    metadata = {
        "model": model_name, "image_resolution": model.resolution,
        "checkpoint_sha256": model.checkpoint_sha256, "samples": list(SAMPLES),
        "seeds": list(range(SEEDS)), "rank": RANK, "ridge": RIDGE, "loss": "huber",
    }
    if any(config.get(name) != value for name, value in metadata.items()):
        raise ValueError(f"{result_dir}: result settings do not match Table 4")
    scene_counts = config["scenes"]
    if set(scene_counts) != set(SCENES) or sum(scene_counts.values()) != 454:
        raise ValueError(f"{result_dir}: expected all 454 images across the 13 ETH3D scenes")

    groups = {}
    for method in TABLE_METHODS:
        for column in TABLE_COLUMNS:
            for seed in [-1] if column == "all" else range(SEEDS):
                groups[method, column, seed] = {}
    all_pixel_counts = {}
    with (result_dir / "records.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            method = record["method"].removesuffix("-oracle")
            key = (method, record["k"], record["seed"])
            if key not in groups:
                continue
            frame = record["scene"], record["image"]
            value = record["absrel"]
            if frame in groups[key] or not math.isfinite(value) or value < 0:
                raise ValueError(f"{result_dir}: duplicate or invalid AbsRel for {frame} and {key}")
            groups[key][frame] = value
            if key == ("ours", "all", -1):
                all_pixel_counts[frame] = record["eval_pixels"]

    frame_counts = defaultdict(int)
    for scene, _ in all_pixel_counts:
        frame_counts[scene] += 1
    if dict(frame_counts) != scene_counts:
        raise ValueError(f"{result_dir}: result frame counts do not match the recorded scenes")
    if any(frames.keys() != all_pixel_counts.keys() for frames in groups.values()):
        raise ValueError(f"{result_dir}: results do not cover the same images in every cell")

    scores = []
    for column in TABLE_COLUMNS:
        seeds = [-1] if column == "all" else range(SEEDS)
        row = tuple(100 * fmean(fmean(groups[method, column, seed].values()) for seed in seeds)
                    for method in TABLE_METHODS)
        scores.append(row)
    return scores, all_pixel_counts


def print_table(args):
    chosen = [model for model in MODELS if args.include_512 or model != "vggt-omega-512"]
    frames = None
    measured, pixel_counts = {}, {}
    for model in chosen:
        measured[model], pixel_counts[model] = collect_results(args.results_root, model)
        if frames is None:
            frames = pixel_counts[model].keys()
        elif frames != pixel_counts[model].keys():
            raise ValueError(f"{model} covers different images from the other Table 4 models")

    print("| Model | 100 Affine | 100 DeCo | 500 Affine | 500 DeCo | All Affine | All DeCo |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for model, rows in measured.items():
        scores = " | ".join(f"{value:.2f}" for row in rows for value in row)
        print(f"| {MODELS[model].label} | {scores} |")

    report = {
        "metric": "AbsRel (%)",
        "columns": TABLE_COLUMNS,
        "methods": TABLE_METHODS,
        "scenes": len(SCENES),
        "images": len(frames),
        "measured": measured,
        "paper": PAPER,
    }
    if args.include_512:
        report["vggt_416_minus_512_pp"] = [
            [lo - hi for lo, hi in zip(lower, upper, strict=True)]
            for lower, upper in zip(measured["vggt-omega-416"], measured["vggt-omega-512"], strict=True)
        ]
        other = pixel_counts["vggt-omega-512"]
        report["vggt_images_with_different_valid_pixel_counts"] = sum(
            pixels != other[frame] for frame, pixels in pixel_counts["vggt-omega-416"].items()
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("run", help="Fit and evaluate one model")
    fit.add_argument("--model", default="vggt-omega-416", choices=MODELS)
    fit.add_argument("--gt-root", type=Path, required=True,
                     help="Root containing <scene>/undistorted_depths/<image>.npy")
    fit.add_argument("--cache-root", type=Path, default=_CACHE_ROOT)
    fit.add_argument("--results-root", type=Path, default=Path("out/table4"))
    fit.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    fit.set_defaults(action=run)
    listing = commands.add_parser("scenes", help="List the 13 ETH3D scenes")
    listing.set_defaults(action=lambda _: print(*SCENES, sep="\n"))
    table = commands.add_parser("summarize", help="Print Table 4 from completed fits")
    table.add_argument("--results-root", type=Path, default=Path("out/table4"))
    table.add_argument("--include-512", action="store_true", help="Include the original VGGT-Omega row")
    table.add_argument("--output", type=Path, help="Write full precision results and paper values as JSON")
    table.set_defaults(action=print_table)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        args.action(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
