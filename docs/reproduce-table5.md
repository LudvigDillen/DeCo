# Reproduce DeCo Table 5

Table 5 ablates DeCo in EPO on the 13 ETH3D scenes used in Table 1. It
compares optimizers, feature ranks, rank selection, edge thresholds, and
when the optimizer starts updating depth. Each row uses the same
416-pixel VGGT-Omega initialization for a given scene.

The reference fits DTF edge residuals, anneals the clamp from 10 to 1.5 px
and uses a Huber threshold of 0.75 px. It keeps enough feature directions
to explain 95% of the variance and starts by refining pose. The automatic
solver uses LM for at most 1,024 view-graph pairs and Adam otherwise. The
runner uses the original optimizer, rank, threshold and depth-schedule
settings for each published row.

## Setup

Use the [Table 1 environment and ETH3D inputs](reproduce-table1.md).
Initialize the pinned EPO and VGGT-Omega submodules, build the ETH3D
evaluator, and obtain `vggt_omega_1b_416_reproduce.pt`. The Table 5 runner
uses the same checkpoint checksum as Table 1. The input directory
contains `eth3d_processed/<scene>/` with `undistorted_images/`, `poses/`,
and `dslr_scan_eval/scan_alignment.mlp` and the referenced scans.

```bash
ETH3D_ROOT=/path/to/eth3d-eval
VGGT_OMEGA_CHECKPOINT=/path/to/vggt_omega_1b_416_reproduce.pt
ETH3D_EVALUATOR=/path/to/ETH3DMultiViewEvaluation

python scripts/reproduce_table5.py scenes
```

## Smoke test

Run this from the repository root in the EPO environment with a CUDA GPU.
It evaluates every published configuration on the ETH3D scene `courtyard`
once and writes their quality metrics under `out/table5-smoke/`.

```bash
python scripts/reproduce_table5.py run \
  --checkpoint "$VGGT_OMEGA_CHECKPOINT" --eth3d-root "$ETH3D_ROOT" \
  --eth3d-evaluator "$ETH3D_EVALUATOR" --scene courtyard \
  --stage quality --output-root out/table5-smoke
```

Add `--dry-run` to inspect the commands. Add `--group core` to try only the
reference, optimizer, edge objective, schedule, and 0.80 variance rows.

## Full run and comparison

Run the following command on an otherwise idle NVIDIA A100 40 GB to
compare against the paper's timings. The runner generates one base model
per scene. Within each job group it interleaves three repetitions of the
variants, running one at a time, and then scores repetition 1.

```bash
python scripts/reproduce_table5.py run \
  --checkpoint "$VGGT_OMEGA_CHECKPOINT" --eth3d-root "$ETH3D_ROOT" \
  --eth3d-evaluator "$ETH3D_EVALUATOR" --output-root out/table5

python scripts/reproduce_table5.py summarize \
  --results-root out/table5 --output out/table5/table5.json
```

For parallel runs, invoke `run --scene <scene>` on separate GPUs with the
same output root. You can also select `--group core`, `--group rank`, or
`--group allrank`. Rerunning with the same inputs and output root reuses
completed optimization runs. Use a separate output root for the smoke
test so the timed repetitions all use the intended hardware.

Each scene writes its fitted models and optimization logs under
`<output-root>/<group>/<scene>/rep<1|2|3>/`. Quality comes from
`rep1/eval_stride4/metrics.json`, using least-squares alignment to the
ground-truth camera frame, a 2.5 confidence threshold and point stride 4.
The report averages the per-scene pose AUC@5° and F1 at 2, 5, 10 and 20 cm.
Its timing column averages the median of three EPO optimization times per
scene. It excludes base model inference, preparation and evaluation.

The summarizer also accepts the original `ablation_eth3d` results tree.
It requires all 13 scenes and all three repetitions for each published
row. The JSON report includes full precision values, deltas from the
paper and per-scene timings. Use `--check` to require agreement within
`--epsilon` percentage points for quality and `--time-epsilon` seconds for
time. Both default to 0.05, which corresponds to the paper's rounding.
