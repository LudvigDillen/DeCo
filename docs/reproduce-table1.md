# Reproduce DeCo Table 1

Table 1 compares multi-view reconstruction on 13 ETH3D scenes, 20 ScanNet++
test scenes, and eight 150-image AerialMegaDepth sets. Run the commands
below from the repository root.

## Environment

Follow the [DeCo setup guide](development-setup.md#depth-refinement-and-epo)
for the environment and the 416 checkpoint. The runner checks the
checkpoint's SHA-256 digest.

With that environment active, install the additional Table 1 dependencies
for densification, bundle adjustment, and AerialMegaDepth preparation.

```bash
git -C third_party/epo submodule update --init -- third_party/Any2Full
python -m pip install -r scripts/requirements_epo_ba.txt h5py
```

## Data and evaluator

| Variable | Required input |
| --- | --- |
| `ETH3D_ROOT` | Prepared `eth3d_processed/<scene>/` directories with `undistorted_images/`, camera-from-world matrices in `poses/`, and the scan files referenced by `dslr_scan_eval/scan_alignment.mlp`. [ETH3D high-resolution multi-view data](https://www.eth3d.net/datasets#high-res-multi-view) |
| `SCANNETPP_ROOT` | Prepared `<scene>/` directories with `dslr/resized_undistorted_images/`, `dslr/nerfstudio/transforms_undistorted.json`, and reference depths under `rendered_depth/`. The runner selects up to 150 frames per scene. [ScanNet++ toolbox](https://github.com/scannetpp/scannetpp) |
| `AMD_ROOT` | Extracted AerialMegaDepth scenes `0015` and `0022`, including their metric COLMAP models and depths. The runner materializes the eight exact frame lists. [AerialMegaDepth data](https://huggingface.co/datasets/kvuong2711/aerialmegadepth) · [Frame lists](../scripts/table1_amd_subsets.json) |
| `ETH3D_EVALUATOR` | Path to the `ETH3DMultiViewEvaluation` executable. [Evaluator build script](../scripts/build_eth3d_evaluator.sh) |

### Build the ETH3D evaluator

Install Conda and run the evaluator build script.

```bash
bash scripts/build_eth3d_evaluator.sh
```

The script creates a build environment under `out/eth3d-evaluator-env/`.
Set `ETH3D_BUILD_ENV` to use a different Conda prefix. The executable is
written to `tools/eth3d_multi_view_evaluation/build/ETH3DMultiViewEvaluation`.

## Run and compare

Set the paths below to your local inputs. The full run evaluates quality
and times three repetitions. The paper measured timing on an otherwise idle
A100 40 GB.

```bash
export VGGT_OMEGA_CHECKPOINT=/path/to/vggt_omega_1b_416_reproduce.pt
export ETH3D_ROOT=/path/to/prepared/eth3d
export ETH3D_EVALUATOR=/path/to/ETH3DMultiViewEvaluation
export SCANNETPP_ROOT=/path/to/prepared/scannetpp/data
export AMD_ROOT=/path/to/aerialmegadepth

python scripts/reproduce_table1.py run \
  --checkpoint "$VGGT_OMEGA_CHECKPOINT" \
  --eth3d-root "$ETH3D_ROOT" --eth3d-evaluator "$ETH3D_EVALUATOR" \
  --scannetpp-root "$SCANNETPP_ROOT" --amd-root "$AMD_ROOT"

python scripts/reproduce_table1.py summarize --results-root out/table1 \
  --output out/table1/table1.json
```

For prepared aerial sets, pass `--amd-subsets /path/to/subsets` in
place of `--amd-root "$AMD_ROOT"`. For a smoke test, add
`--dataset eth3d --scene courtyard --stage quality` to the run command
and use `--output-root out/table1-smoke`. Add `--dry-run` to inspect
the commands and environment.

To distribute the run, list the dataset and scene pairs with
`python scripts/reproduce_table1.py scenes`. Pass `--dataset` and
`--scene` to each invocation and share an output root. Run one scene at
a time per GPU for comparable timings.

The summarizer also accepts the original output tree through
`--results-root`. It exits nonzero for missing or out-of-tolerance cells.

## Observed rerun deviations

The full rerun at DeCo commit `9a3dcb4` completed all 41 scenes and
image sets. The checker compares the rerun with the paper's displayed values
at ±0.05 percentage points for pose AUC and depth F1 and ±0.05 seconds for time.
It writes the full-precision report to `table1.json` and returns a nonzero exit
status when any cell falls outside the specified tolerances.

| Dataset | Scenes or sets | Quality cells within tolerance | Largest quality deviation | Timing cells within tolerance | Largest timing deviation |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETH3D | 13 | 25/25 | 0.050 pp | 2/4 | 1.59 s |
| ScanNet++ | 20 | 23/25 | 0.191 pp | 2/4 | 0.92 s |
| AerialMegaDepth | 8 | 22/25 | 1.291 pp | 2/4 | 3.85 s |

All five quality cells outside tolerance were in the DeCo row. On ScanNet++,
AUC@5° was 87.68% vs 87.6% and F1 at 2 cm was 67.69% vs 67.5%. On
AerialMegaDepth, F1 was 37.31% vs 38.6% at 0.5 m, 60.97% vs 62.1% at 1 m,
and 79.12% vs 79.6% at 2 m. The largest timing shift was for VGGT-Omega + BA
on AerialMegaDepth, from 169.4 s in the paper to 173.25 s in the rerun.

The timing columns use the mean across scenes of the median of three serial
repetitions per scene. These differences describe one complete rerun and give
a reference for interpreting results on another machine.
