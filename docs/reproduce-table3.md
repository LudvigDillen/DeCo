# Reproduce DeCo Table 3

The runner uses all 13 ETH3D scenes and 20 ScanNet++ test scenes in Table 3.
It also runs the same four configurations on the eight AerialMegaDepth sets
from supplementary Table 7. Run these commands from the DeCo repository root.

## Environment and inputs

In a fresh checkout, initialize the pinned dependencies.

```bash
git submodule update --init -- third_party/blast3r third_party/epo
git -C third_party/epo submodule update --init -- third_party/vggt-omega
```

Use a separate Python 3.11+ environment with the CUDA dependencies and GPU FAISS
described in the [BLASt3R install instructions](https://github.com/Sebo-the-tramp/blast3r/blob/af45022b99156dee6b2dd2980e6f78c5ee1275f0/README.md#install).
Install `h5py` in that environment with `python -m pip install h5py` to prepare
AerialMegaDepth.

The runner pins both BLASt3R model downloads to their original Hugging Face
revisions. To run offline, set the usual Hugging Face cache variables and set
HF_HUB_OFFLINE=1 once the snapshots are cached. Both VGGT-Omega rows require
the same `vggt_omega_1b_416_reproduce.pt` checkpoint as [Table 1](reproduce-table1.md).

## Prepare the datasets

Each prepared dataset root has one directory per scene with images and `gt.pkl`.
Set these paths to your datasets, evaluator, and checkpoint. The prepared
files can go in any writable directory.

```bash
VGGT_OMEGA_CHECKPOINT=/path/to/vggt_omega_1b_416_reproduce.pt
ETH3D_SCANS_DIR=/path/to/eth3d_processed
ETH3D_FULLRES_IMAGES=/path/to/eth3d_fullres_images
ETH3D_EVALUATOR=/path/to/ETH3DMultiViewEvaluation
SCANNETPP_ROOT=/path/to/scannetpp/data
AMD_ROOT=/path/to/aerialmegadepth
ETH3D_PREPARED="$PWD/data/table3/eth3d"
SCANNETPP_PREPARED="$PWD/data/table3/scannetpp"
AMD_WORK="$PWD/data/table3/amd_work"
AMD_PREPARED="$PWD/data/table3/aerialmegadepth"
```

If you need the ETH3D evaluator, follow the
[Table 1 build instructions](reproduce-table1.md#build-the-eth3d-evaluator) and set
`ETH3D_EVALUATOR` to the resulting executable.

Prepare the datasets with these scripts from the pinned BLASt3R checkout.

```bash
BLAST3R="$PWD/third_party/blast3r"
export PYTHONPATH="$BLAST3R/src"

# ETH3D. Scan/pose root has poses/ and dslr_scan_eval/ in each scene.
# Full-resolution image root has images/*.JPG in each scene.
python "$BLAST3R/scripts/preprocessing/prepare_eth3d_processed.py" \
  --eth3d_root "$ETH3D_SCANS_DIR" --image_root "$ETH3D_FULLRES_IMAGES" \
  --out "$ETH3D_PREPARED"

# ScanNet++. Use the same prepared dataset root as Table 1.
python scripts/reproduce_table3.py scenes --dataset scannetpp |
  while read -r dataset scene; do
    python "$BLAST3R/scripts/preprocessing/prepare_scannetpp_multiview.py" \
      --scene "$scene" --dataset-root "$SCANNETPP_ROOT" \
      --output-dir "$SCANNETPP_PREPARED/$scene" \
      --max-images 150 --candidate-images 150 --sampling-seed 0 || exit 1
  done

# AerialMegaDepth. Materialize the exact eight Table 1 frame lists.
python scripts/setup_aerialmegadepth_subsets.py \
  --dataset-root "$AMD_ROOT" --output "$AMD_WORK" \
  --manifest scripts/table1_amd_subsets.json
python "$BLAST3R/scripts/preprocessing/prepare_aerialmegadepth.py" \
  --subsets_dir "$AMD_WORK/subsets" --out "$AMD_PREPARED"
```

## Run and compare

Use one A100 80 GB GPU per scene for comparison with the reported timings.
The four configurations run serially by default. Each configuration runs
a 12-frame warm-up in the same process, then reconstructs and evaluates the
requested scene. Timing excludes the warm-up and evaluation.

### Smoke test

Run the four configurations on ETH3D `courtyard`. Each successful
configuration writes a `DONE` marker under `out/table3-smoke/`.

```bash
python scripts/reproduce_table3.py run --dataset eth3d --scene courtyard \
  --prepared-root "$ETH3D_PREPARED" --eth3d-scans-dir "$ETH3D_SCANS_DIR" \
  --eth3d-evaluator "$ETH3D_EVALUATOR" --checkpoint "$VGGT_OMEGA_CHECKPOINT" \
  --output-root out/table3-smoke
```

### Full run

Run this Bash block from the repository root with the paths above set.

```bash
scenes=$(python scripts/reproduce_table3.py scenes) || exit 1
while IFS=$'\t' read -r dataset scene; do
  case "$dataset" in
    eth3d)
      prepared_root=$ETH3D_PREPARED
      dataset_args=(--eth3d-scans-dir "$ETH3D_SCANS_DIR" --eth3d-evaluator "$ETH3D_EVALUATOR")
      ;;
    scannetpp)
      prepared_root=$SCANNETPP_PREPARED
      dataset_args=(--scannetpp-root "$SCANNETPP_ROOT")
      ;;
    aerialmegadepth)
      prepared_root=$AMD_PREPARED
      dataset_args=(--amd-subsets "$AMD_WORK/subsets")
      ;;
  esac
  python scripts/reproduce_table3.py run --dataset "$dataset" --scene "$scene" \
    --prepared-root "$prepared_root" --checkpoint "$VGGT_OMEGA_CHECKPOINT" \
    --output-root out/table3 "${dataset_args[@]}" || exit 1
done <<< "$scenes"
```

For parallel runs, use one GPU per scene and a shared `--output-root`.
Rerunning with the same inputs and output root reuses completed results. Use
`--dry-run` to inspect the commands or `--arm` to run one configuration. If the
pinned source is in another checkout, pass `--blast3r-root` and
`--vggt-omega-root`.

After all scenes finish, print the paper-format tables and save the comparison.

```bash
python scripts/reproduce_table3.py summarize --results-root out/table3 \
  --output out/table3/table3.json
```

Use `--dataset` to summarize a single dataset or `--check` to require the
specified `--epsilon` in percentage points and `--time-epsilon` in seconds.
The default comparison uses 0.05 in each unit to match the paper's rounding.
Fresh runs can vary with hardware and software, especially in timing.

## Observed rerun deviations

The full rerun completed all four configurations on each of the 41 scenes
and image sets using one A100 80 GB GPU per scene. Both VGGT-Omega
configurations used `vggt_omega_1b_416_reproduce.pt`. The comparison uses
the paper's displayed values and the checker's default tolerances of ±0.05
percentage points for pose and F1 and ±0.05 seconds for time.

| Dataset | Scenes or sets | Quality cells within tolerance | Largest quality deviation | Timing cells within tolerance | Largest timing deviation |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETH3D | 13 | 5/12 | 0.168 pp | 0/4 | 0.92 s |
| ScanNet++ | 20 | 11/12 | 0.066 pp | 0/4 | 3.81 s |
| AerialMegaDepth | 8 | 4/20 | 1.063 pp | 0/4 | 8.56 s |

The largest quality deviation was for BLASt3R with 15 coefficients on
AerialMegaDepth, where F1 at 5 m was 81.54% compared with 82.60% in the paper.
The largest timing deviation was for VGGT-Omega with 15 coefficients on
AerialMegaDepth, at 233.94 s compared with 242.5 s in the paper.
