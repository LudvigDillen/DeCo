# Reproduce DeCo Table 4

Table 4 compares affine depth fitting with DeCo on 454 images from the
13 ETH3D scenes used in Table 1. It reports mean absolute relative depth
error (AbsRel, lower is better) for 100 and 500 depth samples per image
and for a fit to all valid pixels.

## Prepare the environment and data

From the repository root, activate a CUDA-enabled Python environment
with [EPO installed](development-setup.md#depth-refinement-and-epo).
The fitting script also runs on CPU. The model cache builders require
CUDA.

```bash
git -C third_party/epo submodule update --init -- third_party/depth_anything_3
python -m pip install -e './third_party/epo[da3]'
python -m pip install imageio==2.38.0 safetensors==0.8.0 timm==1.0.31 wandb
git clone https://github.com/lpiccinelli-eth/UniDepth.git ../deco-unidepth
git -C ../deco-unidepth checkout 8d8cfe4c7ee15297099983607febf0d4f32eb3d6
export PYTHONPATH="$PWD/../deco-unidepth${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install 'git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a'
```

Use the [ETH3D high-resolution training scenes](https://www.eth3d.net/datasets#high-res-multi-view).
Set `ETH3D_ROOT` to the prepared `eth3d_processed` directory. Each scene
needs `undistorted_images/`, `undistorted_camera_params/` (one `.npy`
calibration per image), and `undistorted_depths/` (one `.npy` laser-scan
ground-truth depth map per image, in metres along the camera z-axis).
Use the same image stems and pixel grid for RGB and depth. The rerun used
600 × 400 pixels. Keep missing depth invalid, and scale the camera parameters
to the prepared image grid. UniDepth v2 and MoGe-2 use that calibration.

If starting from the published depth archives, the raw float32 maps are in
the distorted camera frame. Undistort them first, then save them as `.npy`
on the same 600 × 400 grid as the images. See the [ETH3D depth format](https://www.eth3d.net/documentation)
and the [DVLT depth undistortion recipe](https://github.com/nv-tlabs/dvlt/blob/134b21f2af02d98039e79ab5dd48f36dc8123c97/src/dvlt/scripts/preprocess/preprocess_eth3d.md).

The paper used the 512 checkpoint for the VGGT-Omega row. The release
defaults to the 416 checkpoint. Set `VGGT_512` to compare both under the
same fitting and evaluation protocol. Both downloads require access to the
[VGGT-Omega model files](https://huggingface.co/facebook/VGGT-Omega/tree/main).
The evaluator checks the checkpoint SHA-256 and resolution recorded by
the VGGT-Omega cache builder. The other three builders download their
pinned model snapshots. Use `--snapshot` to point to a local copy.

```bash
ETH3D_ROOT=/path/to/eth3d_processed
VGGT_416=/path/to/vggt_omega_1b_416_reproduce.pt
# Optional: set VGGT_512=/path/to/vggt_omega_1b_512.pt to run the original checkpoint
CACHE_ROOT="$PWD/datasets/eth3d_depth_cache"
RESULTS_ROOT="$PWD/out/table4"
```

## Build feature caches

Run this Bash block from the repository root. For a smoke test, replace
the first line with `scenes=courtyard`.

```bash
scenes=$(python scripts/reproduce_table4.py scenes) || exit 1
while IFS= read -r scene; do
  images="$ETH3D_ROOT/$scene/undistorted_images/*"
  intrinsics="$ETH3D_ROOT/$scene/undistorted_camera_params"

  python datasets/build_vggt_omega_cache.py "$images" \
    "$CACHE_ROOT/$scene/vggt-omega-1b-416" \
    --checkpoint "$VGGT_416" --image_resolution 416 --save_features || exit 1

  if [[ -n "${VGGT_512:-}" ]]; then
    python datasets/build_vggt_omega_cache.py "$images" \
      "$CACHE_ROOT/$scene/vggt-omega-1b-512" \
      --checkpoint "$VGGT_512" --image_resolution 512 --save_features || exit 1
  fi

  for pair in da3-mono:da3mono-large unidepth-v2:unidepth-v2-vitl14 moge-2:moge-2-vitl; do
    python datasets/build_feature_depth_cache.py "$images" \
      "$CACHE_ROOT/$scene/${pair#*:}" --model "${pair%%:*}" \
      --intrinsics_dir "$intrinsics" || exit 1
  done
done <<< "$scenes"
```

## Fit and compare

For each image and each of five seeds, the evaluator samples 100 and 500
valid ground-truth depths using one shared order. Both methods are scored
on the same pixels outside the 500-sample set. The all-pixels column uses
every valid pixel for fitting and scoring. DeCo fits a log scale and
16 feature coefficients with ridge weight 10. Both methods use Huber loss
on log depth.

The following commands run each of the four release rows and, when
`VGGT_512` is set, the original checkpoint row. To try one scene, pass
`--scenes courtyard` to `run` and use a separate results directory.

```bash
models=(vggt-omega-416 da3-mono unidepth-v2 moge-2)
summary_args=()
if [[ -n "${VGGT_512:-}" ]]; then
  models+=(vggt-omega-512)
  summary_args+=(--include-512)
fi
for model in "${models[@]}"; do
  python scripts/reproduce_table4.py run --model "$model" \
    --gt-root "$ETH3D_ROOT" --cache-root "$CACHE_ROOT" \
    --results-root "$RESULTS_ROOT" || exit 1
done
python scripts/reproduce_table4.py summarize "${summary_args[@]}" \
  --results-root "$RESULTS_ROOT" --output "$RESULTS_ROOT/table4.json"
```

The JSON report includes the published values, full precision rerun
scores, and the 416–512 differences when both rows are present.

## Rerun results

AbsRel (%) over 454 images from 13 ETH3D scenes. Lower is better.

| Model | 100 Affine | 100 DeCo | 500 Affine | 500 DeCo | All Affine | All DeCo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VGGT-Omega (416) | 3.02 | 2.26 | 2.98 | 2.07 | 2.97 | 2.00 |
| VGGT-Omega (512) | 1.66 | 1.38 | 1.64 | 1.28 | 1.64 | 1.23 |
| DA3-Mono | 4.28 | 4.03 | 4.25 | 3.48 | 4.24 | 3.35 |
| UniDepth v2 | 3.02 | 2.57 | 3.00 | 2.31 | 2.99 | 2.13 |
| MoGe-2 | 2.84 | 2.07 | 2.81 | 1.90 | 2.81 | 1.83 |

The four paper rows match the published values to two decimal places.
DeCo lowers AbsRel relative to affine alignment in every comparison.
