# Install and run DeCo

## Depth refinement and EPO

Use Linux with an NVIDIA GPU, Git, and Python 3.11 with `venv`. Triton
needs a C compiler such as GCC and the matching Python development headers
to build its CUDA launcher on first use.

Clone the repository and initialize the EPO and VGGT submodules at their
pinned revisions. If you already have a clone, start with the submodule
commands from the repository root.

```bash
git clone https://github.com/LudvigDillen/DeCo.git
cd DeCo
git submodule update --init -- third_party/epo
git -C third_party/epo submodule update --init -- third_party/vggt third_party/vggt-omega
```

The virtual environment below uses PyTorch 2.13 with CUDA 12.6. If your GPU
needs a different CUDA build, use the corresponding PyTorch 2.13 wheels.
[PyTorch wheel commands](https://pytorch.org/get-started/previous-versions/#v2130)

```bash
python3.11 -m venv ../deco-epo-env
source ../deco-epo-env/bin/activate
python -m pip install torch==2.13.0 torchvision==0.28.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e './third_party/epo[vggt_omega]'
```

Request access to the VGGT-Omega weights on Hugging Face and download
`vggt_omega_1b_416_reproduce.pt`. Keep the weights in a folder of your choice.
[416 checkpoint](https://huggingface.co/facebook/VGGT-Omega/blob/main/vggt_omega_1b_416_reproduce.pt)

## Quick start

Put about 10 overlapping JPG or PNG photos of a static scene in one folder.
Use photos from the same camera at a fixed focal length. From the repository
root with the environment active, replace the two input paths and run the
command on a CUDA GPU.

```bash
python scripts/run_deco.py \
  --images /path/to/scene/images \
  --checkpoint /path/to/vggt_omega_1b_416_reproduce.pt \
  --output out/quickstart
```

The command runs VGGT-Omega at 416 pixels, then applies the DeCo refinement
used in [Table 1](reproduce-table1.md). Choose a new output directory for each run.

| Output in `out/quickstart/` | Contents |
| --- | --- |
| `sparse_vggt_omega/` | Initial COLMAP reconstruction, depth maps, and depth-head features |
| `sparse_vggt_omega_epo/` | Refined COLMAP reconstruction |
| `dense_depths.pth` | Depth maps in a PyTorch archive. For each image stem, `images[stem]["base"]` is the initial depth and `images[stem]["dense"]` is the refined depth. |

## Data and experiment outputs

Transfer or download the datasets and model weights separately. The default
checkpoint directory is `checkpoints/` at the repository root. Set
`SC3R_CHECKPOINTS` to use a different directory or pass `--checkpoint` where the
CLI accepts it. Pass dataset locations through `--dataset-root` where available.
If you need to resume experiments, transfer their caches and output directories
separately as well.

## Standalone depth refinement

From the repository root, use this command to see the options for
standalone depth refinement.

```bash
python -m depth_refinement.cli --help
```
