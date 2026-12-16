# Reproduce DeCo Table 2

Table 2 runs DeCo inside MP-SfM, an incremental SfM pipeline that uses
monocular depth and normal priors. All rows use SuperPoint + LightGlue
matches and MoGe-2 depth, with normals from Metric3D-v2. Only the depth
refinement differs between rows.

| Row | MP-SfM config (`third_party/mpsfm/configs/paper/`) | Depth unknowns per image |
| --- | --- | ---: |
| Scale | `repr-sp-lg_moge2-noint.yaml` | 1 |
| Dense | `repr-sp-lg_moge2.yaml` | about 1.6M |
| DeCo | `repr-sp-lg_moge2-basis-ridge-freeoff.yaml` | 17 |

- **Scale** aligns the MoGe-2 depth with one scale per image and does not
  refine it further.
- **Dense** uses MP-SfM's dense depth refinement, which integrates normals
  on the GPU.
- **DeCo** keeps the scale and adds 16 coefficients per image, which
  multiply whitened features from the last layer of MoGe-2. The
  coefficients are optimized jointly with the poses and points in bundle
  adjustment. They have a Gaussian prior with a standard deviation of
  0.02, and the scale has no prior.

The prior strength was chosen on the ETH3D scenes `bridge`,
`exhibition_hall`, `living_room` and `terrains`.

The table reports the pose AUC at 1° and 5° on four groups of MP-SfM's
low-overlap test sets: ETH3D <30% and All, and SMERF Low and High. The
pose error of an image pair is the maximum of its relative rotation and
translation angular errors. MP-SfM computes the AUC for each scene over
all image pairs of its test sets, then averages over scenes. Pairs with an
unregistered image count as 180° errors. Each row is run three times, and
the paper reports the mean of the three runs, each rounded to 0.1.

## Code and environment

MP-SfM with the DeCo integration is the submodule `third_party/mpsfm`, a
fork of [cvg/mpsfm](https://github.com/cvg/mpsfm) on the branch
`multi_basis_depth`. Its bundle adjustment needs two Python bindings
built from source. One is pycolmap from the COLMAP fork
[vlarsson/colmap](https://github.com/vlarsson/colmap) at
`52dad277` on the branch `mpsfm_depth_basis`. The fork adds
`pycolmap.create_depth_basis_bundle_adjuster`. The other is
[pyceres](https://github.com/cvg/pyceres) at `477a507e`.

The tested environment ran Ubuntu 24.04 with Python 3.11, PyTorch 2.5.1
with CUDA 12.4, CuPy 14.2 and Ceres 2.2. It had an NVIDIA RTX 3080 Ti
with 12 GB, 20 CPU cores and 125 GB of RAM. `scripts/constraints_table2.txt`
lists every package version.

Install the COLMAP build dependencies, plus `7z`, `unzip` and `wget` for
the dataset download.

```bash
sudo apt-get install git cmake ninja-build build-essential \
  libboost-program-options-dev libboost-graph-dev libboost-system-dev \
  libeigen3-dev libflann-dev libfreeimage-dev libmetis-dev \
  libgoogle-glog-dev libgtest-dev libgmock-dev libsqlite3-dev libglew-dev \
  qtbase5-dev libqt5opengl5-dev libcgal-dev libceres-dev \
  p7zip-full unzip wget
```

From the repository root, initialize MP-SfM and the submodules it uses for
these configurations.

```bash
git submodule update --init -- third_party/mpsfm
git -C third_party/mpsfm submodule update --init -- \
  third_party/Metric3D third_party/SuperGluePretrainedNetwork \
  third_party/Sky-Segmentation-and-Post-processing third_party/DSINE
```

Create the environment. mmcv 1.7.2 is built first, because its build
needs `pkg_resources`, which setuptools 81 and later no longer provide.
The bindings script builds pyceres, installs the COLMAP fork into the
environment's prefix, and builds pycolmap against it. It takes about 20
minutes.

```bash
python3.11 -m venv ../deco-mpsfm-env
source ../deco-mpsfm-env/bin/activate
python -m pip install -U pip wheel setuptools==69.5.1
python -m pip install --no-build-isolation mmcv==1.7.2
python -m pip install --no-deps -r scripts/constraints_table2.txt \
  --extra-index-url https://download.pytorch.org/whl/cu124
python -m pip install --no-deps \
  "lightglue @ git+https://github.com/cvg/LightGlue@5a650c444718caffc2669dc0094cde908f42dd73" \
  "moge @ git+https://github.com/microsoft/MoGe.git@0286b495230a074aadf1c76cc5c679e943e5d1c6" \
  "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@c5daf6f6c244d251f252102d09e9b7bcef791a38"
python -m pip install --no-deps -e third_party/mpsfm
bash scripts/build_mpsfm_bindings.sh
```

The bindings script clones its sources to `out/colmap-mpsfm` and
`out/pyceres`. Set `PYCOLMAP_SRC` and `PYCERES_SRC` to use other
locations.

## Data and checkpoints

The runner keeps everything in one output root, `out/table2` by default.

| Path | Contents |
| --- | --- |
| `<root>/eth3d/data`, `<root>/smerf/data` | Prepared datasets |
| `<root>/<dataset>/cache_dir` | Features, matches and depth and normal priors |
| `<root>/<dataset>/experiments` | Per-test-set results |
| `<root>/weights` | Metric3D-v2 and sky-segmentation weights |
| `<root>/logs` | One log per job |

### Datasets

Prepare the datasets before the first run. Run the following
from the DeCo repository root. Each script downloads one dataset and
prepares it. `--delete-files` removes the archives afterwards.

```bash
(
  cd third_party/mpsfm
  export MPSFM_BENCHMARKS_DIR="$PWD/../../out/table2"
  unset MPSFM_ETH3D_DATA_DIR MPSFM_SMERF_DATA_DIR
  python mpsfm/data_proc/prepare/eth3d.py --delete-files
  python mpsfm/data_proc/prepare/smerf.py --delete-files
)
```

The sources are
[ETH3D multi-view DSLR, undistorted](https://www.eth3d.net/datasets#high-res-multi-view)
and the four [SMERF](https://smerf-3d.github.io/) scenes from the ZipNeRF
release. Prepared, they take about 13 GB and 31 GB. To reuse prepared data
from elsewhere, pass `--eth3d-data` and `--smerf-data`. Before starting
MP-SfM, the runner checks for nonempty images and reconstruction
directories for every scene of each selected dataset. This keeps
MP-SfM's automatic preparation away from shared data. The test-set lists
are in `third_party/mpsfm/local/testsets`.

### Checkpoints

The following weights download on first use.

- MoGe-2: `Ruicheng/moge-2-vitl-normal` at Hugging Face revision
  `cb0e8bbd`, cached in `HF_HOME`.
- Metric3D-v2 ViT-giant2: `metric_depth_vit_giant2_800k.pth`
  [from Hugging Face](https://huggingface.co/JUGGHM/Metric3D/blob/main/metric_depth_vit_giant2_800k.pth).
- The sky-segmentation ONNX model, via gdown.

The weights go to `--weights-dir`, which defaults to `<root>/weights`.
SuperPoint and LightGlue weights are downloaded through `torch.hub`.

To avoid rate limits during cache warm-up, download the sky-segmentation
and NetVLAD files below once before starting workers. The sky-segmentation
mirror has the same SHA-256 as the file MP-SfM downloads from Google Drive.

| File | Destination | SHA-256 |
| --- | --- | --- |
| [`skyseg.onnx`](https://huggingface.co/JianyuanWang/skyseg/blob/3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f/skyseg.onnx) | `<weights-dir>/skyseg.onnx` | `ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39` |
| [`Pitts30K_struct.mat`](https://cvg-data.inf.ethz.ch/hloc/netvlad/Pitts30K_struct.mat), the NetVLAD retrieval weights. The server answers HTTP 429 when many jobs download at once. | `$TORCH_HOME/hub/netvlad/VGG16-NetVLAD-Pitts30K.mat` | `a67d9d897d3b7942f206478e3a22a4c4c9653172ae2447041d35f6cb278fdc67` |

MP-SfM does not catch a failed download as an error. The reconstruction
of that test set fails, and `run` reports the job as `FAIL` because the
job wrote no results.

## Smoke test

This command runs all three rows three times on one ETH3D <30% test set
with 17 images, and then on one SMERF Low test set with 55 images.
`summarize` aggregates the selected test sets with MP-SfM's evaluator.

```bash
python scripts/reproduce_table2.py run --output-root out/table2-smoke \
  --eth3d-data out/table2/eth3d/data --weights-dir out/table2/weights \
  --dataset eth3d --mode leq30 --scene courtyard --testset-id 0
python scripts/reproduce_table2.py summarize --results-root out/table2-smoke \
  --dataset eth3d --mode leq30 --scene courtyard --testset-id 0

python scripts/reproduce_table2.py run --output-root out/table2-smoke \
  --smerf-data out/table2/smerf/data --weights-dir out/table2/weights \
  --dataset smerf --mode low --scene nyc --testset-id 0
python scripts/reproduce_table2.py summarize --results-root out/table2-smoke \
  --dataset smerf --mode low --scene nyc --testset-id 0
```

Add `--dry-run` to print the MP-SfM commands and paths.

## Full run and comparison

```bash
python scripts/reproduce_table2.py run --output-root out/table2 -j 8
python scripts/reproduce_table2.py summarize --results-root out/table2 \
  --output out/table2/table2.json --check
```

`run` works in two phases.

1. It runs the first repetition of each row, processing one scene at a
   time. MP-SfM keeps one HDF5 cache file per scene, and concurrent
   writers corrupt it, so `--warmup-jobs` controls how many scenes run in
   parallel. The default is 1, because the depth and normal networks
   share one GPU.
2. After all warm-up jobs succeed, it runs the second and third repetitions
   with `-j` parallel jobs, using the filled caches.

The runner sets `OMP_NUM_THREADS=2` and `KMP_BLOCKTIME=0`, because
OpenMP spin-waiting slows parallel jobs down considerably. A SMERF
High job needs 10 to 16 GB of RAM. Finished test sets are skipped, so
running the same command again with its caches resumes an interrupted
run. To split work across machines with a shared output root, assign each
dataset and scene pair to a single invocation using `--dataset` and
`--scene`. Modes and variants for the same scene share its cache.

`summarize` prints each cell's three runs, their mean, and the difference
from the paper in percentage points. `--output` writes all of them to a
JSON file at full precision. `--check` requires three complete runs with
finite AUCs for each selected Table 2 cell. It exits with a nonzero status
if AUC@1° or AUC@5° differs from the paper by more than `--epsilon`, which
defaults to 0.05 pp.

A run counts only when it has results for every test set of its group.
The summary averages the available complete runs and displays their count.
The default modes are the four Table 2 groups. Pass `--mode minimal leq5 leq10 medium`
for the remaining groups of supplementary Table 8.

## Results

MP-SfM sets no random seeds, and RANSAC and multithreaded optimization
make each reconstruction nondeterministic. In the paper's runs, single
runs of a row differed by up to 1.6 pp in AUC@1° on ETH3D and by more on
SMERF, so expect differences from the paper of the same order. The smoke
test covers a single test set, so its values vary even more between runs.

The full Table 2 rerun comparison is pending.
