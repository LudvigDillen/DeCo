#!/usr/bin/env bash
# Build the Python bindings MP-SfM needs for DeCo Table 2 into the active
# Python environment: pyceres from source, and the COLMAP fork, whose library
# is installed into the environment's prefix before pycolmap is built. The fork
# adds the depth-basis bundle adjuster (pycolmap.create_depth_basis_bundle_adjuster)
# on top of the MP-SfM COLMAP base.
#
# Needs the COLMAP build dependencies (CMake, Ninja, a C++17 compiler, Boost,
# Eigen, Ceres, FLANN, FreeImage, METIS, glog, SQLite, GLEW, CGAL). On Ubuntu
# 24.04 they are listed in docs/reproduce-table2.md.
#
#   PYCOLMAP_SRC  source checkout (default: out/colmap-mpsfm)
#   COLMAP_PREFIX install prefix of the COLMAP library (default: the active
#                 Python environment, sys.prefix)
#   COLMAP_REPO   fork URL (default: https://github.com/vlarsson/colmap.git)
#   PYCERES_SRC   pyceres checkout (default: out/pyceres)
set -euo pipefail

COLMAP_REPO=${COLMAP_REPO:-https://github.com/vlarsson/colmap.git}
COLMAP_COMMIT=52dad277ce463165e9153f26a901e382d5cc42db  # branch mpsfm_depth_basis
SRC=${PYCOLMAP_SRC:-out/colmap-mpsfm}
PYCERES_COMMIT=477a507e5cdec3109d921cfbdbb9415def7aaef4
PYCERES_SRC=${PYCERES_SRC:-out/pyceres}

# pyceres, built against the system Ceres as in the tested environment
if [ ! -d "$PYCERES_SRC/.git" ]; then
  git clone https://github.com/cvg/pyceres.git "$PYCERES_SRC"
fi
git -C "$PYCERES_SRC" fetch --quiet origin
git -C "$PYCERES_SRC" checkout --quiet --detach "$PYCERES_COMMIT"
python -m pip install "$PYCERES_SRC"

if [ ! -d "$SRC/.git" ]; then
  git clone --filter=blob:none "$COLMAP_REPO" "$SRC"
fi
git -C "$SRC" fetch --quiet origin "$COLMAP_COMMIT"
git -C "$SRC" checkout --quiet --detach "$COLMAP_COMMIT"

PREFIX=${COLMAP_PREFIX:-$(python -c "import sys; print(sys.prefix)")}

# Same options as the tested build. pycolmap links the installed library, so
# the prefix goes first on CMAKE_PREFIX_PATH (another COLMAP, e.g. in
# /usr/local, must not be picked up).
cmake -S "$SRC" -B "$SRC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCUDA_ENABLED=OFF -DGUI_ENABLED=OFF -DTESTS_ENABLED=OFF \
  -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build "$SRC/build" --target install
CMAKE_PREFIX_PATH="$PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}" python -m pip install "$SRC"

python - <<'EOF'
import pyceres
import pycolmap

assert hasattr(pycolmap, "create_depth_basis_bundle_adjuster"), "pycolmap lacks the depth-basis adjuster"
print(f"pycolmap {pycolmap.__version__} with the depth-basis bundle adjuster: {pycolmap.__file__}")
EOF
