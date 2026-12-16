#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="${ETH3D_EVALUATOR_SOURCE:-${repo_root}/tools/eth3d_multi_view_evaluation}"
# PCL, Boost, Eigen and compilers come from conda-forge, so no system packages are needed.
build_env="${ETH3D_BUILD_ENV:-${repo_root}/out/eth3d-evaluator-env}"

if [[ ! -x "${build_env}/bin/cmake" ]]; then
  conda create -y -p "${build_env}" -c conda-forge --override-channels \
    pcl boost-cpp eigen cmake make cxx-compiler pkg-config
fi

if [[ ! -d "${source_dir}/.git" ]]; then
  git clone https://github.com/ETH3D/multi-view-evaluation.git "${source_dir}"
fi
# Upstream asks for every PCL module (visualization needs VTK, which the evaluator never
# uses) and appends -std=c++11 after CMake's C++17 flag, which PCL >= 1.12 rejects.
sed -i -e 's/^find_package(PCL 1.7 REQUIRED)$/find_package(PCL 1.7 REQUIRED COMPONENTS common io kdtree search)/' \
  -e 's/ -std=c++11")/")/' "${source_dir}/CMakeLists.txt"

run_in_env=(conda run --no-capture-output -p "${build_env}")
# PCL's io component can also discover VTK and its graphics libraries.
"${run_in_env[@]}" cmake -S "${source_dir}" -B "${source_dir}/build" \
  -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=${build_env}" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_DISABLE_FIND_PACKAGE_VTK=TRUE
"${run_in_env[@]}" cmake --build "${source_dir}/build" --parallel "${JOBS:-$(nproc)}"

echo "Built ${source_dir}/build/ETH3DMultiViewEvaluation"
