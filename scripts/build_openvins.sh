#!/usr/bin/env bash
# ROS-free OpenVINS build used by tools/openvins/run_compare.py.
# Clones into third_party/ (gitignored) and dumps TUM poses from run_simulation.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/third_party/open_vins"
BUILD="$ROOT/third_party/open_vins_build"
if [[ ! -d "$SRC/.git" ]]; then
  mkdir -p "$ROOT/third_party"
  git clone --depth 1 https://github.com/rpng/open_vins.git "$SRC"
fi
if ! grep -q OV_TUM_EST "$SRC/ov_msckf/src/run_simulation.cpp"; then
  patch -d "$SRC" -p1 < "$ROOT/tools/openvins/run_simulation_dump.patch"
fi
grep -q OV_TUM_EST "$SRC/ov_msckf/src/run_simulation.cpp"
cmake -S "$SRC/ov_msckf" -B "$BUILD" -DENABLE_ROS=OFF -DENABLE_ARUCO_TAGS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD" -j2 --target run_simulation
echo "built $BUILD/run_simulation"
