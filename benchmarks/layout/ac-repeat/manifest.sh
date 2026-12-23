#!/bin/sh
set -eu
b=benchmarks/layout/build/ac-repeat
date -u
uname -smr
sw_vers
sysctl -n machdep.cpu.brand_string hw.memsize hw.ncpu
pmset -g custom
rustc -Vv
rustc --print cfg | grep target_feature
echo "rustc --edition=2021 -C opt-level=3, default CPU, no optional features"
clang++ --version | head -2
cmake --version | head -1
grep 'ITK_DIR:\|CMAKE_CXX_FLAGS_RELEASE:STRING' "$b/itk/CMakeCache.txt"
dotnet --version
dotnet --list-runtimes | grep NETCore
python3 -B -c "import sys, numpy, scipy, tifffile; print(sys.version, 'NumPy',numpy.__version__,'SciPy',scipy.__version__,'tifffile',tifffile.__version__)"
echo "Release commit and tree of crates/chunkprocessing"
git rev-parse 'v0.1.0^{}' v0.1.0:crates/chunkprocessing
echo "Historical Rust control"
git rev-parse 4811834
echo "qim3d input checkout"
git -C ../qim3d rev-parse HEAD
git -C ../qim3d diff --exit-code 5bb1a48 -- qim3d/examples/bone_128x128x128.tif qim3d/examples/fly_150x256x256.tif
shasum -a 256 ../qim3d/qim3d/examples/bone_128x128x128.tif ../qim3d/qim3d/examples/fly_150x256x256.tif
echo "Local binary hashes"
(cd "$b"; shasum -a 256 layout plane residency libbaseline.rlib libchunkprocessing.rlib itk/itk_median itk/itk_masks)
echo "Driver hashes relative to repository root"
shasum -a 256 benchmarks/layout/layout.rs benchmarks/layout/residency.rs benchmarks/layout/rss.py benchmarks/layout/arrays.py benchmarks/layout/masks.py benchmarks/layout/planes.fsx benchmarks/layout/compare_masks.py benchmarks/layout/compare_masks.fsx benchmarks/layout/itk_*.cpp benchmarks/layout/CMakeLists.txt benchmarks/layout/run_masks.sh benchmarks/layout/compare_matlab.m benchmarks/median/float*.rs benchmarks/median/float_inputs.py
