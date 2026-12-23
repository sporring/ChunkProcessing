#!/bin/sh
set -eu
l=benchmarks/layout
b=$l/build/ac-repeat
git diff --exit-code v0.1.0 -- "$l"/arrays.py "$l"/planes.fsx "$l"/masks.py "$l"/compare_masks.* "$l"/compare_matlab.m "$l"/run_masks.sh "$l"/CMakeLists.txt "$l"/itk_*.cpp
cmake -S "$l" -B "$b/itk" -DCMAKE_BUILD_TYPE=Release -DITK_DIR="${ITK_DIR:-/opt/homebrew/opt/itk/lib/cmake/ITK-5.4}"
cmake --build "$b/itk"
python3 -B "$l/ac-repeat/prepare.py" "$1" "$2"
