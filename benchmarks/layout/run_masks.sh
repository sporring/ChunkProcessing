#!/bin/sh
# Run in a fresh directory after the median input files have been generated.
set -eu
bench=$(cd "$(dirname "$0")" && pwd)
: "${MANAGED:?Set MANAGED to the directory containing the matching release assembly}"
: "${ITK_BIN:?Set ITK_BIN to the directory containing itk_masks}"
export DYLD_LIBRARY_PATH="$MANAGED${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export LD_LIBRARY_PATH="$MANAGED${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DOTNET_TieredCompilation="${DOTNET_TieredCompilation:-0}"
python3 -B "$bench/masks.py"
for run in 1 2 3; do
    case "$run" in
      1) programs="arrays planes itk" ;;
      2) programs="planes itk arrays" ;;
      3) programs="itk arrays planes" ;;
    esac
    for program in $programs; do
        case "$program" in
          arrays) python3 -B "$bench/compare_masks.py" > "mask-arrays-$run.csv" ;;
          planes) dotnet fsi --reference:"$MANAGED/ChunkProcessing.dll" --exec "$bench/compare_masks.fsx" > "mask-planes-$run.csv" ;;
          itk) "$ITK_BIN/itk_masks" > "mask-itk-$run.csv" ;;
        esac
    done
done
