#!/bin/sh
set -eu
dir=benchmarks/layout/release
out=benchmarks/layout/build/release
sh "$dir/compile-extra.sh"
CP_RAW="$PWD/$out/extra-smoke" CP_TOOLS='rust itk scipy' python3 -B "$dir/extra.py" 16 prepare labels median
test ! -e "$out/extra-smoke/failures.csv"
python3 -B "$dir/extra.py" 256 prepare labels median
