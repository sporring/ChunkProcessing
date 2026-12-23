#!/bin/sh
# From the repository root, after build-layout.sh.
set -eu
d=benchmarks/layout/ac-repeat
b=benchmarks/layout/build/ac-repeat
base=481183430e0431421224803c8b221d57f5c14d91
git diff --exit-code v0.1.0 -- benchmarks/median crates/chunkprocessing
mkdir -p "$b/base" "$b/inputs"
git archive "$base" crates/chunkprocessing/src | tar -xf - -C "$b/base"
rustc --edition=2021 -C opt-level=3 --crate-name baseline --crate-type rlib \
    "$b/base/crates/chunkprocessing/src/lib.rs" -o "$b/libbaseline.rlib"
python3 -B "$d/plane.py" build
rustc --edition=2021 -C opt-level=3 --cfg cp_baseline \
    --extern baseline="$b/libbaseline.rlib" --extern chunkprocessing="$b/libchunkprocessing.rlib" \
    "$b/plane.rs" -o "$b/plane"
python3 -B benchmarks/median/float_inputs.py "$b/inputs"
