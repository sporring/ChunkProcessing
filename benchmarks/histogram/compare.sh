#!/bin/sh
# Use a fresh directory. Only the historical core source is extracted.
set -eu
cd "$(dirname "$0")/../.."
d=${1:-target/histogram}
mkdir -p "$(dirname "$d")"
mkdir "$d"
git archive 5a3bbe8 crates/chunkprocessing/src | tar xf - -C "$d"
python3 -B benchmarks/rustc_deps.py "$d/deps.args"
rustc -O --edition 2021 --crate-type rlib --crate-name chunkprocessing -C metadata=previous \
    "$d/crates/chunkprocessing/src/lib.rs" -o "$d/libprevious.rlib"
rustc "@$d/deps.args" -O --edition 2021 --crate-type rlib --crate-name chunkprocessing -C metadata=current \
    crates/chunkprocessing/src/lib.rs -o "$d/libcurrent.rlib"
rustc "@$d/deps.args" -O --edition 2021 benchmarks/histogram/main.rs --extern baseline="$d/libprevious.rlib" \
    --extern chunkprocessing="$d/libcurrent.rlib" -o "$d/compare"
rustc "@$d/deps.args" -O --edition 2021 benchmarks/histogram/selection.rs \
    --extern chunkprocessing="$d/libcurrent.rlib" -o "$d/selection"
{
    echo 'launch,input,query,variant,visit,calls,elapsed_ns,allocations,result_bits'
    for i in 0 1 2 3; do "$d/compare" "$i"; done
} > "$d/raw.csv"
{
    echo 'launch,input,samples,variant,visit,calls,elapsed_ns,allocations'
    for i in 0 1 2 3; do "$d/selection" "$i"; done
} > "$d/selection.csv"
python3 -B benchmarks/histogram/summary.py "$d/raw.csv" "$d/selection.csv"
