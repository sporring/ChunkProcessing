#!/bin/sh
# Use each revision's spelling of the Ball API with the same workload.
set -eu
out=${1:-target/packed-sweep}
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(cd "$out" && pwd)
root="$out/source"
mkdir "$root"
base=0565aea865a696635263170a6bc95b41f7ebca17
git archive "$base" crates/chunkprocessing/src benchmarks/packed tests/support | tar -xf - -C "$root"
{
    echo "Baseline $base"
    git rev-parse HEAD
    git status --short -- crates/chunkprocessing/src benchmarks/packed tests/support
    git hash-object crates/chunkprocessing/src/morphology/ball.rs benchmarks/packed/padding.rs
    rustc -Vv
    uname -msr
} > "$out/host.txt"
python3 -B benchmarks/rustc_deps.py "$out/deps.args"
build() {
    rustc "@$out/deps.args" -O --edition 2021 --crate-name chunkprocessing --crate-type rlib \
        crates/chunkprocessing/src/lib.rs --out-dir "$out"
    rustc "@$out/deps.args" -O --edition 2021 --extern chunkprocessing="$out/libchunkprocessing.rlib" \
        benchmarks/packed/main.rs -o "$out/$1"
}
(cd "$root" && build old)
build new
stamp() {
    date -u '+%Y-%m-%dT%H:%M:%SZ'
    if command -v pmset >/dev/null; then
        pmset -g batt | head -1
        pmset -g custom | grep -E '^AC Power|^Battery Power|lowpowermode' || :
    fi
}
# Warm the host before rotating process order. Keep the warm-up observations.
"$out/new" --padding > "$out/warmup.csv"
for n in 1 2 3 4 5 6 7 8; do
    if [ $((n%2)) = 1 ]; then order="old new"; else order="new old"; fi
    for label in $order; do
        echo "$n $label" >> "$out/host.txt"
        stamp >> "$out/host.txt"
        "$out/$label" --padding > "$out/$n-$label.csv"
        stamp >> "$out/host.txt"
    done
done
python3 -B benchmarks/packed/padding_summary.py "$out" 8 > "$out/summary.csv"
