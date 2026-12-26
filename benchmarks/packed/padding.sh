#!/bin/sh
# Build the baseline and candidate with the same benchmark driver.
set -eu
out=${1:-target/packed-padding}
mkdir -p "$(dirname "$out")"
mkdir "$out"
root="$out/source"
mkdir "$root"
base=ceaf0e281800fd9646f4274a9c939696c43a5f53
git archive "$base" crates/chunkprocessing | tar -xf - -C "$root"
mkdir -p "$root/benchmarks/packed" "$root/tests/support"
cp benchmarks/Cargo.* "$root/benchmarks/"
cp benchmarks/packed/*.rs "$root/benchmarks/packed/"
cp tests/support/allocations.rs "$root/tests/support/"
{
    echo "Baseline $base"
    echo "Candidate changes to binary.rs and binary_morphology.rs relative to $base"
    git hash-object crates/chunkprocessing/src/binary.rs crates/chunkprocessing/src/binary_morphology.rs
    rustc -Vv
    uname -msr
    echo "RUSTFLAGS=${RUSTFLAGS:-}"
} > "$out/host.txt"
for label in old new; do
    if [ "$label" = new ]; then
        cp crates/chunkprocessing/src/binary.rs crates/chunkprocessing/src/binary_morphology.rs "$root/crates/chunkprocessing/src/"
    fi
    cargo build --manifest-path "$root/benchmarks/Cargo.toml" --locked --release --bin cp-packed --target-dir "$out/build"
    cp "$out/build/release/cp-packed" "$out/$label"
done
stamp() {
    date -u '+%Y-%m-%dT%H:%M:%SZ'
    if command -v pmset >/dev/null; then
        pmset -g batt | head -1
        pmset -g custom | grep -E '^AC Power|^Battery Power|lowpowermode' || :
    fi
}
for n in 1 2 3 4 5; do
    if [ $((n%2)) = 1 ]; then order="old new"; else order="new old"; fi
    for label in $order; do
        echo "$n $label" >> "$out/host.txt"
        stamp >> "$out/host.txt"
        "$out/$label" --padding > "$out/$n-$label.csv"
        stamp >> "$out/host.txt"
    done
done
python3 -B benchmarks/packed/padding_summary.py "$out" > "$out/summary.csv"
