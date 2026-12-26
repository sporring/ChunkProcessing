#!/bin/sh
set -eu
out=${1:-target/packed-pipeline}
mkdir -p "$(dirname "$out")"
mkdir "$out"
cargo build --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-packed
stamp() {
    date -u '+%Y-%m-%dT%H:%M:%SZ'
    if command -v pmset >/dev/null; then
        pmset -g batt | head -1
        pmset -g custom | grep -E '^AC Power|^Battery Power|lowpowermode' || :
    fi
}
{
    git rev-parse HEAD
    rustc -Vv
    uname -msr
    echo "RUSTFLAGS=${RUSTFLAGS:-}"
} >"$out/host.txt"
for n in 1 2 3 4 5; do
    stamp >>"$out/host.txt"
    benchmarks/target/release/cp-packed --pipeline >"$out/$n.csv"
    stamp >>"$out/host.txt"
done
python3 -B benchmarks/packed/pipeline_summary.py "$out" >"$out/summary.csv"
