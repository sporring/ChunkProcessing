#!/bin/sh
# Run from the repository root. Supply a fresh output directory.
set -eu
out=${1:-target/packed-runs}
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
    if command -v system_profiler >/dev/null; then
        system_profiler SPHardwareDataType | grep -E 'Chip:|Memory:|Model Name:' || :
    fi
} >"$out/host.txt"
for n in 1 2 3 4 5; do
    echo "Launch $n"
    stamp >>"$out/host.txt"
    benchmarks/target/release/cp-packed >"$out/$n.csv"
    stamp >>"$out/host.txt"
done
python3 -B benchmarks/packed/summary.py "$out" >"$out/summary.csv"
case $(uname -s) in
    Darwin|Linux) python3 -B benchmarks/packed/rss.py >"$out/rss.csv" ;;
esac
