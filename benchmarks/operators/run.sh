#!/bin/sh
# Run from the repository root. Supply both shared libraries to time the ABI too.
set -eu
out=target/operators
here=benchmarks/operators
mkdir -p "$out/original"
git archive 262d89c crates/chunkprocessing/src > "$out/source.tar"
tar -xf "$out/source.tar" -C "$out/original"
python3 -B benchmarks/rustc_deps.py "$out/deps.args"
rustc -O --edition=2021 --emit=asm,link --crate-name baseline --crate-type rlib \
    "$out/original/crates/chunkprocessing/src/lib.rs" --out-dir "$out"
rustc "@$out/deps.args" -O --edition=2021 --emit=asm,link --crate-name chunkprocessing --crate-type rlib \
    crates/chunkprocessing/src/lib.rs --out-dir "$out"
rustc "@$out/deps.args" -O --edition=2021 --emit=asm --crate-type lib --extern chunkprocessing="$out/libchunkprocessing.rlib" \
    "$here/probe.rs" -o "$out/probe.s"
if grep -Eq '^[[:space:]]*(bl|callq?|jmpq?)[[:space:]].*SaturatingFrom.*saturated' "$out/probe.s"; then
    echo "Inspect out-of-line scalar conversion calls in $out/probe.s" >&2
    exit 1
fi
rustc "@$out/deps.args" -O --edition=2021 "$here/run.rs" --extern baseline="$out/libbaseline.rlib" \
    --extern chunkprocessing="$out/libchunkprocessing.rlib" -o "$out/run"

series() {
    label=$1
    shift
    for i in 1 2 3 4 5; do
        "$@" > "$out/$label-$i.csv"
        awk -v n="$i" 'NR==1 {if(n==1) print "launch," $0; next} {print n "," $0}' "$out/$label-$i.csv"
    done > "$out/$label.csv"
}

series kernels "$out/run"
python3 -B "$here/summary.py" "$out/kernels.csv"
if [ "$#" -eq 2 ]; then
    series native "${PYTHON:-python3}" -B "$here/native_casts.py" "$1" "$2"
    python3 -B "$here/summary.py" "$out/native.csv" --native
fi

rustc "@$out/deps.args" -O --edition=2021 "$here/packed.rs" --extern chunkprocessing="$out/libchunkprocessing.rlib" -o "$out/packed"
series packed "$out/packed"
python3 -B "$here/summary.py" "$out/packed.csv" --packed
