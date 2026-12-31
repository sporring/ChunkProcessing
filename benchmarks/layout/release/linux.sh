#!/bin/sh
# Run from repository root in a clone with full history on native x86-64.
set -eu
test "$(uname -sm)" = "Linux x86_64" || { echo "Requires x86-64 Linux" >&2; exit 1; }
driver=$PWD/benchmarks/layout
mkdir -p "$driver/build"
work=$(mktemp -d "$driver/build/linux.XXXXXX")
echo "Replication output $work"
mkdir "$work/base" "$work/patched" "$work/release"
old=d5d67cd06e25b79c24bdf5e7c81af786ea03e778
new=a2dbb1c6d888d6dc5ef4b95ac967d90e5d98e9f7
# These controls compile historical libraries. Use the drivers shipped
# with the replication study so current Rust API changes do not affect it.
study=350cdab118a07244bed23b8753c91e36166a6d2d
for src in owners controls parity layout; do
    git show "$study:benchmarks/layout/$src.rs" > "$work/$src.rs"
done
{ uname -smr; lscpu; rustc -Vv; rustc --print cfg; git rev-parse HEAD; echo "$old $new $study"; sha256sum "$driver"/owners.patch; } > "$work/host.txt"
for v in base patched release; do
    rev=$old
    if [ "$v" = release ]; then rev=$new; fi
    git archive "$rev" crates/chunkprocessing/src | tar -xf - -C "$work/$v"
    if [ "$v" = patched ]; then patch -d "$work/patched" -p1 < "$driver/owners.patch"; fi
    rustc --edition=2021 -C opt-level=3 --crate-name chunkprocessing --crate-type rlib \
      "$work/$v/crates/chunkprocessing/src/lib.rs" -o "$work/lib$v.rlib"
    for src in owners controls parity; do
        if [ "$v" = base ] && [ "$src" != owners ]; then continue; fi
        rustc --edition=2021 -C opt-level=3 --extern "chunkprocessing=$work/lib$v.rlib" \
          "$work/$src.rs" -o "$work/$src-$v"
    done
done
rustc --edition=2021 -C opt-level=3 --extern "chunkprocessing=$work/librelease.rlib" \
  "$work/layout.rs" -o "$work/layout"
cd "$work"
./parity-patched > patched.raw
./parity-release > release.raw
cmp patched.raw release.raw
sha256sum patched.raw release.raw > parity.sha256
python3 -B "$driver/release/replicate.py"
for name in owners traversal retention; do
    python3 -B "$driver/compare.py" "$name.csv" > "$name.txt"
done
