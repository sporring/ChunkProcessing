#!/bin/sh
set -eu
l=benchmarks/layout
b=$l/build/ac-repeat
mkdir -p "$b"
test "$(git rev-parse 'v0.1.0^{}')" = a2dbb1c6d888d6dc5ef4b95ac967d90e5d98e9f7
git diff --exit-code v0.1.0 -- crates/chunkprocessing "$l/layout.rs" "$l/residency.rs" "$l/rss.py"
rustc --edition=2021 -C opt-level=3 --crate-name chunkprocessing --crate-type rlib crates/chunkprocessing/src/lib.rs -o "$b/libchunkprocessing.rlib"
for target in layout residency; do
  rustc --edition=2021 -C opt-level=3 --extern "chunkprocessing=$b/libchunkprocessing.rlib" "$l/$target.rs" -o "$b/$target"
done
