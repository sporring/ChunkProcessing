#!/bin/sh
set -eu
dir=benchmarks/layout/release
out=benchmarks/layout/build/release
cargo build --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-bench --target-dir "$out/rust"
lib=$(find "$out/rust/release" -name 'libchunkprocessing-*.rlib')
test -f "$lib"
rustc --edition=2021 -C opt-level=3 --extern "chunkprocessing=$lib" "$dir/sweep.rs" -o "$out/sweep"
