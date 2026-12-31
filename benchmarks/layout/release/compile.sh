#!/bin/sh
set -eu
dir=benchmarks/layout/release
out=benchmarks/layout/build/release
mkdir -p "$out"
cargo build --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-bench --target-dir "$out/rust" --message-format=json-render-diagnostics > "$out/build.jsonl"
python3 -B benchmarks/rustc_deps.py "$out/deps.args" "$out/build.jsonl"
lib=$(find "$out/rust/release" -name 'libchunkprocessing-*.rlib')
test -f "$lib"
rustc "@$out/deps.args" --edition=2021 -C opt-level=3 --extern "chunkprocessing=$lib" "$dir/sweep.rs" -o "$out/sweep"
