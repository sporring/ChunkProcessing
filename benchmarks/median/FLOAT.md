# Exact Float32 cubic medians on borrowed planes

See the [experiment plan](FLOAT_TRIAL.md), [numerical contract](../../spec/operations/median.md#float32-sliding-selection)
and [production kernel](../../crates/chunkprocessing/src/median/float.rs).
Use the [manuscript runner](../layout/study/README.md) for a current
comparison with the historical `4811834` control. The [original study](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/median/FLOAT.md)
records the measurements for the commands below.

## Reproduce

Apple M1, macOS arm64, rustc 1.100.1, optimization level 3, default CPU.
Use Python with NumPy and tifffile for [input generation](float_inputs.py)
(2.5.5 and 2026.12.12 here). It follows StackProcessing
`benchmarks/tools/generate_tiff_stack.py` with `(3x + 5y + 11z) % 256`.
Read the two TIFF examples locally. No example pixels are distributed.
Run from the root with a local copy of the baseline commit. Both rlibs
use the same settings with optional features off.

```sh
d=benchmarks/median
work=$(mktemp -d)
python -B "$d/float_inputs.py" "$work"
cargo test --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-median-f32
git archive 4811834 crates/chunkprocessing/src | tar -xf - -C "$work"
rustc --edition=2021 -C opt-level=3 --crate-name baseline --crate-type rlib \
    "$work/crates/chunkprocessing/src/lib.rs" -o "$work/libbaseline.rlib"
rustc --edition=2021 -C opt-level=3 --crate-name chunkprocessing --crate-type rlib \
    crates/chunkprocessing/src/lib.rs -o "$work/libchunkprocessing.rlib"
rustc --edition=2021 -C opt-level=3 --cfg cp_baseline \
    --extern baseline="$work/libbaseline.rlib" \
    --extern chunkprocessing="$work/libchunkprocessing.rlib" \
    "$d/float.rs" -o "$work/compare"
"$work/compare" "$work" 128 > "$work/small.csv"
"$work/compare" "$work" 1024 Baseline Library > "$work/large.csv"
python -B "$d/float_summary.py" "$work/small.csv" "$work/large.csv"
```

For a current-only trial use `cargo run --manifest-path benchmarks/Cargo.toml
--release --locked --bin cp-median-f32 -- "$work" 128`. The explicit NEON
trial is compiled only on AArch64 targets with NEON. Other candidates and
production stay portable.
