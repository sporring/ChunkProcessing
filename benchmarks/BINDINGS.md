# CPU binding measurements · 19 December 2026

On the Apple M1, the pooled F# loop took **4–8% longer** than direct Rust across the two launches below. The private Python adapter took about 27% longer at 3³ and 1–3% longer at 11³. Each volume incurs 64 native calls. The smaller kernels leave less work per call to amortize descriptor construction. Test several output planes per call before settling on Python dispatch granularity.

## Per-volume medians in milliseconds

Each pair gives the [first launch](results/m1-bindings.csv) and [reverse-order repeat](results/m1-bindings-repeat.csv). The seeded 64 × 96 × 128 Float32 volume and signed, asymmetric weights match the [previous sweep](SWEEP.md). All 24 timed processes passed the Float64 reference check on their final result. Input, kernel and output hashes matched the previous Rust rows exactly.

| Kernel | Rust | F# via P/Invoke | NumPy via ctypes |
|---|---:|---:|---:|
| 3³ | 2.919 / 2.926 | 3.150 / 3.137 | 3.701 / 3.705 |
| 5³ | 12.885 / 13.082 | 13.602 / 13.614 | 13.862 / 13.988 |
| 7³ | 33.987 / 33.626 | 35.877 / 35.874 | 34.946 / 34.958 |
| 11³ | 126.307 / 125.743 | 135.973 / 135.865 | 130.185 / 127.493 |

## Scope and limitations

- [F#](bindings/Program.fs) uses the real StackProcessing 27da9d6 Chunk.fs pool with separate byte arrays for source and destination planes. Retain all rentals and build their managed descriptors before timing. Each call includes window selection, scoped pins, the native descriptor table, validation, computation and unpinning. The harness checks zero managed allocations on the calling thread during each of the seven post-warm-up loops. This excludes initial rentals, native allocations, GC handle storage and other threads.
- [Python](bindings/python_abi.py) uses a contiguous volume with resident NumPy planes and preallocated output. Each call includes selecting a window, validation, ctypes descriptor creation and invocation with the GIL held. Each language preserves the original pixel storage. No input window is repacked.
- [Rust](convolution.rs) uses separate input planes and a contiguous destination. The two foreign hosts load the same Rust release library. Differences include host layout, code generation, runtime and call overhead. These timings do not isolate pinning, model a full StackProcessing pipeline or predict PyO3 performance. Peak RSS includes each runtime and its resident data. No I/O inside timing.
- Same [machine and tools](RESULTS.md#provenance-and-next-checks), release builds, single caller. One process per row and launch. First call, sum of calls two and three, then median and range over calls four through ten. No client installation changes.

## First launch

| ZYX · kernel · case | Backend | First ms | Warm-up ms | Median ms | Range ms | Mvox/s | Peak MiB | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 64×96×128 · 3³ · convolve | ChunkProcessing | 3.26 | 5.85 | 2.919 | 2.91–2.95 | 269.5 | 7.58 | 0.043 |
| 64×96×128 · 3³ · convolve | F# / P/Invoke | 4.96 | 6.31 | 3.150 | 3.13–3.37 | 249.7 | 54.11 | 0.123 |
| 64×96×128 · 3³ · convolve | NumPy / ctypes | 4.25 | 7.47 | 3.701 | 3.69–3.79 | 212.5 | 42.31 | 0.283 |
| 64×96×128 · 5³ · convolve | ChunkProcessing | 13.20 | 25.69 | 12.885 | 12.81–13.25 | 61.0 | 7.58 | 0.140 |
| 64×96×128 · 5³ · convolve | F# / P/Invoke | 15.39 | 27.39 | 13.602 | 13.57–13.61 | 57.8 | 54.08 | 0.225 |
| 64×96×128 · 5³ · convolve | NumPy / ctypes | 14.84 | 27.86 | 13.862 | 13.81–13.95 | 56.7 | 42.25 | 0.383 |
| 64×96×128 · 7³ · convolve | ChunkProcessing | 35.26 | 67.93 | 33.987 | 33.84–35.01 | 23.1 | 7.58 | 0.359 |
| 64×96×128 · 7³ · convolve | F# / P/Invoke | 37.82 | 71.59 | 35.877 | 35.79–36.54 | 21.9 | 54.19 | 0.453 |
| 64×96×128 · 7³ · convolve | NumPy / ctypes | 36.19 | 70.03 | 34.946 | 34.84–35.91 | 22.5 | 42.44 | 0.597 |
| 64×96×128 · 11³ · convolve | ChunkProcessing | 128.02 | 251.34 | 126.307 | 125.79–127.10 | 6.2 | 7.59 | 1.280 |
| 64×96×128 · 11³ · convolve | F# / P/Invoke | 138.63 | 272.50 | 135.973 | 135.58–136.99 | 5.8 | 54.31 | 1.455 |
| 64×96×128 · 11³ · convolve | NumPy / ctypes | 132.67 | 257.36 | 130.185 | 127.48–161.96 | 6.0 | 42.42 | 1.574 |

## Reproduction

Follow the [binding setup](../bindings/README.md#reproduce) for the temporary output directory and CHUNKPROCESSING_LIB. Run from the repository root.

```sh
cargo build --manifest-path benchmarks/Cargo.toml --release --locked --target-dir "$out/rust"
dotnet build benchmarks/bindings/Bindings.fsproj -c Release --artifacts-path "$out/dotnet" -p:NativeLib="$CHUNKPROCESSING_LIB"
python -B benchmarks/sweep.py "$out" --backends rust dotnet-abi python-abi > "$out/abi.csv"
python -B benchmarks/sweep.py "$out" --backends python-abi dotnet-abi rust > "$out/abi-repeat.csv"
python -B benchmarks/summarize.py "$out/abi.csv" "$out/abi-repeat.csv"
```
