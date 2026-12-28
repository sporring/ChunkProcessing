# FFT throughput and live memory

See the [internal FFT implementation on M1](m1/integrated.md) for the
current development build and the [traversal and SIMD experiments](m1/phases.md)
for the earlier prototype.
See also the [M1 dense FFT and SciPy controls](m1/README.md) for a separate
comparison of axis costs and fixed-width transfers.

Apple M1, macOS arm64, one worker, release builds, 21 December 2026.
Rust 1.100.1, RustFFT 6.4.1, RealFFT 3.5.1, .NET 10, Python 3.12,
NumPy 2.5.5 and local single-precision FFTW 3.3.11. Dimensions below
are **X × Y × Z**. Each case transforms the entire depth once. All
measurements use Float32 input, packed Complex64 output and a
normalized consuming inverse. See the [contract](../../spec/operations/fft-plans.md).

## Large volumes with independent .NET planes

**Start with direct writes into the final spectral planes.** The 512³
case saved about 516 MiB of peak resident memory. Timing varied across
runs. The median cost of using separate planes was about 2% forward and
1% inverse at 512³. At 256³ the direct path was faster in both directions.

| Size | Layout | First forward / inverse (ms) | Warm forward / inverse (ms) | Peak RSS (MiB) |
|---|---|---:|---:|---:|
| 256³ | Direct planes | 77.9 / 71.1 | 66.7 / 69.1 | 110.0 |
| 256³ | Extra contiguous batch | 90.9 / 79.4 | 74.1 / 75.3 | 174.6 |
| 512³ | Direct planes | 678.7 / 602.6 | 581.5 / 635.1 | 563.9 |
| 512³ | Extra contiguous batch | 706.6 / 708.5 | 570.0 / 630.0 | 1079.7 |

[Raw measurements](memory.csv). Three fresh processes per case, reversing
layout order for the middle run. First times and peak RSS are medians
over processes. Warm times are medians of nine calls after excluding
each process's first call. For instance, direct 512³ forward ranged
from 544 to 895 ms warm. Small differences need more measurements.

Both paths reuse one real plane. Direct XY writes into the final buffers
and Z transforms those buffers in place. The control uses the same Rust
kernels with a separate dense batch and a copy to or from the final planes.
It models staging costs. Neither route runs StackProcessing, FFTW or disk I/O.
Times include .NET dispatch, pinning and staging copies. They exclude
planning, input synthesis and the full round-trip check. Process high-water
RSS includes the runtime and all buffers. Pool reservations and the native
allocator's internal capacity were not measured separately.

At 512³ the packed result alone is 514 MiB. The direct path also needs
one 1 MiB real plane, 38 KiB reusable numerical scratch and a 16 KiB
descriptor and pin table. The control adds a 514 MiB batch and uses no
plane table. Both recorded zero managed allocation bytes on the calling
thread after warm-up. The [native allocation test](../../crates/chunkprocessing/tests/window_allocations.rs)
checks separate execution cases. Planning allocates.

For volumes exceeding RAM, stream XY to host storage, then process tiles
of complete Z columns. Each tile covers the entire logical depth. The
resident plane benchmark only streams the real side. It retains all
spectral planes. Verify the storage path in the consumer before switching
defaults.

## Forward and inverse execution

Each cell gives **forward / inverse** median milliseconds over five warm
calls following one first call. Planning, first calls and all samples are
in [Rust CSV](rust.csv), [.NET CSV](dotnet.csv) and [Python CSV](python.csv).
Each runner measures its own process. Compare columns from the same
runner. Differences across processes include load and thermal effects.

| XYZ | Previous Rust dense | New Rust dense | New Rust separate planes | Python binding dense | FFTW Estimate dense |
|---|---:|---:|---:|---:|---:|
| 97 × 65 × 7 | 3.43 / 3.51 | 0.66 / 0.66 | 0.66 / 0.66 | 0.69 / 0.70 | 0.72 / 0.71 |
| 128 × 96 × 32 | 11.03 / 11.81 | 1.36 / 1.34 | 1.41 / 1.46 | 1.44 / 1.37 | 1.08 / 1.07 |
| 128³ | 27.73 / 32.34 | 7.31 / 7.65 | 8.27 / 8.45 | 7.96 / 8.16 | 9.58 / 9.82 |
| 512 × 512 × 32 | 117.08 / 136.97 | 29.68 / 28.90 | 28.35 / 31.64 | 29.58 / 30.42 | 34.50 / 35.67 |
| 256³ | 246.52 / 284.53 | 72.51 / 71.57 | 75.08 / 77.69 | 76.71 / 73.18 | 131.02 / 130.39 |

Rust rotates execution order and compares spectra with the earlier
`fft::FftPlan` using wider internal arithmetic. Python alternates
with FFTW Estimate using the same preallocated arrays. FFTW runs a dense
3D plan and includes a NumPy scaling pass for its inverse. Each spectrum
is checked against NumPy outside timing. At 128 × 96 × 32 FFTW wins.
The results cannot predict performance of StackProcessing's separate
FFTW XY and Z plans. No FFTW library is distributed.

The .NET driver times one XY call per plane followed by one Z call over
the independent planes. Here are the warm medians per stage in ms.

| XYZ | XY | Z | Inverse Z | Inverse XY |
|---|---:|---:|---:|---:|
| 97 × 65 × 7 | 0.65 | 0.04 | 0.03 | 0.70 |
| 128 × 96 × 32 | 1.33 | 0.35 | 0.33 | 1.24 |
| 128³ | 5.41 | 2.79 | 2.89 | 5.31 |
| 512 × 512 × 32 | 21.36 | 7.33 | 7.38 | 23.65 |
| 256³ | 39.87 | 23.63 | 23.92 | 42.43 |

This driver checks each spectrum against a separate dense XYZ call.
All runners verify every restored sample using relative L2 below 2e−5.
Independent direct DFT, phase and normalization checks are in
[the Python suite](../../bindings/python/test_fft.py).

## Reproduce

From the repository root, use the [matching build](../../docs/API.md#build-from-source).
Set `PYTHONPATH` and `CHUNKPROCESSING_LIB` as shown there. The Python
comparison additionally needs a local FFTW shared library. Replace its
path as needed. The peak RSS runner uses Unix wait4 on macOS and Linux.

```sh
cargo run --locked --release --manifest-path benchmarks/Cargo.toml --features fft --bin cp-fft
python -B benchmarks/fft/dense.py /opt/homebrew/lib/libfftw3f.dylib
out=$(mktemp -d)
dotnet build benchmarks/fft/Planes.csproj -c Release --artifacts-path "$out"
dir="$out/bin/Planes/release"
cp "$CHUNKPROCESSING_LIB" "$dir/"
dotnet "$dir/Planes.dll"
python -B benchmarks/fft/memory.py "$dir/Planes.dll" 256 512
python -B benchmarks/fft/memory.py --reverse "$dir/Planes.dll" 256 512
python -B benchmarks/fft/memory.py "$dir/Planes.dll" 256 512
```

The `run` field in memory.csv identifies these last three invocations.
For timing alone, use `dotnet "$dir/Planes.dll" planes 512` or
`dotnet "$dir/Planes.dll" batch 512`. Allow at least 1.1 GiB free for
the 512³ batch trial plus system headroom. The comparisons are opt-in
and independent of routine tests.
