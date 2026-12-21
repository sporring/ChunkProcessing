# Integer median through the .NET plane interface

A single caller filtered **one 1024 × 1024 center plane** at Z = 3
through `Native.MedianPlaneInto`. All six UInt8 and UInt16 cases improved
on both distributions. The improvement depends on input values and kernel
size. Use these results for kernel selection. The LMIP 1024³ TIFF pipelines
include scheduling and storage costs that this measurement excludes.

[Raw data](m1/production.csv) · [F# driver](production.fsx) ·
[MATLAB output check](check_volume.py) · [Workspace contract](../../spec/operations/median.md#preferred-integer-workspace)

## Apple M1 results

Times in ms per plane. Baseline is the warm median for the previous selection
kernel at `e64ea29`. The next three times are the first measured call,
second call and warm median for the new build. Each warm median uses five
calls. Speedup divides unrounded warm medians. Throughput is millions of
output voxels per second for the new build.

| Input | Unsigned bits | Side | Baseline | First | Second | Warm | Gain | Mvox/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LMIP ramp | 8 | 3 | 40.75 | 29.44 | 21.92 | 21.22 | 1.92× | 49.4 |
| LMIP ramp | 8 | 5 | 217.73 | 20.21 | 20.35 | 20.12 | 10.82× | 52.1 |
| LMIP ramp | 8 | 7 | 499.95 | 22.91 | 23.42 | 22.75 | 21.98× | 46.1 |
| LMIP ramp | 16 | 3 | 42.87 | 23.52 | 21.83 | 22.10 | 1.94× | 47.4 |
| LMIP ramp | 16 | 5 | 219.80 | 53.69 | 53.22 | 53.13 | 4.14× | 19.7 |
| LMIP ramp | 16 | 7 | 505.48 | 104.25 | 104.18 | 104.27 | 4.85× | 10.1 |
| Full-range random | 8 | 3 | 132.72 | 22.82 | 21.14 | 21.09 | 6.29× | 49.7 |
| Full-range random | 8 | 5 | 295.57 | 36.01 | 36.40 | 35.85 | 8.24× | 29.2 |
| Full-range random | 8 | 7 | 585.41 | 36.66 | 37.50 | 36.71 | 15.95× | 28.6 |
| Full-range random | 16 | 3 | 137.07 | 22.40 | 21.80 | 22.11 | 6.20× | 47.4 |
| Full-range random | 16 | 5 | 298.72 | 104.24 | 103.74 | 103.94 | 2.87× | 10.1 |
| Full-range random | 16 | 7 | 587.83 | 139.32 | 138.93 | 138.89 | 4.23× | 7.5 |

macOS arm64, rustc 1.100.1 generic release, .NET SDK 10.0.203. Separate
processes, baseline first. The baseline makes one additional untimed call
to save the reference. The first call of each case may include JIT costs.
Inputs are the [wide_ramp and wide fixtures](README.md#measurement-protocol).
The UInt16 ramp has only 256 levels. Uniform random includes the full range.
The call includes validation, pinning, zero exterior, all histogram resets
and unpinning. Planning, pool rentals, I/O, poisoning and comparisons are
outside the timer. The caller supplies exactly K independent XY planes
and one output. No padding or halo image is constructed in the kernel.

Each of the 168 timed calls had to overwrite the bitwise complement of the
reference, equal the entire reference and preserve the source planes.
In a separate check, Python using preferred workspace matched all 48 saved
MATLAB `medfilt3` results for both borders, including the tomography sample,
correlated noise, ramp and full-range noise. See the [earlier trials](README.md)
for those inputs, matched padding and MATLAB version. The Rust suite uses a
full-sort oracle independently of both external implementations.

## Per-worker cost

- 3³ keeps the minimum 27 source elements. The network uses 512 bytes
  of local wire storage before compiler optimizations. The production
  arm64 library contains packed `umin` and `umax` instructions on 16 bytes
  or eight halfwords in the corresponding network functions (checked with
  `otool -tvV`). Vectorization and speed on other targets remain unverified.
- UInt8 5³ and 7³ use 16 KiB, including the X halo in 64 column histograms.
  Borrow consecutive interior runs to avoid per-sample border checks.
- UInt16 5³ uses 64 KiB with two fine counters per word. At 7³ the same
  bins need 128 KiB to hold up to 343 equal votes. Both use a separate
  256-entry UInt16 coarse table.
- The rolling total or coarse table adds 512 bytes on the stack, plus
  fixed metadata and compiler temporaries. No retained state between planes.
  A 7³ call borrows 7 MiB of UInt8 input or 14 MiB of UInt16 input and
  writes 1 or 2 MiB. Actual pool capacity and concurrent workers count
  separately. No production process RSS estimate was inferred from the
  driver, which also holds verification data.
- All warm calls measured zero managed allocation on the executing thread.
  Three first measurements included 64, 64 and 7,536 bytes respectively.
  The Rust [allocation test](../../crates/chunkprocessing/tests/window_allocations.rs)
  checks all six kernels independently for zero heap allocations.

## Reproduce

From the repository root on macOS with .NET 10, NumPy, tifffile and the
read-only qim3d example available. Use the platform library filename on
Linux or Windows. Keep both assembly and native library paired by revision.

```sh
work=$(mktemp -d)
mkdir "$work/base"
git archive e64ea29 Cargo.toml Cargo.lock crates bindings/dotnet | tar -xf - -C "$work/base"
python -B benchmarks/median/inputs.py "$work"
for variant in base current; do
    src="$work/base"
    if [ "$variant" = current ]; then src=.; fi
    out="$work/$variant-build"
    cargo build --manifest-path "$src/Cargo.toml" --target-dir "$out/native" --locked --release -p chunkprocessing-ffi
    dotnet build "$src/bindings/dotnet/ChunkProcessing.csproj" -c Release --artifacts-path "$out"
    cp "$out/native/release/libchunkprocessing_ffi.dylib" "$out/bin/ChunkProcessing/release/"
done
dotnet fsi --define:BASELINE --reference:"$work/base-build/bin/ChunkProcessing/release/ChunkProcessing.dll" --exec benchmarks/median/production.fsx "$work" > "$work/base.csv"
dotnet fsi --reference:"$work/current-build/bin/ChunkProcessing/release/ChunkProcessing.dll" --exec benchmarks/median/production.fsx "$work" > "$work/current.csv"
(cat "$work/base.csv"; tail -n +2 "$work/current.csv") > "$work/production.csv"
```

Optionally run the complete matched-volume check.

```sh
matlab -singleCompThread -batch "addpath('benchmarks/median'); matched('$work')"
CHUNKPROCESSING_LIB="$work/current-build/native/release/libchunkprocessing_ffi.dylib" PYTHONPATH=bindings/python python -B benchmarks/median/check_volume.py "$work"
```
