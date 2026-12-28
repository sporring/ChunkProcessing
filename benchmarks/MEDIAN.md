# Cubic median on borrowed planes

See the [Float32 sliding median](median/FLOAT.md) and [production integer median measurements](median/PRODUCTION.md) for
the current fast paths. The original selection results below predate them.
See also the [integer network and rolling histogram trials](median/README.md)
for matched MATLAB comparisons and bounded per-plane workspace experiments.

On Apple M1, the [Rust median](../spec/operations/median.md) through .NET was **1.84–4.19× faster** than StackProcessing's native C++ on full-range random UInt16 input. Each output uses one true cubic neighborhood with zero exterior. The two routes matched at every output voxel. These single-worker timings include pinning. End-to-end StackProcessing scheduling, pooling and file throughput remain unmeasured.

## Rolling input through .NET

[Runner](median/Program.cs) · [Raw timings and buffer sizes](results/m1-median.csv)

Milliseconds per volume, **first measured / median of the next five**. The first call can include JIT costs. Each volume is 64 × 96 in YX. D is the number of XY planes. The ratio divides the two warm medians.

| Type and distribution | D | Cube | StackProcessing C++ | Rust | Speedup |
|---|---:|---:|---:|---:|---:|
| UInt16 random | 16 | 3³ | 40.21 / 39.14 | 23.64 / 21.23 | 1.84× |
| UInt16 random | 16 | 5³ | 154.09 / 153.30 | 48.95 / 46.96 | 3.26× |
| UInt16 random | 16 | 7³ | 380.88 / 377.45 | 95.24 / 90.04 | 4.19× |
| UInt16 eight levels | 16 | 3³ | 38.59 / 38.99 | 20.22 / 20.34 | 1.92× |
| UInt16 eight levels | 16 | 5³ | 138.46 / 137.88 | 34.45 / 34.27 | 4.02× |
| UInt16 eight levels | 16 | 7³ | 333.95 / 334.60 | 71.09 / 71.44 | 4.68× |
| UInt8 random | 16 | 3³ | 38.66 / 39.07 | 21.76 / 20.47 | 1.91× |
| Int32 random | 16 | 3³ | 40.26 / 39.15 | 22.57 / 20.91 | 1.87× |
| Float32 finite random | 16 | 3³ | 48.07 / 48.31 | 24.17 / 23.03 | 2.10× |
| UInt16 random | 67 | 3³ | 169.06 / 167.17 | 90.46 / 89.10 | 1.88× |

The driver rotates independently allocated input planes through a ring, generates each source plane once per trial and alternates route order each trial. Both routes run the same required-region query, build the same clipped window, pin its inputs, write one caller-owned output and release the pins. C++ calls the original sp_median_*_nth_slab symbols with output count one and a center relative to that window. Rust calls Native.MedianPlaneInto. C++ allocates its selection vector per call. Rust reuses caller scratch across calls. Generation, checking, initial rental, library loading and the first sizing query are outside timing. The production F# stage also manages queues and can supply explicit zero planes at physical boundaries. These timings isolate the two calls under the same clipped input policy.

The harness retains two outputs for direct comparison. One route needs min(D,2r+1) input planes and one output. For UInt16, 3³ at D = 16 and D = 67 both used 36,864 input bytes, 12,288 bytes per output and 54 scratch bytes. At 7³ the input ring used 86,016 bytes and scratch used 686 bytes. Input pin counts in the CSV sum the window lengths over each trial. These figures exclude stack descriptors, pin handles and runtime overhead. The calling thread allocated zero managed bytes in every warm trial. This counter does not measure native allocations or process RSS.

The [separate F# check](../reference/README.md#cubic-median) covers actual public stages and pooled inputs. The timing driver also checks four types on two additional shapes at radii 0, 1, 2, 3 and 6 without timing. For the 1×2×1 case it checks the original zero-extended cube separately from the new one-dimensional median. Float32 comparisons require equal finite numeric values. Only the Rust contract defines total order for NaNs.

## Rust layout cost

[Runner](median/windows.rs) · [First run](results/m1-median-windows.csv) · [Repeat](results/m1-median-windows-repeat.csv)

Each case is one UInt16 volume call on 16 × 64 × 96 samples. Compare one dense buffer and a list of 16 separately allocated planes with identical contents. Both use the same output layout and reuse one scratch cube. Check every output against an independent full sort outside timing. This small, resident test keeps both inputs and an oracle. Use the rolling experiment above for streaming memory.

| Input | Cube | Dense first / warm ms | Slabs first / warm ms | Warm slabs / dense | Repeat warm slabs / dense |
|---|---:|---:|---:|---:|---:|
| Random | 3³ | 23.19 / 20.53 | 23.27 / 23.16 | 1.128 | 1.002 |
| Random | 5³ | 45.41 / 45.21 | 46.39 / 45.60 | 1.009 | 1.003 |
| Random | 7³ | 88.54 / 88.24 | 89.16 / 89.04 | 1.009 | 1.014 |
| Eight levels | 3³ | 19.66 / 19.58 | 19.68 / 19.68 | 1.005 | 0.987 |
| Eight levels | 5³ | 33.96 / 33.71 | 34.13 / 34.06 | 1.010 | 1.016 |
| Eight levels | 7³ | 71.47 / 71.22 | 71.20 / 71.23 | 1.000 | 1.013 |

The first 3³ random run had a 12.8% slab penalty. The repeat had 0.2%. Retain both measurements and avoid a universal timing threshold. The [kernel](../crates/chunkprocessing/src/filters/median/mod.rs) resolves up to 121 source row spans once per output row and copies short contiguous runs into selection scratch. An X-fragmented footprint or more than 121 contributing rows uses a general gather. The results here cover the cached row path. Test different radii, layouts and hardware before expanding the specialization.

## Reproduce

Apple M1, macOS 26.7.4 arm64, rustc 1.100.1 release with default CPU target, .NET SDK 10.0.203 with tiered compilation disabled. StackProcessing cfdd1b93 checkout with local integration edits and the release library identified in [the axis study](AXIS.md#method-and-memory). The supplied notes/median-comparison.zip inspired the UInt16 inputs and trial order. Its AMD EPYC results concern a separate Rust prototype. The archived lowlevel.cpp checksum matches the local source. Neither runner bundles C++ source.

From the repository root, run only the Rust layout comparison with a fresh output directory.

```sh
out=$(mktemp -d)
cargo run --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-median \
  --target-dir "$out/bench" > "$out/median-windows.csv"
```

For a native refresh, follow the [local binding setup](../bindings/README.md#reproduce) for `out` and `CHUNKPROCESSING_LIB`. Point `LOWLEVEL` to an existing native library, with its dependencies available to the loader.

```sh
export LOWLEVEL="$tests/liblowlevel.dylib"  # macOS example
dotnet build benchmarks/median/MedianBench.csproj -c Release --artifacts-path "$out/median-net"
bench="$out/median-net/bin/MedianBench/release"
cp "$CHUNKPROCESSING_LIB" "$bench/"
DOTNET_TieredCompilation=0 dotnet "$bench/MedianBench.dll" > "$out/median.csv"
```

## Boundary default

The standalone median uses zero exterior. On the local Apple M1 it was faster than half-sample reflection on all six random UInt16 volumes below. Both modes use exactly the same caller-owned sample scratch and the same bounded row table. Zero extension appends zero votes in the selection buffer. Reflection visits mapped samples at the physical edges. Both borrow real neighbors at internal seams. Neither needs a padded image.

One worker, Rust 1.100.1 release, native calls through the Python adapter. The table gives milliseconds per volume as first call / median of eight calls after two warm-ups. Reuse the same input, destination and scratch. Alternate the order of the two modes at each iteration, starting with zero. The first call can include cold-start overhead. Generate the volumes in the order shown with NumPy `default_rng(42).integers(0, 65536, shape, dtype="u2")`. Verify every output against the corresponding SciPy median outside timing, using side 1 on singleton axes and side 2r+1 on other axes. These are different edge results, so applications requiring reflection should select it explicitly.

| Shape ZYX | Radius | Scratch bytes per call | Zero | Reflect |
|---|---:|---:|---:|---:|
| 1 × 64 × 64 | 1 | 18 | 1.155 / 0.392 | 0.468 / 0.407 |
| 3 × 64 × 64 | 1 | 54 | 2.491 / 2.440 | 4.638 / 4.627 |
| 31 × 65 × 97 | 1 | 54 | 42.595 / 41.587 | 47.084 / 46.983 |
| 64 × 96 × 128 | 1 | 54 | 167.932 / 167.760 | 183.283 / 182.988 |
| 7 × 32 × 63 | 2 | 250 | 7.404 / 6.392 | 12.316 / 12.319 |
| 31 × 65 × 97 | 2 | 250 | 91.884 / 90.420 | 119.434 / 119.876 |

The [standalone Python binding](../bindings/python/chunkprocessing.py) now defaults to `mode="zero"`. The [private adapter](../bindings/python/_native.py) keeps `mode="reflect"` for qim3d 7a80fbe, which omits this argument. The timing comparison covers this processor, data distribution and these shapes. The scratch sizes exclude the fixed stack table and application storage. RSS was not measured.
