# CPU baseline · 19 December 2026

**Keep borrowed windows. Investigate threshold before switching the Python path.** On this Apple M1, the Rust prototype processed a 256³ mask in 5.27 ms for dilation and 7.20 ms for erosion. The comparable serial StackProcessing stages took 17.66 and 29.66 ms. The two hosts do different amounts of scheduling and allocation work. For UInt16 threshold, qim3d finished in 0.96 ms and Rust took 1.25 ms. All reported cases passed a full byte comparison of the last result.

## Cost of the window design

The [Rust driver](main.rs) calls the same production-candidate line kernel with three benchmark-only scheduling strategies. The rolling path borrows the required planes directly from circular buffers. The staged control additionally copies each Z window, including its center, into reusable contiguous scratch. The full control finishes each line pass over the entire volume using two alternating intermediate buffers. Each path holds the same full source and final destination so that the comparison isolates the cost of intermediates.

| Side | Operation | Rolling ms | Staged ms | Full ms | Rolling peak MiB | Full peak MiB |
|---:|---|---:|---:|---:|---:|---:|
| 256 | Dilate r1 | 5.273 | 6.476 | 5.504 | 33.75 | 65.58 |
| 256 | Erode r1 | 7.200 | 8.321 | 7.347 | 33.77 | 65.58 |
| 256 | Dilate r3 | 17.453 | 22.688 | 18.223 | 34.34 | 65.59 |
| 512 | Dilate r1 | 43.768 | 50.655 | 43.631 | 258.33 | 513.58 |
| 512 | Erode r1 | 52.881 | 59.680 | 51.932 | 258.33 | 513.58 |
| 512 | Dilate r3 | 124.502 | 166.338 | 124.883 | 260.59 | 513.59 |

- **Copying windows** added 16–30% to median times at 256³ and 13–34% at 512³. At 256³ the staged radius-one variant copies 511 planes per call, about 31.94 MiB. Radius three copies 2,810 planes, about 175.63 MiB. These counts follow from the pass ranges and exclude the reads and writes of the filter itself.
- **Rolling versus full intermediates** stayed within 2% in time at 512³, with about half the process peak. At radius one the two rings hold 1 + 2 planes, or 192 KiB at 256³ and 768 KiB at 512³. Radius three needs 1 + 3 + 4 × 2 = 12 planes, or 768 KiB and 3 MiB. Full intermediate buffers require 32 MiB and 256 MiB respectively. These are exact logical workspace sizes for the benchmark schedules. They exclude owner capacity, source, destination and runtime.
- **Threshold call granularity** showed no large penalty at 256³. One flat call took 1.251 ms and 256 plane calls took 1.247 ms. The [512³ Rust run](results/m1-512-rust.csv) measured 11.606 and 10.378 ms respectively. Both paths use direct Rust calls. FFI overhead, pinning and independently rented grid cells remain unmeasured.

[Repeat 2](results/m1-256-rust-2.csv) and [repeat 3](results/m1-256-rust-3.csv) used fresh Rust processes. Across all three launches the rolling dilation medians were 5.26–5.29 ms at r1 and 16.88–17.45 ms at r3. Staging was slower in every pair. The raw samples retain outliers, including a 72 ms staged r3 call. The single 512³ run is a scale check.

## Same-output comparison at 256³

All times in the first four timing columns are milliseconds per volume except **warm-up**, which is the **sum of two additional calls after the first**. Median and range cover the next seven calls. Peak is whole-process RSS in MiB. Wall includes process startup, setup, input, all ten calls, final output and teardown. It cannot be interpreted as startup time alone. Mvox/s counts final output voxels once. See the [raw samples](results/m1-256.csv) and [reproduction commands](README.md).

| Case | Backend | First ms | Warm-up ms | Median ms | Range ms | Mvox/s | Peak MiB | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| threshold | ChunkProcessing | 4.03 | 2.69 | 1.251 | 1.25–1.42 | 13415.1 | 49.69 | 0.409 |
| threshold | StackProcessing | 116.64 | 214.47 | 106.880 | 106.64–108.20 | 157.0 | 99.53 | 1.204 |
| threshold | qim3d | 3.91 | 2.05 | 0.961 | 0.92–1.35 | 17453.5 | 130.48 | 1.889 |
| threshold | NumPy bool out | 2.85 | 2.19 | 0.951 | 0.93–1.20 | 17648.6 | 83.67 | 0.256 |
| threshold | NumPy u8 out | 2.90 | 3.64 | 1.795 | 1.76–2.12 | 9347.3 | 83.8 | 0.269 |
| threshold | ITK C++ | 140.01 | 273.17 | 136.629 | 136.18–174.87 | 122.8 | 52.5 | 1.513 |
| threshold | MATLAB | 9.33 | 5.56 | 1.750 | 1.73–2.42 | 9585.4 | 733.86 | 64.340 |
| threshold-ramp | ChunkProcessing | 4.71 | 2.89 | 1.252 | 1.25–1.50 | 13395.0 | 49.69 | 0.043 |
| threshold-ramp | StackProcessing | 30.36 | 40.57 | 20.140 | 20.02–20.53 | 833.0 | 99.03 | 0.347 |
| threshold-ramp | qim3d | 3.22 | 2.12 | 0.928 | 0.91–1.36 | 18070.0 | 130.41 | 1.894 |
| threshold-ramp | NumPy bool out | 3.23 | 2.41 | 0.953 | 0.92–0.97 | 17600.8 | 83.7 | 0.256 |
| threshold-ramp | NumPy u8 out | 3.54 | 3.68 | 1.894 | 1.73–2.55 | 8858.7 | 83.64 | 0.264 |
| threshold-ramp | ITK C++ | 65.18 | 122.99 | 61.522 | 61.33–62.20 | 272.7 | 52.48 | 0.723 |
| threshold-ramp | MATLAB | 5.29 | 3.66 | 1.891 | 1.67–3.61 | 8870.6 | 799.31 | 18.653 |
| dilate | ChunkProcessing | 7.88 | 10.67 | 5.273 | 5.26–5.69 | 3181.9 | 33.75 | 0.070 |
| dilate | StackProcessing | 243.11 | 413.25 | 17.656 | 16.91–21.97 | 950.2 | 96.12 | 0.921 |
| dilate | qim3d | 491.48 | 980.22 | 492.900 | 488.81–633.31 | 34.0 | 97.25 | 6.107 |
| dilate | SciPy | 502.56 | 985.14 | 493.911 | 490.67–532.05 | 34.0 | 96.95 | 5.957 |
| dilate | ITK C++ | 603.42 | 1107.18 | 557.452 | 551.93–612.76 | 30.1 | 36.67 | 5.788 |
| dilate | MATLAB | 1829.92 | 151.80 | 67.851 | 67.74–68.90 | 247.3 | 764.61 | 18.910 |
| erode | ChunkProcessing | 9.05 | 14.59 | 7.200 | 7.16–7.52 | 2330.0 | 33.77 | 0.088 |
| erode | StackProcessing | 249.20 | 93.47 | 29.660 | 26.87–59.51 | 565.7 | 94.56 | 0.713 |
| erode | qim3d | 490.58 | 984.22 | 492.397 | 491.50–493.41 | 34.1 | 96.69 | 5.873 |
| erode | SciPy | 550.40 | 1037.52 | 489.321 | 486.40–496.63 | 34.3 | 96.69 | 6.000 |
| erode | ITK C++ | 561.12 | 1131.47 | 554.277 | 552.59–597.98 | 30.3 | 36.7 | 5.695 |
| erode | MATLAB | 273.65 | 217.64 | 98.866 | 92.25–113.23 | 169.7 | 771.38 | 19.012 |
| dilate3 | ChunkProcessing | 19.99 | 34.99 | 17.453 | 16.95–17.84 | 961.3 | 34.34 | 0.191 |
| dilate3 | StackProcessing | 282.11 | 124.72 | 51.779 | 51.49–56.85 | 324.0 | 97.22 | 0.928 |
| threshold-planes | ChunkProcessing | 3.74 | 3.51 | 1.247 | 1.24–1.25 | 13449.6 | 49.69 | 0.034 |
| dilate-full | ChunkProcessing | 10.82 | 11.27 | 5.504 | 5.48–5.57 | 3048.4 | 65.58 | 0.075 |
| dilate-staged | ChunkProcessing | 8.21 | 12.51 | 6.476 | 6.29–6.82 | 2590.5 | 33.89 | 0.080 |
| erode-full | ChunkProcessing | 13.31 | 14.90 | 7.347 | 7.29–7.38 | 2283.5 | 65.58 | 0.094 |
| erode-staged | ChunkProcessing | 9.76 | 16.51 | 8.321 | 8.04–8.66 | 2016.2 | 33.89 | 0.098 |
| dilate3-full | ChunkProcessing | 23.12 | 38.46 | 18.223 | 18.10–18.87 | 920.7 | 65.59 | 0.204 |
| dilate3-staged | ChunkProcessing | 73.84 | 45.34 | 22.688 | 22.54–23.34 | 739.5 | 35.03 | 0.293 |

## What affects the comparison

**Input distribution matters.** The StackProcessing threshold median changed from 106.88 ms with random values to 20.14 ms with its own ramp. ITK changed from 136.63 to 61.52 ms. Rust stayed near 1.25 ms. The [extra .NET run with tiered compilation disabled](results/m1-256-no-tier.csv) gave 104.26 and 17.64 ms for StackProcessing. Erosion improved to 20.20 ms in that run. Keep both distributions and report the JIT setting. These experiments do not establish which processor instructions caused the difference.

**Python threshold is the clearest performance risk.** Rust took about 30% more time than qim3d on random input and 35% more on the ramp. A preallocated NumPy Boolean result was close to qim3d. A preallocated UInt8 result through the NumPy comparison ufunc was slower. These paths differ in more than allocation. Retain the Python route while testing a direct write into Boolean storage and inspecting Rust vectorization. Avoid a separate mask conversion.

**Morphology has a narrow scope.** The timings describe StackProcessing's particular directional approximation on canonical bytes. The general SciPy and ITK operators accept more options. The result gives no ranking for exact spheres, other footprints or other thread settings. The Rust host measures direct calls and reuses destinations. StackProcessing includes stream construction, reference management, pooled outputs and async stage execution. Compare the complete F# wrapper in the same pipeline before adopting a replacement.

## Measurement protocol

The [StackProcessing harness](https://github.com/sporring/stackProcessing/tree/291d7e53f7540de3c8618dc178d4aeae9e080af4/benchmarks) has both TIFF workflows and in-memory experiments. Its TIFF tables include reading, thresholding masks, differing approximations of a sphere and writing. We used its 256³ size, UInt16 range, inclusive threshold and [ramp formula](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/benchmarks/tools/generate_tiff_stack.py#L31). These new measurements isolate in-memory computation. The original TIFF results are ineligible for direct ratios.

1. [Generate inputs](run.py) once per batch in a separate process. Use NumPy default_rng with seed 20261219. Random UInt16 samples are uniform from 0 to 255. The second input is (3x + 5y + 11z) modulo 256. The mask uses random 8³ constant blocks with isolated flips where the random intensity is below 2. Arrays are X-fastest. Every backend reads identical little-endian bytes outside the timed region.
2. Run each backend and case in a fresh process, sequentially. Use one application worker, one ITK thread, MATLAB single computational thread mode and one OpenMP/BLAS thread where supported. Runtime helpers and OS scheduling remain uncontrolled. Time the first operation after setup, two further warm-ups and seven calls without trimming. Include output acquisition where the API requires it. Release completed results between calls outside the timed region. ITK marks the input modified before every Update. These are fixed warm-ups, with no guarantee that JIT or cache effects have stopped.
3. Compare every byte of the final result with an independently generated mask or a shift-and-combine oracle. Store its digest alongside all timing samples. Report child peak RSS from wait4 on macOS, including runtime, imports, inputs, outputs, scratch, pools and temporary allocations. Runtime differences make RSS unsuitable for attributing workspace to a particular kernel. The parent and its reference arrays are excluded.
4. For [threshold](../spec/operations/threshold.md), compare ≥128 to qim3d's >127 on unsigned integers. Require a one-byte 0/1 result, accepting NumPy bool with identical bytes. The [F# driver](StackBench.fs) calls thresholdToUInt8Chunk, the [C++ driver](itk.cxx) calls ITK BinaryThresholdImageFilter, and [MATLAB](cp_matlab.m) returns uint8. The [SciPy environment](arrays.py) uses NumPy greater_equal for threshold.
5. For [morphology](../spec/operations/binary-morphology.md), match the radius-one three-pass support X {0,+1}, Y {−1,0}, Z {0,+1} with zero exterior. SciPy maximum/minimum and qim3d grey dilation/erosion use anchored 2³ footprints. ITK grayscale filters use a flat eight-tap kernel and zero boundary. MATLAB uses a reflected dilation footprint and clears the three erosion faces inside the timer to reproduce the zero exterior. Radius three uses the seven StackProcessing passes and is compared only on Rust and F#.

## Provenance and next checks

Apple M1, eight physical cores, 16 GiB, macOS 26.7.4 arm64. Rust 1.100.1 Cargo release, .NET SDK 10.0.203 runtime 10.0.7 Release, StackProcessing 291d7e5, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, qim3d 1.7.0, Homebrew ITK 5.4.7_1 with AppleClang 21.0.0 C++17 -O3, MATLAB R2026b with Image Processing Toolbox. MATLAB ran outside the sandbox to allow its runtime to start. Launch overhead varied substantially, especially on first use. The primary table combines separately launched batches under these settings. The first Rust batch with the staging controls supplies the primary Rust rows.

ChunkProcessing base ce17231 with local uncommitted changes. Source SHA-256 for [threshold.rs](../crates/chunkprocessing/src/intensity/threshold.rs) is `a9fec6a3a53653e059ca127d266d0d57a052e9d13b6cc418ebf996a709cc2b77`. For [binary_morphology.rs (now ball.rs)](../crates/chunkprocessing/src/morphology/ball.rs) it is `6b65fd201339d9e9a4f58b35c1fa5a3671e7633e8deaf8548cd63ccf94a6735d`.

Use these data as an initial local baseline. Before introducing a regression gate, repeat on controlled hosts, establish variability per case and compare only matching configurations. Track Rust throughput and workspace separately. Refresh the external rows only when the comparison changes. Add end-to-end readers, real managed windows, bindings and multidimensional grids as they become available. See the subsequent [Float32 convolution and I/O results](CONVOLUTION.md). Maximum and Gaussian still have no Rust timings.
