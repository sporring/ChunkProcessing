# Asymmetric 3D convolution · 19 December 2026

**The speed difference persisted with dense asymmetric kernels.** On this Apple M1, the public one-worker StackProcessing stage took 14–20 times as long as the Rust plane loop on the primary input. MATLAB was closest to Rust. Its ratio narrowed from 1.96× at 3³ to 1.27× at 11³.

## In-memory medians

Milliseconds per 64 × 96 × 128 Float32 volume. Lower is faster. The ratio is StackProcessing time divided by ChunkProcessing time.

| Kernel | Taps | ChunkProcessing | StackProcessing | SciPy | Native ITK | MATLAB | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3³ | 27 | 2.94 | 57.43 | 24.00 | 33.69 | 5.76 | 19.5× |
| 5³ | 125 | 12.87 | 180.59 | 146.97 | 217.54 | 19.00 | 14.0× |
| 7³ | 343 | 33.59 | 516.41 | 502.17 | 709.58 | 46.36 | 15.4× |
| 11³ | 1,331 | 127.92 | 2,044.65 | 2,123.19 | 3,025.30 | 162.10 | 16.0× |

All 44 timed cases passed the full-volume check. The largest absolute difference from the independent Float64 reference was 1.94 × 10⁻⁷ or less. Output bytes matched exactly across the buffering variants of each client for a given input and kernel.

## Row width and rolling windows

At width 127 with unchanged depth and height, Rust took 3.15, 13.56, 35.60 and 135.69 ms respectively. The 5–7% increase despite a slightly smaller image is consistent with sensitivity to row length. Each width had only one process per case. The odd-width 11³ Rust trial included a 292 ms sample and StackProcessing's odd-width 3³ ranged from 56 to 103 ms. These measurements do not separate alignment, vector tails and system noise.

Each 96 × 128 plane occupies 48 KiB. For radius r = floor(k/2) and depth 64, copying each clipped input window moves 64k − r(r+1) planes per volume. The staged control reuses k planes of scratch. The borrowed reader retains k input planes and one output. The table counts only pixel buffers, excluding coefficients, descriptors and runtime.

| Kernel | Borrowed stream buffers | Extra staged scratch | Copied per volume | Rust in-memory staged ms | Rust stream ms | Rust staged stream ms | StackProcessing stream ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3³ | 192 KiB | 144 KiB | 8.91 MiB | 3.52 | 12.99 | 11.45 | 68.66 |
| 5³ | 288 KiB | 240 KiB | 14.72 MiB | 13.53 | 22.88 | 21.39 | 188.57 |
| 7³ | 384 KiB | 336 KiB | 20.44 MiB | 34.46 | 43.17 | 44.38 | 529.72 |
| 11³ | 576 KiB | 528 KiB | 31.59 MiB | 127.21 | 147.86 | 135.58 | 2,054.03 |

**Keep borrowing for the predictable memory savings.** At 11³ the borrowed stream peaked at 2.12 MiB RSS, versus 2.64 MiB with staging. The in-memory difference at that size was under 1%. Staging sometimes finished sooner with cached file I/O and timing ranges overlapped. There is no consistent streaming speed advantage for either buffering strategy here.

## What was measured

[The runner](sweep.py) starts each case in a fresh process on the [same Apple M1](RESULTS.md#provenance-and-next-checks) as the [256³ comparison](CONVOLUTION.md). It uses the same release builds of the libraries, with updated benchmark hosts. The four sizes are measured in ascending order. Each process runs one initial call, two warm-up calls and seven timed calls. Tables report the median of those seven. Peak RSS includes runtime and pools. Wall time includes process startup and shutdown. Timing differences between launches can reflect machine load, cache and clock speed.

The main volume is 64 × 96 × 128 in ZYX order, or 786,432 Float32 samples (3 MiB). This keeps the largest direct convolution tractable across all five backends. The 11³ kernel has 1,331 nonzero coefficients, or about a billion candidate products per volume before clipping. On a smaller volume, per-call overhead, cache residency and the fraction of border voxels differ from the original 256³ study. Compare clients within a row.

- **Inputs.** Generate uniform signed fractional samples on [−1,1) with NumPy default_rng seed 20261219. For each side k use seed 20261219 + k for independent signed weights. Divide by the sum of absolute weights and round to Float32. Use the same files for each backend. Include the input, weight and output SHA-256 digests in the CSV.
- **Orientation.** Each output voxel combines a full k × k × k neighborhood with zero exterior. StackProcessing and Rust sample in the supplied tap order, mathematically cross-correlation. Reverse all three kernel axes for SciPy ndimage.convolve, native ITK ConvolutionImageFilter and MATLAB convn before timing. A symmetric kernel would conceal this distinction. qim3d 1.7.0 has no public equivalent for arbitrary dense convolution.
- **Validation.** Use zero-padded Float64 FFTs to evaluate linear convolution with the reversed kernel, then crop to the centered input extent. This calculation runs only in the parent and is excluded from time and peak RSS. An independent direct Float64 sum of shifted arrays on 13 × 16 × 19 agreed within 2.8 × 10⁻¹⁶ for all four sizes. Check the last result of every timing process at every voxel including borders against the [Float32 tolerance](../spec/operations/convolution-3d.md) of 10⁻⁶ + 10⁻⁶ × |reference|. Different accumulation orders and fused instructions can change low bits.
- **Execution.** Single Rust thread, one StackProcessing worker with the native lowlevel library, one ITK thread, single-thread environment variables for SciPy and MATLAB singleCompThread. The Rust host reuses its destination. The F# host runs the public stage including scheduling, pooled allocations and result collection for in-memory calls. Other clients use their normal volume APIs. Input and kernel file reads are outside in-memory timing. For raw streaming, the timer includes opening, reading, filtering, writing and closing files. OS caching applies. There is no forced durable synchronization or codec.
- **Interpretation.** The Rust inner loop updates contiguous X spans for one weight at a time. The compiled arm64 loop used vector multiply and add. StackProcessing's native scalar path accumulates a neighborhood per voxel with boundary checks and scalar fused multiply-add. The measured ratios include these algorithm and host differences. They cannot isolate the cost of the language, interop or halos. A matched C++ loop and a pooled .NET caller would help separate these costs.

[Reproduction commands](README.md#asymmetric-kernel-sweep) · [Raw samples](results/m1-sweep.csv)

## Full timing table

Warm-up is the sum of calls two and three. The range and median cover calls four through ten. Each row represents one fresh process. For each shape and kernel size, use the matching client row as the baseline for any future regression check.

| ZYX · kernel · case | Backend | First ms | Warm-up ms | Median ms | Range ms | Mvox/s | Peak MiB | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 64×96×128 · 3³ · convolve | ChunkProcessing | 3.25 | 6.14 | 2.938 | 2.92–3.02 | 267.6 | 7.58 | 0.045 |
| 64×96×128 · 3³ · convolve | StackProcessing | 143.23 | 117.85 | 57.431 | 56.65–60.44 | 13.7 | 70.94 | 0.794 |
| 64×96×128 · 3³ · convolve | SciPy | 24.61 | 47.91 | 23.996 | 23.96–24.06 | 32.8 | 71.11 | 2.462 |
| 64×96×128 · 3³ · convolve | ITK C++ | 35.47 | 67.54 | 33.692 | 33.52–34.73 | 23.3 | 11.12 | 0.823 |
| 64×96×128 · 3³ · convolve | MATLAB | 140.15 | 11.51 | 5.759 | 5.67–6.85 | 136.6 | 713.28 | 27.693 |
| 64×96×128 · 3³ · convolve-staged | ChunkProcessing | 3.66 | 6.88 | 3.517 | 3.25–3.66 | 223.6 | 7.72 | 0.043 |
| 64×96×128 · 5³ · convolve | ChunkProcessing | 13.24 | 25.71 | 12.875 | 12.81–13.12 | 61.1 | 7.58 | 0.142 |
| 64×96×128 · 5³ · convolve | StackProcessing | 265.82 | 363.46 | 180.589 | 179.10–229.25 | 4.4 | 71.19 | 2.067 |
| 64×96×128 · 5³ · convolve | SciPy | 148.18 | 370.73 | 146.970 | 145.95–147.94 | 5.4 | 71.16 | 2.582 |
| 64×96×128 · 5³ · convolve | ITK C++ | 218.61 | 434.94 | 217.540 | 216.56–218.28 | 3.6 | 11.22 | 2.234 |
| 64×96×128 · 5³ · convolve | MATLAB | 79.82 | 38.21 | 18.996 | 18.95–19.14 | 41.4 | 715.98 | 17.700 |
| 64×96×128 · 5³ · convolve-staged | ChunkProcessing | 13.58 | 27.16 | 13.534 | 13.43–14.19 | 58.1 | 7.81 | 0.147 |
| 64×96×128 · 7³ · convolve | ChunkProcessing | 34.09 | 67.24 | 33.594 | 33.54–34.35 | 23.4 | 7.58 | 0.350 |
| 64×96×128 · 7³ · convolve | StackProcessing | 608.00 | 1037.73 | 516.410 | 515.51–517.83 | 1.5 | 71.64 | 5.393 |
| 64×96×128 · 7³ · convolve | SciPy | 508.94 | 1003.47 | 502.169 | 501.84–535.52 | 1.6 | 71.33 | 6.090 |
| 64×96×128 · 7³ · convolve | ITK C++ | 710.51 | 1416.92 | 709.575 | 708.67–711.44 | 1.1 | 11.22 | 7.152 |
| 64×96×128 · 7³ · convolve | MATLAB | 107.70 | 92.71 | 46.361 | 46.06–47.48 | 17.0 | 716.38 | 17.517 |
| 64×96×128 · 7³ · convolve-staged | ChunkProcessing | 34.70 | 68.47 | 34.461 | 34.31–35.23 | 22.8 | 7.91 | 0.355 |
| 64×96×128 · 11³ · convolve | ChunkProcessing | 129.03 | 256.62 | 127.923 | 127.66–131.54 | 6.1 | 7.59 | 1.295 |
| 64×96×128 · 11³ · convolve | StackProcessing | 2135.52 | 4089.26 | 2044.645 | 2040.08–2198.52 | 0.4 | 71.72 | 20.822 |
| 64×96×128 · 11³ · convolve | SciPy | 2187.98 | 4304.78 | 2123.189 | 2121.89–2166.02 | 0.4 | 84.14 | 22.417 |
| 64×96×128 · 11³ · convolve | ITK C++ | 3035.64 | 6236.66 | 3025.300 | 3023.85–3034.65 | 0.3 | 11.25 | 30.526 |
| 64×96×128 · 11³ · convolve | MATLAB | 218.87 | 323.31 | 162.101 | 160.73–163.15 | 4.9 | 716.83 | 17.232 |
| 64×96×128 · 11³ · convolve-staged | ChunkProcessing | 128.11 | 255.38 | 127.208 | 127.07–128.32 | 6.2 | 8.11 | 1.286 |
| 64×96×128 · 3³ · convolve-io | ChunkProcessing | 5.27 | 23.51 | 12.989 | 7.62–17.85 | 60.5 | 1.73 | 0.123 |
| 64×96×128 · 3³ · convolve-io | StackProcessing | 145.56 | 134.51 | 68.659 | 64.43–69.78 | 11.5 | 62.81 | 0.881 |
| 64×96×128 · 3³ · convolve-io-staged | ChunkProcessing | 5.19 | 19.75 | 11.449 | 9.76–12.42 | 68.7 | 1.88 | 0.108 |
| 64×96×128 · 5³ · convolve-io | ChunkProcessing | 15.82 | 44.57 | 22.883 | 19.69–23.68 | 34.4 | 1.83 | 0.226 |
| 64×96×128 · 5³ · convolve-io | StackProcessing | 265.75 | 376.43 | 188.571 | 184.90–189.27 | 4.2 | 63.72 | 2.076 |
| 64×96×128 · 5³ · convolve-io-staged | ChunkProcessing | 15.37 | 44.91 | 21.392 | 19.83–24.19 | 36.8 | 2.06 | 0.221 |
| 64×96×128 · 7³ · convolve-io | ChunkProcessing | 36.75 | 86.73 | 43.167 | 40.45–43.86 | 18.2 | 1.92 | 0.429 |
| 64×96×128 · 7³ · convolve-io | StackProcessing | 605.44 | 1056.86 | 529.721 | 524.12–542.39 | 1.5 | 64.02 | 5.498 |
| 64×96×128 · 7³ · convolve-io-staged | ChunkProcessing | 36.88 | 87.91 | 44.381 | 41.29–44.85 | 17.7 | 2.25 | 0.439 |
| 64×96×128 · 11³ · convolve-io | ChunkProcessing | 127.27 | 280.76 | 147.864 | 134.59–186.50 | 5.3 | 2.12 | 1.469 |
| 64×96×128 · 11³ · convolve-io | StackProcessing | 2135.22 | 4099.21 | 2054.025 | 2051.96–2062.65 | 0.4 | 63.89 | 20.744 |
| 64×96×128 · 11³ · convolve-io-staged | ChunkProcessing | 144.87 | 303.01 | 135.577 | 132.85–224.22 | 5.8 | 2.64 | 1.545 |
| 64×96×127 · 3³ · convolve | StackProcessing | 222.56 | 183.81 | 89.384 | 55.89–103.46 | 8.7 | 71.03 | 1.250 |
| 64×96×127 · 3³ · convolve | ChunkProcessing | 3.45 | 6.30 | 3.147 | 3.14–3.62 | 247.9 | 7.56 | 0.045 |
| 64×96×127 · 5³ · convolve | StackProcessing | 261.44 | 358.27 | 175.666 | 175.09–177.91 | 4.4 | 71.77 | 1.979 |
| 64×96×127 · 5³ · convolve | ChunkProcessing | 14.66 | 27.07 | 13.556 | 13.53–14.26 | 57.6 | 7.56 | 0.148 |
| 64×96×127 · 7³ · convolve | StackProcessing | 600.14 | 1282.21 | 519.449 | 512.31–568.69 | 1.5 | 71.69 | 5.684 |
| 64×96×127 · 7³ · convolve | ChunkProcessing | 35.99 | 71.25 | 35.604 | 35.47–36.05 | 21.9 | 7.56 | 0.368 |
| 64×96×127 · 11³ · convolve | StackProcessing | 2115.17 | 4053.87 | 2031.053 | 2021.39–2131.81 | 0.4 | 71.69 | 20.680 |
| 64×96×127 · 11³ · convolve | ChunkProcessing | 136.67 | 270.48 | 135.691 | 134.84–292.44 | 5.8 | 7.58 | 1.547 |
