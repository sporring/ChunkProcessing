# Convolution and raw I/O · 19 December 2026

See the [asymmetric kernel sweep](SWEEP.md) for fractional data, non-cubic volumes and kernels from 3³ to 11³.

These are dense Float32 convolution measurements. For the three separable 1D passes used by qim3d see the [reflected Gaussian benchmark](GAUSSIAN.md).

**The rolling reader is worth keeping.** On a 256³ Float32 volume the Rust read → convolve → write process peaked at 2.58 MiB, compared with 129.86 MiB when the input and destination were fully resident. Both produced the same 64 MiB output. The working set of the rolling kernel is three 256 KiB source planes plus one destination plane. A file copy uses one plane. File cache and the separate validation process are outside these numbers.

## Does the halo copy matter?

The [Rust driver](convolution.rs) uses the [same plane kernel](../crates/chunkprocessing/src/filters/convolution/mod.rs) in both variants. Each staged call copies all available planes, including the center, into reusable contiguous scratch. Borrowing avoids copying 766 planes, **191.5 MiB per volume**, and avoids 768 KiB of staging storage. Every internal boundary uses its actual neighbors.

| Case | Borrowed medians, ms | Copied medians, ms |
|---|---|---|
| 3 × 3 × 3 in memory | 76.56, 78.08, 58.05 | 78.12, 72.63, 63.54 |
| 3 × 3 × 3 with raw I/O | 92.92, 84.59, 95.91 | 87.71, 96.92, 90.34 |
| Three Z taps in memory | 8.71, 10.04, 8.80 | 14.11, 21.78, 14.40 |

Each column lists three launches in order. With 27 taps the timing differences change sign. There is no reliable speed advantage for either variant here. With three Z taps [¼,½,¼] the same copying increased elapsed time by 62–117%. The Z case isolates the effect of memory traffic with less arithmetic. It does not measure separable Gaussian convolution. See [launch 1](results/m1-256-convolution.csv), [launch 2](results/m1-256-convolution-rust-2.csv) and [launch 3](results/m1-256-convolution-rust-3.csv).

## Comparison

The [baseline protocol](RESULTS.md#measurement-protocol) and machine are unchanged. Each row has a fresh process. Warm-up sums calls two and three. The median and range cover calls four through ten. Peak is process RSS. Wall includes startup and teardown. Mvox/s counts the final output. Timings are local observations. For example, SciPy's in-memory row is slower than its file-backed row and MATLAB's copy times vary substantially. Subtracting separate rows cannot isolate an I/O cost.

| Case | Backend | First ms | Warm-up ms | Median ms | Range ms | Mvox/s | Peak MiB | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| convolve | ChunkProcessing | 199.40 | 207.95 | 76.555 | 75.71–85.88 | 219.2 | 129.86 | 1.052 |
| convolve | StackProcessing | 894.92 | 1649.98 | 782.692 | 777.72–871.31 | 21.4 | 193.05 | 8.273 |
| convolve | SciPy | 875.73 | 1558.51 | 774.652 | 767.00–826.71 | 21.7 | 192.14 | 8.940 |
| convolve | ITK C++ | 846.00 | 1644.43 | 831.316 | 816.48–1015.00 | 20.2 | 133.14 | 9.085 |
| convolve | MATLAB | 712.97 | 387.59 | 173.671 | 149.54–182.83 | 96.6 | 816.67 | 32.164 |
| copy | ChunkProcessing | 19.92 | 53.66 | 26.233 | 24.34–98.73 | 639.5 | 1.81 | 0.333 |
| copy | StackProcessing | 26.21 | 48.39 | 28.594 | 24.57–62.16 | 586.7 | 53.08 | 0.426 |
| copy | SciPy | 28.39 | 106.55 | 34.992 | 30.41–38.60 | 479.5 | 128.45 | 1.422 |
| copy | ITK C++ | 389.84 | 646.85 | 113.948 | 109.99–121.25 | 147.2 | 68.73 | 1.890 |
| copy | MATLAB | 296.51 | 515.39 | 127.605 | 113.67–274.72 | 131.5 | 832.97 | 18.595 |
| convolve-io | ChunkProcessing | 76.82 | 165.07 | 92.918 | 86.54–110.97 | 180.6 | 2.58 | 0.913 |
| convolve-io | StackProcessing | 892.14 | 1997.87 | 812.504 | 808.01–818.70 | 20.6 | 64.8 | 8.695 |
| convolve-io | SciPy | 600.40 | 1189.08 | 605.306 | 594.55–635.15 | 27.7 | 192.69 | 7.105 |
| convolve-io | ITK C++ | 956.78 | 1780.76 | 878.338 | 873.50–928.03 | 19.1 | 133.14 | 9.020 |
| convolve-io | MATLAB | 405.00 | 531.16 | 200.480 | 193.02–268.86 | 83.7 | 900.94 | 17.977 |
| convolve-staged | ChunkProcessing | 71.24 | 134.21 | 78.118 | 69.19–112.42 | 214.8 | 130.62 | 0.831 |
| convolve-io-staged | ChunkProcessing | 85.51 | 207.81 | 87.710 | 86.05–91.41 | 191.3 | 3.33 | 0.922 |
| zline | ChunkProcessing | 14.97 | 17.29 | 8.711 | 8.50–9.87 | 1926.1 | 129.84 | 0.137 |
| zline-staged | ChunkProcessing | 22.11 | 29.56 | 14.113 | 14.06–14.23 | 1188.8 | 130.62 | 0.193 |

## Scope

- **convolve** reads the input before timing and writes the last output after timing. **copy** opens and reads the [raw file](../spec/operations/raw-stream.md), creates or truncates the destination, writes and closes it. **convolve-io** includes those same steps around the filter. Reads and writes total 128 MiB per file-backed call. Normal OS caching applies. There is no fsync, cold-storage claim, TIFF/Zarr codec or metadata processing.
- All five backends use the same seeded 0–255 samples stored as Float32. Use a symmetric 3³ kernel with center weight 6/32 and 26 weights of 1/32, zero exterior and same-size output. These bounded dyadic sums are exactly representable. Compare the entire last output with an independent sum of shifted arrays. Symmetry reconciles convolution and correlation conventions here. An [asymmetric test](../crates/chunkprocessing/tests/convolution.rs) separately guards StackProcessing orientation.
- Rust borrows separately allocated planes. The file-backed path advances a three-plane ring. Two isolated unsafe conversions in the benchmark host lend initialized Float32 slices to byte-oriented file APIs on little-endian hosts. The library itself forbids unsafe code. The [F# driver](StackBench.fs) uses the public one-worker StackProcessing stage and its native lowlevel library, with FileStream and pooled input chunks. In memory it collects output references. For file-backed calls it writes each emitted plane and releases it. The raw adapter belongs to the benchmark.
- SciPy ndimage.convolve and MATLAB convn use whole volumes. Native ITK uses ConvolutionImageFilter with a constant zero boundary, normalization disabled and a reused input allocation. The ITK copy is a C++ stream transfer into and out of an ITK image. The SciPy copy uses NumPy. qim3d 1.7.0 has no corresponding public general convolution. No substitute is attributed to it.
- Same client pins as the [CPU baseline](RESULTS.md#provenance-and-next-checks). Rust convolution source SHA-256 `7acfb857b2502cb8e4a63cdad57bbad7280a81c80cbbe6e681bbc565a134296a`. Run with the [convolution switches](README.md#convolution-and-raw-io). These data cover the first Float32 plane prototype. Measure pooled F# interop and real reader/writer paths before replacing any client stage.
