# FFT supplement with ITK for ChunkProcessingReport

28 December 2026 on Apple M1, 16 GiB, macOS 26.7.4, rustc 1.100.1,
one computational worker, monitored AC power and Low Power Mode off.
Working tree at 1177ceb2, source fingerprint `fe5b0485cd075d7e`.
Locally built ChunkProcessing 0.2.0 development bindings with the same
verified native library. Use this supplement in place of the earlier
[FFT-only run](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/m1/report/README.md). Retain the earlier evidence for provenance.

## Resident FFT

Use [fft-resident.csv](fft-resident.csv) and [per-process observations](fft-processes.csv)
for `tab:fft-resident`. Each row is the median of three process medians
of the last three of four transform pairs. RSS is the median peak of
those processes. Keep the existing SciPy and MATLAB observations labelled
as a separate campaign.

| Volume | Implementation | Forward (ms) | Inverse (ms) | Packed spectrum (MiB) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|
| 256³ | ChunkProcessing Python | 42.85 | 45.45 | 64.5 | 296.94 |
| 256³ | ITK | 124.91 | 133.01 | 64.5 | 264.47 |
| 512³ | ChunkProcessing Python | 406.45 | 433.84 | 514 | 2096.78 |
| 512³ | ITK | 1175.25 | 1251.15 | 514 | 2059.55 |

The [matched protocol](../../../../layout/study/external.md#resident-itk-fft)
uses identical real Float32 input files and an unscaled forward transform.
Both retain the X-packed complex Float32 pairs during the normalized
inverse. ITK 5.4.8 uses its native FFTW 3.3.11 filters with one work unit
and FFTW_ESTIMATE. Each timed Update includes internal planning, output
allocation and the inverse's protective spectrum copy. Python reuses a
plan, buffers and scratch. The ratios describe the public calls under
these conventions. The difference in peak RSS includes runtime overhead.

Update the discussion of the rankings. ITK has the lowest process peak
at both sizes, by 32.47 and 37.23 MiB compared with Python. The earlier
SciPy forward remains fastest and ChunkProcessing has the fastest
inverse. Compared with ITK, ChunkProcessing is 2.92× and 2.93× faster
at 256³ and 2.89× and 2.88× faster at 512³ (forward and inverse).
The Python medians rose by 1.2–2.4% from the previous supplement.
The change to standalone Z staging does not change the full-volume path.

## Spectral storage through .NET

Update the last two rows of `tab:large-storage` from [matrix.csv](matrix.csv)
and [processes.csv](processes.csv). At 512³, contiguous staging took
401.38 / 432.72 ms forward / inverse and peaked at 1078.59 MiB. Direct
planes took 367.55 / 404.16 ms and peaked at 562.36 MiB. This saves
516.23 MiB and reduces time by 8.4% forward and 6.6% inverse. Both
routes consumed the spectrum on inverse, reused one real plane and
recorded zero managed allocation in timed calls. Their times changed
by less than 0.5% since the earlier supplement. The storage comparison
has different lifetime and input preservation requirements from the
resident comparison.

## Checks and report handover

Use 18 launches and 72 pairs including warm-ups for this supplement.
The resident Python and ITK trials alternated order. All reconstructions
and all stored bins of each final spectrum passed relative L2 below
3.23e-7 against the original input and a Float64 reference respectively.
The .NET routes had identical reconstruction hashes across six launches.
The host counters recorded 589 pageouts, 155 swapins and 5,896 swapouts.
All swapouts occurred during the first 512³ Python process. Its three
retained calls gave a forward median of 406.26 ms, close to the overall
406.45 ms. Keep that process and flag the host activity. The counters
cannot isolate individual process activity.

From the ChunkProcessing root, reproduce with
`sh benchmarks/layout/study/m1.sh --fft-only --tool itk`.
The [runner documentation](../../../../layout/study/README.md) lists prerequisites.
This run took 3 min 17 s including builds. Use the local archive
`target/manuscript/20261228T122229501168Z-measurement.zip` with SHA-256
`c7e47731af83285d787d7e390851f496942488221b05b4a44f0c9b20e2ceb8d1`.
After extraction run `python3 -B source/benchmarks/layout/study/fft_update.py`
from the extracted measurement directory. All 439 file hashes passed
before and after replay. Import `results/fft-resident.tex` and
`results/storage.tex` through the report generator. Update the campaign
description, method, process counts and ranking discussion. Keep older
image and traversal observations, and count only the latest FFT supplement.
