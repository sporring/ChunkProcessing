# FFT supplement for ChunkProcessingReport

Use the [updated ITK and ChunkProcessing comparison](itk/README.md) for
the current report. The initial binding-only campaign is preserved below.

The focused [manuscript runner](../../../layout/study/README.md) measured
the local v0.2.0 development source on 28 December 2026 on an Apple M1
with 16 GiB, macOS 26.7.4 and Rust 1.100.1, with AC power and Low Power
Mode off. The source was the working tree at 1177ceb2 with snapshot
fingerprint `adb350c5a4c84688`. All three staged native libraries had the
same SHA-256. No installed release was timed. One computational worker,
tiered compilation off for .NET, three processes per setting, first pair
excluded and median of three warm pairs per process. Report the median
of those process medians and the median of the process peaks.

## Tables and claims

| Setting | Forward (ms) | Inverse (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|
| Python resident 256³ | 42.32 | 44.59 | 296.83 |
| Python resident 512³ | 399.35 | 423.95 | 2094.84 |
| .NET contiguous staging 512³ | 400.46 | 430.68 | 1078.45 |
| .NET direct planes 512³ | 367.13 | 403.88 | 562.08 |

- Update the two Python rows of `tab:fft-resident` from
  [fft-resident.csv](fft-resident.csv) and [processes](fft-processes.csv).
  Python reuses preallocated destinations and preserves the spectrum.
  The earlier SciPy measurements still lead on the forward transform.
  ChunkProcessing now has the faster inverse at both sizes. SciPy and
  MATLAB timings and peak RSS are from the preceding campaign.
- Update the two FFT rows of `tab:large-storage` from
  [matrix.csv](matrix.csv) and [processes](processes.csv). The direct
  planes saved 516.38 MiB of peak RSS and reduced forward and inverse
  time by 8.3% and 6.2% compared with explicit contiguous staging.
  Both .NET layouts reuse a real plane and consume the spectral input
  on inverse. Their process peaks cannot be compared directly to Python.
- The 12 successful launches cover 48 forward/inverse pairs including
  warm-ups. The six .NET launches gave identical reconstruction hashes.
  All relative L2 errors were below 3e-7. The system counters recorded
  300 pageouts, 12 swapins and zero swapouts. These are host counters.
  Treat the new build and measurements as a supplement. Keep the
  original campaign for other operations. Do not count replaced rows
  twice or attribute earlier measurements to the new snapshot.

## Handover

From the repository root run `sh benchmarks/layout/study/m1.sh --fft-only`
for a new collection. The verified local supplement is
`target/manuscript/20261228T115734261608Z-measurement.zip` with SHA-256
`f7cf675d3a2ca6e90a029ab2e1005f9a36f11eca5d98c66e87e5b2e8e36862e5`.
Preserve it alongside the original evidence archive. Run
`python3 -B source/benchmarks/layout/study/fft_update.py` from the extracted
run directory. The regenerated `results/fft-resident.tex` and
`results/storage.tex` preserve every unaffected row in the captured
tables. Incorporate the supplemental rows into the report generator
after its original campaign verification. The local ZIP includes the
raw calls, logs, host data, power checks, sources and checksums.
