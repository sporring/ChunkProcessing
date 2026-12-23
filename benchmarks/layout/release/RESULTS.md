# Evidence for the report author · v0.1.0, Apple M1

Use the [launch-level matrix](summary/matrix.csv) for the numerical
tables and [method notes](README.md) for timer boundaries. Times below
are milliseconds per warm volume, peak memory is process RSS in MiB.
Values are medians across launches. Positive reductions favour Rust.
The comparison columns in the [full data](summary/reductions.csv)
provide the two independent denominators. These cases are serial and
in memory. They do not measure throughput through either consumer.

The [verification record](VERIFICATION.txt) covers 553 launches and
3,544 observations including warm-ups. The 84 preliminary launches and
the traversal study have separate records. The system recorded no
swap-outs during the 553 measured child lifetimes. Swap-ins and other
host activity still occurred.

## B · Comparisons against standard tool operations

All 186 primary and morphology-control launches passed a complete output
byte comparison. The fastest alternative was NumPy with a Boolean
destination on both thresholds and MATLAB on the other three cases.
ITK had the lowest competing RSS for all ten combinations.

| Side | Case | Rust ms | Fastest alternative ms | Time saved | Rust MiB | Lowest alternative MiB | RSS saved |
|---:|---|---:|---:|---:|---:|---:|---:|
| 256 | Random threshold | 1.055 | 0.943 | −11.79% | 49.72 | 52.94 | 6.08% |
| 256 | Ramp threshold | 1.064 | 0.943 | −12.90% | 49.72 | 52.94 | 6.08% |
| 256 | Dilation | 5.221 | 68.576 | 92.39% | 33.80 | 37.17 | 9.08% |
| 256 | Erosion | 7.154 | 66.709 | 89.28% | 33.80 | 37.16 | 9.04% |
| 256 | Convolution | 36.957 | 103.530 | 64.30% | 129.84 | 133.16 | 2.49% |
| 512 | Random threshold | 7.732 | 8.368 | 7.61% | 386.09 | 388.94 | 0.73% |
| 512 | Ramp threshold | 7.961 | 7.754 | −2.67% | 386.09 | 388.94 | 0.73% |
| 512 | Dilation | 42.960 | 489.403 | 91.22% | 258.36 | 261.14 | 1.07% |
| 512 | Erosion | 51.981 | 473.002 | 89.01% | 258.36 | 261.14 | 1.07% |
| 512 | Convolution | 279.896 | 627.586 | 55.40% | 1027.59 | 1029.14 | 0.15% |

* The five-case median reductions are **64.30% time and 6.08% RSS at
  256³**, **55.40% time and 0.73% RSS at 512³**. Rust wins three time
  comparisons at 256³ and four at 512³ by sample median. It has the
  lowest measured process peak in all ten.
* Keep both threshold cases. Rust beats the UInt8 NumPy path in all
  four settings. Against Boolean NumPy, the ranges of launch medians
  overlap for each input at each size. The random-input rank reverses
  at 512³. The evidence supports similar performance at that size.
  Do not repeat the older claim of a fixed percentage penalty or extend
  the new values to Python dispatch.
* The 512³ resident convolution holds 1024 MiB of source and destination.
  The difference from ITK is only 1.55 MiB. Runtime and buffer overhead
  can explain a gap of that order. Use the matched A study for conclusions
  about bounded storage. B uses a separate plane API and weights, so it
  cannot establish the cost of borrowing windows.
* The ITK timings measure standard filters with one work unit. The MATLAB
  timings include operations needed to match output type and border
  behaviour. Language, runtime and algorithm vary together.

## C · Reusing intermediate storage

[Full morphology pairs](summary/morphology.csv). The ring path reduces
peak RSS by 47.6–48.5% at 256³ and 49.3–49.7% at 512³. At 512³ the
radius-one dilation and erosion differences are small. Erosion takes
51.98 ms with rings versus 51.81 ms with full buffers. Radius-three
dilation takes 124.50 versus 143.71 ms. The two paths apply the same
lines and retain the same source and destination. Treat radius three
as a separate comparison.

### FFT · 512³ real single-precision round trip through .NET

| Layout | Forward ms | Inverse ms | Peak RSS MiB |
|---|---:|---:|---:|
| Direct spectral planes | 792.9 (791.4–793.0) | 827.7 (827.2–828.0) | 565.0 (564.2–567.6) |
| Extra contiguous batch | 805.5 (804.2–809.1) | 839.8 (837.8–859.2) | 1080.2 (1080.2–1080.3) |

All 24 round trips from six fresh processes gave the same output
digest and relative L2 error 2.782 × 10⁻⁷. The 515.2 MiB peak difference
agrees closely with removing the 514 MiB batch. Direct processing
saved 1.6% forward and 1.4% inverse time by median. The earlier series
had the opposite small timing difference. Use the repeatable memory
effect as evidence and avoid claiming a general FFT speed advantage.
Both layouts have substantial spectral storage proportional to depth.
The new series uses the published NuGet package, 38 KiB reusable
numerical scratch and either 16 KiB for the direct plane table or no
plane table. Managed allocation during warm calls was zero on the
calling thread. See the [package hashes](raw/fft.sha256) and
[round-trip checks](raw/checks.csv).

## A · Same convolution, same work and simultaneous memory peaks

All 280 primary processes passed. At each depth every route and launch
had the same ordered checksum, including depth 35 with short groups.
Each launch executed four timed sweeps plus a full analytical check.
All sweeps had zero Rust heap requests. Every input plane was generated
exactly once per sweep.

| Depth | Route | Sweep ms | Numerical ms | Packing ms | Mvox/s | Pixel MiB | Peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | Volume | 393.3 | 282.0 | 0 | 341.2 | 1024 | 1025.6 |
| 512 | List | 395.5 | 282.8 | 0 | 339.4 | 1024 | 1027.6 |
| 512 | Borrow 1 | 391.2 | 280.4 | 0 | 343.1 | 4 | 5.6 |
| 512 | Pack 1 | 438.7 | 281.2 | 46.0 | 305.9 | 7 | 8.6 |
| 512 | Borrow 32 | 392.0 | 281.3 | 0 | 342.4 | 66 | 67.8 |
| 512 | Pack 32 | 413.6 | 281.1 | 20.6 | 324.5 | 100 | 101.8 |
| 1024 | Volume | 787.0 | 564.6 | 0 | 341.1 | 2048 | 2049.6 |
| 1024 | List | 790.8 | 567.5 | 0 | 339.4 | 2048 | 2053.6 |
| 1024 | Borrow 1 | 783.9 | 561.7 | 0 | 342.4 | 4 | 5.6 |
| 1024 | Pack 1 | 879.2 | 562.5 | 93.7 | 305.3 | 7 | 8.6 |
| 1024 | Borrow 32 | 784.5 | 562.4 | 0 | 342.2 | 66 | 67.8 |
| 1024 | Pack 32 | 826.0 | 562.0 | 42.3 | 325.0 | 100 | 101.8 |

Pixel MiB is the peak logical payload, excluding descriptors. Timers
are summarised independently. Do not sum medians. Use the complete
[plot points](summary/throughput-rss.csv) for all 14 settings and
their ranges, with logarithmic RSS if useful.

![Complete sweep throughput against peak RSS for two depths](summary/throughput-rss.svg)

Triangle tips mark the resident medians. Vertical lines span the
minimum and maximum process throughputs. The five RSS peaks for each
setting spanned at most 0.016 MiB at these depths.

* **Resident layout.** The list and volume have nearly identical median
  time. The volume/list sweep ratios are 0.9945 and 0.9951 for the large
  depths. Both keep every pixel. Treat this as a separate matched
  convolution result from the historical layout table.
* **Streaming.** Borrowing one plane of output at a time has the highest
  median throughput at both large depths and every tested feasible
  [budget](summary/budgets.csv). Larger borrowed groups have similar
  medians and overlapping ranges. There is little evidence that one
  particular group is intrinsically faster. The single-plane case
  requires the least storage. Doubling depth doubles resident payload
  and leaves the window payload unchanged.
* **Packing.** With one plane per call, packing copies 1534 or 3070 MiB
  per sweep and adds about 12% to wall time at both depths. For groups
  of 32 those payloads fall to 542 and 1086 MiB. The numerical times
  remain close. Counting complete sweeps exposes the cost of staging.
* **Host load.** The first 84 large launches are archived separately
  because competing jobs were closed during the initial run. One
  preliminary process coincided with system swapping. The five fresh
  launches per configuration include all subsequent timing variation.
  No swap-outs were observed during these primary A launches. For
  example, the 1024-plane packed q=1 sweep median is 879 ms and
  process medians range from 878 to 1245 ms. Differences of a few
  percent are descriptive. No process had exclusive use of the CPU.

## Extended B · Separate 256³ controls

All 48 pilot processes passed. Each timing is in **seconds** for one
complete resident volume. Keep these out of the five-case statistic.
The launch ranges and native peak RSS are in the matrix under pilot.

| Operation and input | Rust s | ITK s | NumPy/SciPy s | MATLAB s |
|---|---:|---:|---:|---:|
| 5³ median, ramp | 2.492 | 7.810 | 14.613 | 47.556 |
| 5³ median, uniform | 5.021 | 35.240 | 36.251 | 67.606 |
| Labels, ramp | 0.0664 | 0.0606 | 0.1466 | 0.1768 |
| Labels, uniform | 0.2064 | 0.7822 | 0.3804 | 0.4014 |

* The exact median agrees with sorting all votes, faces included.
  The Rust advantage over ITK grows from 3.13× on the ramp to
  7.02× on the uniform image. Do not extrapolate these ratios
  to multithreaded or streamed application benchmarks. Even this
  pilot needed roughly 80 minutes sequentially. A corresponding
  512³ sweep would process eight times as many output neighbourhoods.
  It is deferred. No 512³ median timing is inferred.
* The component-count contrast is substantial. The ramp has 19
  components and the uniform case 285,722. ITK wins on the ramp.
  Rust wins on the uniform case. Different provisional label patterns
  and memory traffic are plausible explanations, untested here.
  The comparison checks the full partition, allowing independent
  choices of ID. In particular MATLAB materialises Double labels,
  so this is not a fixed-output-byte benchmark.

## Extended B · Six-neighbour labeling at 512³

All 24 launches passed the full background and component-bijection checks.
Each cell gives **seconds / peak MiB** as separate medians of three launches.

| Input | Components | Rust | ITK | SciPy | MATLAB |
|---|---:|---:|---:|---:|---:|
| Ramp | 38 | 0.528 / 648 | 0.445 / 742 | 1.115 / 791 | 1.416 / 2034 |
| Uniform | 2,287,974 | 1.657 / 681 | 6.271 / 2409 | 3.046 / 1261 | 3.256 / 2301 |

The ranking reversal persists at the larger size. ITK took 16% less
time than Rust on the ramp. On the uniform mask Rust took 46% less
time than SciPy, the fastest alternative. The two masks differ in
foreground density and spatial structure as well as object count.

At this size Rust reserves a 128 MiB source, 512 MiB of labels and
a 256 MiB plus four-byte parent table. Only entries reached by the
labeling pass need to be touched. The RSS figures do not represent a
safe allocation budget. All four tools produce full resident labels.

## D · Algorithmic controls

### Traversal

[Matched launch ratios](summary/traversal.csv) and [independent
counters](raw/lookup-counts.csv). Five launches per binary. Input
32 × 256 × 256, output 17 × 129 × 129. Times are medians in
**milliseconds per trilinear resize**. Counts are calls to view_at
per operation, including the dense case.

| Layout | Release ms | Per-tap ms | Release lookups | Per-tap lookups | Paired time ratio (range) |
|---|---:|---:|---:|---:|---:|
| Dense | 1.955 | 29.458 | 8,772 | 2,263,120 | 15.04 (14.73–15.33) |
| Independent planes | 1.896 | 15.980 | 8,772 | 2,263,120 | 8.43 (8.36–8.44) |
| Uneven slabs | 2.048 | 43.971 | 8,772 | 2,263,120 | 21.47 (21.44–21.51) |
| X split | 3.026 | 22.037 | 17,544 | 2,263,120 | 7.28 (7.25–7.44) |

* Resolving the owner once for each of the four source rows or each
  row fragment explains a substantial part of the layout effect.
  This changes borrowing, indexing and compiler opportunities together.
  A lookup count alone cannot predict runtime. The width-128 controls
  also find the largest relative benefit on uneven slabs.
* Replacing direct indexing of uniform slabs with binary search gives
  a 1.10 median time ratio on separate planes at width 256, with a
  wide range (1.09–2.22). Recomputing the Y and Z interpolation
  fractions increases source-level coordinate evaluations from 287,289
  to 853,067 but gives a 1.000 time ratio there. Compiler reuse is
  possible. No independent timing benefit is established for that change.
* The shear control has a different result. Disabling reuse of the two
  plane owners raises the time on uneven slabs by a factor of 2.18
  (2.13–2.24). It **reduces** time on the dense input by about 12%
  despite increasing owner lookups from 1 to 565,795. This is a
  performance trade-off to investigate across CPUs. All outputs matched
  the independent references. No production changes were made.

### Acquired Float32 volume

[EMD-5880](https://www.ebi.ac.uk/emdb/EMD-5880) contains 11,239,424
Float32 samples, 3,269,658 of them +0, no negative zeros, NaNs or
infinities. The finite range is approximately −1.169 to 2.977.
[Input digests](raw/acquisition.csv) identify this specific file.
The complete 5³ median matched full sorting on every route.
Warm median times were 2.471 s for the volume, 2.469 s for a
resident list, and 2.472 s for 224 clipped calls. All retain the
full source and result. This comparison tests layout and granularity.

| Region | Outputs | Pivot hits | Mean survivors on a miss | Maximum |
|---|---:|---:|---:|---:|
| Interior | 10,648,000 | 65.09% | 35.84 | 86 |
| Two-voxel edge | 591,424 | 96.48% | 50.93 | 86 |

See [exact counts](raw/pivots.csv) and [regional summaries](summary/pivots.csv).
Edge votes include zero exterior. The data also have many exact zeros.
High hit rates on this reconstruction should not be generalised to
unmasked acquisitions. The distribution of surviving vote counts is
conditional on missing all four pivots. It excludes direct pivot hits.

### Replication limits

This host is Apple M1 arm64. No native x86-64 Linux runner was available.
The [Linux script](linux.sh) passed a shell syntax check. The resident
summary code was exercised with historical Mac CSVs. The native Linux
builds and paired measurements remain unverified. No emulated numbers
or CI installation checks are used as performance evidence.
