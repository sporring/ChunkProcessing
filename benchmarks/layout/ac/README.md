# Apple M1 repeat on AC power · ChunkProcessing v0.1.0

Use the [AC matrix](summary/matrix.csv) for the report's Apple M1
performance tables. The [first campaign](../release/RESULTS.md) remains
available as a sensitivity check. Keep these campaigns separate. Changing
the power source coincided with large changes in some timings. Applying
one multiplier to all operations would misrepresent the measurements.

## What was controlled

Same Mac, binary hashes, input generators, release, one computational
worker, allocations, output checks, warm-up exclusions and per-process
statistics as the [December 23 campaign](../release/README.md).
The [host record](host.txt) shows AC power and Low Power Mode off
at setup. The [power log](power.csv) records the source and charge at
roughly 30-second intervals. Timestamps are UTC. [Selected historical
power records](history.txt) from macOS pmset are in local time (UTC+1).
They show battery use before and during the earlier tests and AC power
before this repeat. They do not establish the power source for every
earlier process. The previous Low Power Mode setting is unknown.

We reran the primary series once, including all launches within it.
We did not repeat the preliminary series with memory pressure.
The order of studies changed. These were consecutive campaigns on
a shared machine, without random assignment of power state. Background
activity, temperature and CPU frequency were not controlled. Infer
sensitivity to the operating conditions from these observations.
An isolated causal estimate would require interleaved power states.

## Matched convolution sweeps

![Matched sweep throughput and process peak memory](summary/throughput-rss.svg)

Each row gives the median of five process medians. Sweep time includes
data generation and consumption. Memory is the median peak RSS of those
processes. Depth is in planes of 512 × 512 Float32 samples. Both window
rows use one output plane per call with up to three input planes.

| Depth | Route | Earlier ms | AC ms | AC Mvox/s | AC peak MiB |
|---:|---|---:|---:|---:|---:|
| 512 | Volume | 393.3 | 248.3 | 540.6 | 1025.6 |
| 512 | List | 395.5 | 246.1 | 545.3 | 1027.6 |
| 512 | Borrow | 391.2 | 244.3 | 549.4 | 5.6 |
| 512 | Pack | 438.7 | 273.9 | 490.0 | 8.6 |
| 1024 | Volume | 787.0 | 491.9 | 545.7 | 2049.6 |
| 1024 | List | 790.8 | 497.8 | 539.3 | 2053.6 |
| 1024 | Borrow | 783.9 | 487.9 | 550.2 | 5.6 |
| 1024 | Pack | 879.2 | 552.1 | 486.2 | 8.6 |

The [full points](summary/throughput-rss.csv) and [budgets](summary/budgets.csv)
show that borrowing one plane gave the highest median throughput at both
large depths, with overlapping ranges for other borrowed group sizes.
Packing one at a time took 12.1% and 13.2% longer than borrowing.
The [volume/list ratio](summary/volume-list.csv) crossed 1 between depths.
The data support comparable performance. The memory difference between
resident and streamed sweeps persisted.

## External comparisons

For the 512³ weighted 3³ Float32 convolution, each implementation took
about 1.6 times as long in the earlier series. This is the separate
external comparison using the release plane API, timed without input
generation or output consumption.

| Implementation | Earlier ms | AC ms | Time saved |
|---|---:|---:|---:|
| Rust | 279.90 | 174.68 | 37.6% |
| MATLAB | 627.59 | 395.01 | 37.1% |
| SciPy | 4115.55 | 2567.81 | 37.6% |
| ITK | 5089.25 | 3167.49 | 37.8% |

For each case use the fastest alternative for time and the lowest-RSS
alternative for memory. The [five-case results](summary/reductions.csv)
retain the two threshold cases, dilation, erosion and convolution.

| Side | Earlier median time saved | AC median time saved | AC median RSS saved |
|---:|---:|---:|---:|
| 256 | 64.30% | 64.62% | 6.11% |
| 512 | 55.40% | 55.78% | 0.74% |

The fastest alternatives remained NumPy with a Boolean destination
for thresholding and MATLAB for the other three cases. ITK had the
lowest competing peak RSS. Rust led by sample median on three of five
cases at 256³ and four at 512³. On random 512³ thresholding Rust took
7.69 ms versus 7.70 ms for NumPy. Their launch ranges overlap for
both inputs at both sizes. Treat the ranking as uncertain.

## Storage controls

At 512³, [rolling morphology](summary/morphology.csv) saved 49.3–49.7%
of peak RSS compared with full intermediates. At radius one it also took
5.6% less time for dilation and 5.3% less for erosion. In the first
series, those time differences were close to zero. Radius-three dilation
saved 8.6% in the repeat.

| 512³ real FFT via .NET | Earlier forward ms | AC forward ms | Earlier inverse ms | AC inverse ms | AC peak MiB |
|---|---:|---:|---:|---:|---:|
| Spectral planes | 792.9 | 498.0 | 827.7 | 531.4 | 564.0 |
| Extra batch | 805.5 | 514.6 | 839.8 | 547.5 | 1080.6 |

The 516.6 MiB peak difference is consistent with the 514 MiB
spectral batch. The direct plane layout used about 3% less time in
both directions on AC. The most reproducible effect is the memory saving.

## Additional resident comparisons

Medians in **seconds** per complete operation. Each cell represents three
fresh processes, each with six retained calls following one warm-up.
These are separate from the five cases above.

| Operation | Side | Input | Rust | ITK | SciPy | MATLAB |
|---|---:|---|---:|---:|---:|---:|
| 5³ Float32 median | 256 | Ramp | 1.525 | 4.781 | 8.927 | 29.055 |
| 5³ Float32 median | 256 | Uniform | 3.074 | 21.430 | 22.074 | 41.157 |
| Six-neighbour labeling | 256 | Ramp | 0.0407 | 0.0377 | 0.0901 | 0.1102 |
| Six-neighbour labeling | 256 | Uniform | 0.1260 | 0.4887 | 0.2339 | 0.2492 |
| Six-neighbour labeling | 512 | Ramp | 0.327 | 0.277 | 0.687 | 0.888 |
| Six-neighbour labeling | 512 | Uniform | 1.017 | 3.851 | 1.846 | 2.038 |

The median speedups over ITK were 3.14× and 6.97×. Full sorting
verified all median destinations. For labels, ITK was fastest on the
ramp and Rust was fastest on uniform input at both sizes. All tools
produced the same foreground partitions as the independent flood fill.
The different output types and workspace requirements remain as in the
[first study](../release/README.md#extended-b--separate-pilots).

## Traversal

The [traversal tables](summary/traversal.csv) show median paired ratios
for five matched launch blocks. At width 256, resolving each interpolation
sample separately took 21.56 times the release time on uneven slabs
(earlier 21.47). Release time fell from 2.048 to 1.272 ms. Disabling
shear owner reuse still increased time on uneven slabs by a factor
of 2.12 and reduced it by about 6% on dense data. This leaves the same
layout-dependent trade-off. The timed code excludes diagnostic counters.

## Acquired Float32 reconstruction and verification

On the same 224³ [EMD-5880 input](../release/README.md#d--additional-controls),
the 5³ median took 1.517 s on a dense volume, 1.519 s on independent
resident planes and 1.517 s on clipped lists. The earlier series took
about 2.47 s for all three. Every result agreed with full sorting and
the diagnostic pivot counts were identical. The system load average
was elevated at the start of this stage. Avoid interpreting millisecond
differences as evidence for one layout.

All 553 launches across 137 settings passed. The [checks](raw/checks.csv)
are identical to the earlier set when joined on run ID. The 3,544
observations include excluded calls. The separate traversal study
has 7,800 observations and 120 counter records. All 168 power samples
reported AC, with no gap longer than 31 seconds. The system recorded
no swap-outs during the 553 measured child lifetimes. Swap-ins and
page-outs did occur. No native x86-64 or external 512³ median
measurement was added to this repeat.
## Using the comparison

Run from the root of the repository or the extracted companion archive.
Summary generation and verification need only the Python 3.12 standard
library. The figure is regenerated from the two plot CSVs.

```sh
dir=benchmarks/layout/ac
shasum -a 256 -c "$dir/SHA256SUMS"
python3 -B benchmarks/layout/release/verify.py
python3 -B "$dir/compare_power.py" --check
```

Omit `--check` to rewrite the AC summary. [comparison.csv](summary/comparison.csv)
identifies a metric per row. Use sweep_ms for total A time, call_ms for
numerical time or FFT forward, inverse_ms for FFT inverse and pack_ms
for staging. The suffixes lo and hi give the smallest and largest
process medians. Time saved is 100 × (1 − AC / earlier), positive for
shorter AC times. [Traversal comparisons](summary/traversal-comparison.csv)
use microseconds. The matched campaigns reuse run IDs within distinct
directories. Include the campaign in any combined key. Keep the
[separate pilot cases](summary/matrix.csv) out of the five-case statistic.

For new measurements use the [release procedure](../release/README.md#reproducing-the-runs)
with a fresh CP_RAW directory. Keep the archived folders unchanged.
To repeat the monitoring, copy watch.py into that fresh directory and
run it with Python before starting the measurements. Create an empty
file named stop beside the copied script after all measurements. Wait
for the final reading. The serial order here was matched sweeps,
FFT, external comparisons including morphology controls, 256³ and
512³ pilots, traversal, then the acquired image. Existing executables
and the NuGet payload were checked against the first campaign's hashes.
The inputs were regenerated and checked against the original digests.
Each child ran once per scheduled launch. See [diagnostic timestamps](diagnostics.txt)
for the traversal and acquired-image stage boundaries in UTC.
