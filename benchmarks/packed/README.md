# Packed bits between binary morphology passes

**Try this in StackProcessing for multi-pass opening and closing.** A chain
can amortize packing once on entry and unpacking once on exit. Keep UInt8
0/1 and NumPy bool at the boundaries. Both occupy one byte per sample.
The [earlier single-line control](../operators/README.md#packed-mask-control)
still argues against converting around each individual pass.

The original safe Rust prototype remains the control. The development
[API](../../docs/API.md#packed-binary-images) now includes packed operations.
Both use StackProcessing's ordered approximation
and zero exterior at each pass. The measurements do not establish equivalence
to a qim3d footprint or a spherical structuring element.

## Experiment

One worker on Apple M1, release build with default target features.
[Host and timestamps](results/host.txt) include AC and Low Power Mode
checks before and after each timing process. The revision identifies
the byte library. The prototype is in this directory.

* [Timing driver](main.rs) generates a deterministic textured mask and
  independent UInt16 planes. Each threshold uses ≥ 31001, including ties.
  Each batch starts with poisoned output and must finish with every byte
  equal to the byte kernel reference. Zero Rust heap allocations are
  required inside the timer. Plans, rings, test inputs, verification
  and storage for the final results are outside it.
* [Streaming driver](stream.rs) pulls the same passes in the same order
  for both representations. Each stage retains the largest clipped
  Z window needed by its consumer. Each source plane enters once.
  The fixture keeps all inputs and outputs for verification. The streaming
  budget counts one source, one sink and the measured ring capacities,
  including the final packed plane for decoding. It excludes descriptors,
  process overhead and any extra host queueing.
* [Word kernels](bits.rs) use 8 × ceil(width/64) bytes per row.
  Increasing X uses low bits first. Shifts carry across words within
  a row only. Padding is zeroed on every pass. The small direction table
  mirrors four radii from the library. [Tests](tests.rs) check individual
  directions and complete chains against byte passes, including a separate
  full-volume execution, physical edges, singleton axes and partial words.
* Five processes each use one warm-up and six measured rounds per case,
  rotating six routes through every position. Each duration is batch time
  divided by calls. Times are medians of process medians. Speedups are
  medians of paired process ratios, so may differ slightly from ratios of
  the displayed times. See [protocol](protocol.md), [summary](results/summary.csv)
  and raw launches [1](results/1.csv), [2](results/2.csv), [3](results/3.csv),
  [4](results/4.csv), [5](results/5.csv).

## Results for 32 × 1024 × 1024

Both routes start and finish with byte masks. The packed time includes both
conversions. Times are milliseconds per complete volume. Payloads are MiB.

| Filter | Radius | Passes | Bytes ms | Packed ms | Speedup (range) | Byte payload | Packed payload |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dilation | 1 | 3 | 2.71 | 2.59 | 1.05× (1.02–1.07) | 5 | 2.625 |
| Erosion | 2 | 3 | 8.76 | 3.40 | 2.57× (2.54–2.58) | 7 | 2.875 |
| Opening | 1 | 6 | 5.63 | 3.06 | 1.84× (1.80–1.97) | 9 | 3.125 |
| Dilation | 3 | 7 | 11.58 | 3.81 | 3.01× (2.98–3.19) | 14 | 3.750 |
| Opening | 3 | 14 | 26.94 | 5.53 | 4.92× (4.66–4.96) | 27 | 5.375 |
| Closing | 5 | 26 | 45.97 | 7.67 | 5.96× (5.85–6.12) | 47 | 7.875 |

Pass count alone is insufficient. The first two filters use three lines
each, but the second uses four taps per line instead of two. With packed
endpoints already available (`retained`), opening at radius 3 took 3.31 ms
and 3.375 MiB. Those numbers omit both conversions. A width of 1025
requires 17 words per row. Opening on 32 × 257 × 1025 still achieved
4.14× with both conversions. At 128², increasing depth from 16 to 128
and 1024 left the opening payload at 432 KiB for bytes and 86 KiB for
the packed route.

### Starting from UInt16

These timings include thresholding and end at a byte result. Direct
comparison into bit positions was costly on M1. Using the production
threshold on at most 1024 pixels at once and immediately packing those
bytes was faster across these cases. This adds 1 KiB of stack scratch.

| Filter | Radius | Byte ms | Direct bits ms | Blocked ms | Blocked speedup |
|---|---:|---:|---:|---:|---:|
| Dilation | 1 | 4.09 | 7.12 | 3.41 | 1.22× |
| Erosion | 2 | 10.28 | 7.99 | 4.20 | 2.46× |
| Opening | 1 | 7.19 | 7.61 | 3.83 | 1.87× |
| Dilation | 3 | 13.74 | 8.42 | 4.60 | 3.00× |
| Opening | 3 | 28.45 | 10.00 | 6.26 | 4.54× |
| Closing | 5 | 47.69 | 12.24 | 8.75 | 5.51× |

The blocked route lost slightly on 32 × 64² radius-one dilation (0.98×).
The direct route lost on that filter at every size. Keep the byte path
available for short chains. All 6,930 batches including warm-ups passed
the full result comparison and recorded zero allocations during execution.

### Independent streaming memory control

The [memory driver](memory.rs) generates one input plane at a time
using the same geometric pattern without the threshold noise. The first
byte ring slot doubles as input in the baseline. The packed route borrows
a separate byte plane. Each reuses one byte sink. A [parent process](rss.py)
reads and compares all output bytes and obtains the child's peak RSS via
wait4. These [measurements](results/rss.csv) include process overhead and
exclude the parent. Medians of five fresh processes per route follow.

| Filter | Radius | Byte peak RSS (MiB) | Packed peak RSS (MiB) |
|---|---:|---:|---:|
| Dilation | 1 | 6.58 | 4.19 |
| Opening | 3 | 28.66 | 6.95 |
| Closing | 5 | 48.75 | 9.47 |

## Reproduce

From the repository root, use a fresh destination directory.

```sh
cargo test --manifest-path benchmarks/Cargo.toml --locked --bin cp-packed
sh benchmarks/packed/run.sh target/packed-runs
python3 -B benchmarks/packed/summary.py benchmarks/packed/results
```

The timing executable is portable. The optional RSS script targets macOS
and Linux. The evidence covers one M1, one worker, synthetic data and
linear chains. It excludes host pooling, forks, pinning, interop, I/O
and competing workers. Check those costs in StackProcessing before
selecting a packed path. See the [handover](../../docs/STACKPROCESSING_HANDOVER.md#packed-morphology-trial).

## Whole binary pipeline

A follow-up [Rust driver](pipeline.rs) runs UInt16 ≥ 128, opening radius
3, closing radius 5 and an exact UInt64 foreground count. With unit voxel
volume the result is the object volume. The two morphology plans share a
streaming boundary. The source is a deterministic moving block pattern
with threshold ties. Both the byte sum and word popcount assume canonical
producer output. There is no separate byte validation pass in the timer.

| 32 × 1024², one M1 worker | Median ms | Streaming payload MiB | Speedup over bytes |
|---|---:|---:|---:|
| Bytes throughout | 81.70 | 75.00 | 1.00× |
| Packed within each filter, bytes between operations | 17.41 | 12.25 | 4.65× |
| Packed from blocked threshold through popcount | 11.39 | 11.13 | 7.09× |

Keeping the mask packed across operation boundaries gave another 1.53×
over packing inside each filter. This combines blocked thresholding,
avoiding an intermediate decode and re-encode, and counting packed words.
It does not isolate a speedup for popcount alone. The retained route uses
1 KiB of local bytes during encoding and no full byte mask. The payload
counts one input plane, all ring capacities, the count input plane and
conversion storage. Timing fixtures and verification images are separate.
These figures describe the Rust stream, excluding .NET, storage and forks.

[Five launches](results/pipeline/summary.csv) each include full pixel
verification (round 0), a warm-up (1) and six rotating measurements (2–7).
All 360 calls checked the count and zero allocations. Each route produced
11,347,495 foreground voxels at the largest size. Paired speedups over
bytes were 4.10× at 256² and 6.69× at 257 × 1025. Reproduce with
`sh benchmarks/packed/pipeline.sh target/packed-pipeline`.

## Checked library measurements

The [four-route comparison](results/library/summary.csv) adds the Rust
library's checked threshold, streamed directional passes and count. The
prototype retains its original line implementation. All routes process the
same source. Five independent M1 launches each include a verification round,
one warm-up and eight measured rounds, rotating all positions twice.
All 600 calls agreed on counts and recorded zero heap allocations during
the operation. Every verification round also compared the complete masks.

| Volume ZYX | Byte ms | Prototype packed ms | Library packed ms | Library vs bytes | Library payload MiB |
|---|---:|---:|---:|---:|---:|
| 32 × 256 × 256 | 4.28 | 1.04 | 1.06 | 4.04× | 0.70 |
| 32 × 257 × 1025 | 17.38 | 2.65 | 2.96 | 6.00× | 2.94 |
| 32 × 1024 × 1024 | 81.66 | 11.80 | 11.56 | 7.06× | 11.13 |

Payload matched the prototype in all cases. Width 1025 exposed a roughly
9% paired slowdown against the prototype. The library checks partial-word
padding on every required input row. This comparison does not isolate
that cost. At width 1024 the paired speedup over a byte exchange between
filters was 1.51×. These are Rust timings for the streamed schedule.
A resident call uses a separate packed volume as work storage.

Use `sh benchmarks/packed/pipeline.sh target/packed-library` for the
four-route run. The summary script also accepts the earlier three-route
files. The recorded Git revision identifies the base of the working tree.
The checked kernels were local changes on that base.

As a separate binding check, the resident Python and F# calls on the
32 × 256² fixture agreed on all 32,768 output words and the Rust reference
count of 669,084. The Python threshold used > 127 and .NET used ≥ 128.
No binding timings are inferred from this check.

## Managed fork isolation

The [F# control](fork-control.fsx) uses only managed identity stages.
Copy the six DLLs named by its references from the built StackProcessing
host into an isolated directory here alongside the script. Run a fresh
process per case from that directory.

```sh
dotnet fsi --exec fork-control.fsx all fork
dotnet fsi --exec fork-control.fsx take single
dotnet fsi --exec fork-control.fsx take fork
```

With the consumer trial assemblies from StackProcessing's local build
on 713b95f3, full drain returned 19/19 rentals. Taking one on a single
branch returned 1/1. Taking one pair on the synchronized fork returned
1/3 in three separate runs, still 1/3 after 500 ms. Outstanding counts
may vary with scheduling. No ChunkProcessing assembly or native library
was present. This isolates an independent host lifetime issue. The fix
belongs in the synchronized tee and buffered zipper shutdown path.

## Resident padding checks

On 26 December 2026 we compared `ceaf0e2` with the same code checking
packed tail bits once at each resident entry. Reuse is safe because the
caller lends exclusive output and scratch, and every pass clears its
padding. Public streamed calls still validate every required input plane.
No layout, API or caller workspace change is needed.

[Five paired M1 launches](results/padding/summary.csv) on AC power with
Low Power Mode off, rustc 1.100.1, default release target and one worker.
Each call chain applied opening at radius 3 and closing at radius 5
to a packed 32 × 257 × W volume. Threshold, conversions, checking and
popcount were excluded. Times are milliseconds per chain, median of
the five process medians. Speedup is the median paired ratio, which
can differ from the ratio of the two displayed medians.

| Width | Rust resident before | After | Speedup | Python before | After | Speedup | Rust streamed speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1023 | 2.933 | 2.481 | 1.18× | 2.898 | 2.419 | 1.20× | 1.00× |
| 1024 | 2.299 | 2.214 | 1.02× | 2.241 | 2.159 | 1.04× | 0.98× |
| 1025 | 2.840 | 2.030 | 1.38× | 2.766 | 1.986 | 1.40× | 1.00× |

At width 1024 neither build inspects tail bits. Small differences there
can include code generation and run variability. At width 1025 the Rust
paired ratios ranged from 1.38× to 1.41×. See the summary for narrower
rows, which had more timing variation, and the 32 × 1024² control.
Keep the resident optimization. StackProcessing's streamed interface
cannot assume that a previously seen buffer is still valid.

The [Rust driver](padding.rs) checked all words after both stages
against the byte result and recorded zero heap allocations in all
1,260 chain runs. Scratch is one packed volume for resident execution
(1,118,464 bytes at width 1025), or the sum of input ring capacities
for the two streamed filters. Both routes use separate preallocated
input, opening and closing buffers for verification. The streamed
control retains the opening output between filters. This differs from
the fused pull schedule above. Scratch figures exclude fixtures, local
variables and process overhead. Peak RSS was not measured.

The [Python driver](padding_binding.py) alternated the matched libraries
in the same process, comparing all words against the old build and final
counts against the Rust byte reference. [Raw samples](results/padding/python.csv)
include an excluded warm-up (visit 0) and eight measurements per build,
width and launch. See [Python versions and hashes](results/padding/python-host.txt)
and [Rust build and power log](results/padding/host.txt).
The Rust executable builds warned that local rust-objcopy could not load
libLLVM to strip debug information. Both optimized binaries ran, and
the matched shared libraries built with the toolchain library path set.

To regenerate the historical summary, use the archived five pairs.
To repeat the Python check
build the corresponding release libraries in separate directories as
in the [row cache comparison](../WIDE_MORPHOLOGY.md#reproduce), substituting
`ceaf0e2` and copying `binary.rs` and `binary_morphology.rs` instead of
`array_filters/extended.rs`. Supply those two paths below.

```sh
python3 -B benchmarks/packed/padding_summary.py benchmarks/packed/results/padding
for n in 1 2 3 4 5; do
    python3 -B benchmarks/packed/padding_binding.py "$old" "$new" "$n"
done > target/packed-padding/python.csv
```

## Reusing resident planes

The Rust volume call borrows one packed slice per pass. The streamed call
borrows a checked plane table. Both use a generic plane accessor in the
same kernel. This removes the resident array of 65 slice descriptors
(1,040 bytes of source-level storage on a 64-bit target). It does not
change caller scratch. Erosion includes the center so the high bits
of a partial word stay zero. Only directional dilations with an X shift
can need a separate tail cleanup.

The [driver](padding.rs) measures opening at radius 3 followed by closing
at radius 5, with every output word checked against a byte reference
after each stage. The [runner](padding.sh) compares `0565aea` with the
working tree, compiling the driver at each revision to match the Rust
constructor spelling. It uses standalone `rustc -O` and the default
target, one worker, one initial process for warm-up and eight alternating
pairs of fresh processes. Each process rotates the routes, retains round
zero as warm-up and measures eight rounds. The summary gives medians of
process medians in milliseconds and the median paired baseline/current
time ratio. It checks foreground counts, unchanged scratch and zero heap
allocations. Run from the repository root with a fresh destination.

```sh
sh benchmarks/packed/padding.sh target/packed-sweep
```

On Apple M1 with rustc 1.100.1, AC power and Low Power Mode off, a first
version removing the descriptor table was slower at width 1,025. Keeping
the merge loop out of line, preserving early exits and skipping redundant
tail writes removed that regression. Recheck both aligned and unaligned
widths on other processors and compiler versions.

The [M1 measurements](results/reuse/summary.csv) include [per-process
observations and power readings](results/reuse/). Representative paired
speedups for the complete opening and closing sequence are below.

| Z × Y × X | Resident | Streamed |
|---|---:|---:|
| 32 × 257 × 64 | 2.35× | 1.93× |
| 32 × 257 × 65 | 1.24× | 1.14× |
| 32 × 257 × 1,025 | 1.10× | 1.05× |
| 32 × 1,024 × 1,024 | 1.01× | 1.01× |

The largest case was effectively tied. At width 1,025 all eight pairs
favored the new implementation for both layouts. The comparison includes
both descriptor handling and changes to the packed merge loop.
