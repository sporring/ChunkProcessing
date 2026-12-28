# M1 strided FFT group-size control

## Protocol

Hold the signal length, input, active width, addresses and scratch base fixed.
Force four or sixteen simultaneous signals through the same NEON implementation
and include grouped RustFFT as a reference. Use the CPU probe's deterministic
complex samples. Include dense and independently allocated storage. At widths
2047–2049 also compare rows starting at a single page offset with rows staggered
by 128 bytes, using the same backing buffers. These diagnostic placements
are outside the timed region. Record distinct row-start offsets modulo the
host page size. Count active scratch separately from the one-axis plan's
worst-case reservation.

Check all forward values against the independent Float64 reference and all
inverse outputs against the original input with relative L2 below 2e-5.
Require identical Float32 bits between NEON groups in both directions and
zero allocations during execution. Preserve first and warm-up visits. Rotate
three methods over six measured visits per launch, take the median within
each launch and then across three fresh AC-powered processes. Compare both
directions separately. No plan construction, resets or checks inside timings.

## Public plan results

Apple M1, macOS 26.7.4, rustc 1.100.1, RustFFT 6.4.1. Single worker,
release build, default target, local development sources based on 1177ceb2,
28 December 2026. Each signal is a **512-point** complex FFT. The width
counts simultaneous signals. There is no FFT of length 2047 in this test.

[Earlier sweep](cpu-sweep.csv) and [updated sweep](cpu-grouped.csv),
median milliseconds for forward / normalized inverse. These are separate
runs with four launches per build. Each launch contributes its median over
seven calls after first and warm-up calls. The RustFFT column uses the
updated sweep with ChunkProcessing CPU dispatch off.

| Layout | Signals | Earlier plan (ms) | Updated plan (ms) | Grouped RustFFT (ms) |
|---|---:|---:|---:|---:|
| Independent planes | 1023 | unmeasured | 0.80 / 0.80 | 1.13 / 1.13 |
| Independent planes | 1024 | unmeasured | 0.79 / 0.79 | 1.12 / 1.12 |
| Independent planes | 1025 | unmeasured | 0.78 / 0.78 | 1.16 / 1.16 |
| Independent planes | 2047 | 4.14 / 4.04 | 2.67 / 2.59 | 3.02 / 2.66 |
| Independent planes | 2048 | 2.62 / 2.59 | 2.71 / 2.61 | 3.02 / 2.65 |
| Independent planes | 2049 | 1.60 / 1.61 | 1.62 / 1.60 | 2.35 / 2.35 |
| Dense | 2047 | 3.07 / 2.95 | 2.07 / 2.05 | 2.40 / 2.38 |

At 2047 on independent planes, forward time fell by 35.6% and inverse
time by 35.9%. Forward launch medians ranged from 4.09–4.20 ms before
and 2.59–2.71 ms after. For the other widths in common, the largest
increase was 3.4% forward at 2048 signals per plane. Its launch ranges
overlapped (2.61–2.68 and 2.57–2.74 ms), with unchanged staging.
All 48 common default cases retained their output fingerprints and
workspace queries. The updated sweep verified 60 cases across three
profiles, 6,480 timed transforms, zero execution allocations and a maximum
relative L2 below 2.44e-7.

## Why 2047 slowed down

The [fixed-address control](groups.csv) changes transfer grouping inside
the engine. The public plan validation is outside this comparison.
Times are milliseconds for forward / inverse at 512 points.

| Signals | Storage | Distinct page offsets | Four signals (ms) | Sixteen signals (ms) |
|---|---|---:|---:|---:|
| 2047 | Independent planes | 1 | 3.97 / 4.14 | 2.58 / 2.63 |
| 2048 | Independent planes | 1 | 4.15 / 4.28 | 2.61 / 2.63 |
| 2049 | Independent planes | 4 | 2.78 / 2.84 | 1.58 / 1.66 |
| 2047 | Dense | 512 | 2.96 / 3.05 | 2.06 / 2.13 |
| 2047 | Forced page alignment | 1 | 4.06 / 4.17 | 2.58 / 2.70 |
| 2047 | Staggered | 128 | 1.90 / 2.02 | 1.60 / 1.62 |
| 1023 | Independent planes | 2 | 1.59 / 1.61 | 0.79 / 0.81 |
| 257 | Independent planes | 8 | 0.23 / 0.23 | 0.19 / 0.19 |
| 257 | Dense | 512 | 0.19 / 0.20 | 0.21 / 0.21 |

At 2047 the old cutoff forced 512 walks of the row list in each direction
of transfer. Sixteen-signal staging takes 131 walks (127 full groups,
three four-signal groups and one padded vector). Both perform 512 sets
of four-lane butterflies. Forcing four at 2048 reproduces the slowdown
even though there is no tail. This isolates the cost of the cutoff.

A second effect explains the remaining gap to 2049. One page is 16,384
bytes on this machine. All 512 naturally allocated rows had the same
offset modulo the page at 2047 and 2048. Forcing identical offsets at
2049 brought sixteen-signal forward time back to 2.59 ms. Staggering
the starts at 2047 lowered it to 1.60 ms. These measurements establish
sensitivity to placement. They cannot identify a particular cache or
TLB event. The library imposes no placement requirement.

At both specialized lengths, a variable-width axis now uses sixteen
signals from width 256 for one row per block, or 1024 otherwise. Among
newly widened independent-plane cases every measured median improved
by at least 14%. Narrow dense rows can lose speed, as at 257, so the
same cutoff would be inappropriate there. These are conservative M1
choices, with no claim of an optimal crossover for arbitrary slabs or
other machines. The two paths agreed bit for bit across all 13,248
diagnostic calls with zero allocations and relative L2 below 1.41e-7.
The active scratch at 512 × 2047 rises from 16 to 64 KiB inside the
existing 64 KiB reservation. Fixed-volume plans keep the original
workspace query and traversal. No extra storage or padding in clients.

## Reproduction

Use an Apple Silicon Mac with AC power, Low Power Mode off, Rust,
Python 3.11+ and NumPy. Use a fresh release build to select exactly
one copy of each Rust dependency. Run from the repository root.

```sh
base="$(mktemp -d)"
cargo build --locked --release -p chunkprocessing-ffi --target-dir "$base/build"
python3 -B benchmarks/fft/groups.py "$base/build/release" "$base/data"
bash benchmarks/cpu/macos.sh --fft-only --sweep --out "$base/sweep"
```

The two directories retain raw calls and launch metadata. Their
`summary.csv` files correspond to `groups.csv` and `cpu-grouped.csv`.
The original `cpu-sweep.csv` remains the pre-change baseline.
