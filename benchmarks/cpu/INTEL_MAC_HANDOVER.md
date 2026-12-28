# Intel Mac handover to the M1 coordinator

28 December 2026 · Core i5-5287U · macOS 12.7.6 · one worker on AC power

**Follow-up.** The [fixed-group results](CPU_REVIEW.md) now cover all
four hosts. At 1,024 points four signals slowed the Intel plane case,
while 16 improved it at the cost of more scratch and slower dense calls.
The [image trial command](README.md#x86-64-image-trials) now covers
packed counts and maximum alongside the updated 512-point public plan.

**Recommendation from the Intel Mac.** Prioritize the Z transfer experiment
if independent planes are common in the target workload. For a smaller
image experiment, start with packed counting.
The strongest Intel finding is the cost of processing independent planes
in a 1,024-point Z FFT. The most reproducible image opportunity is counting
packed bits. These are separate decisions. The AMD experiment at length
512 can provide a common benchmark driver for the Intel investigation.

## Intel evidence by process

I recomputed the following medians from the [Intel sweep raw visits](../results/cpu/macos-i5-5287u-fbcd91e/20261228T143412724037Z/raw.csv).
Each column is a separate shipping process. Each cell is the median of
seven measured visits after dividing elapsed time by call count.
The Z transforms use 1,024 planes and 4,099 signals.

| Case | Process 1 | Process 2 | Process 3 | Process 4 |
|---|---:|---:|---:|---:|
| Dense forward (ms) | 17.86 | 22.57 | 22.89 | 19.69 |
| Separate planes forward (ms) | 40.68 | 45.62 | 45.88 | 39.92 |
| Dense inverse (ms) | 17.87 | 22.02 | 22.75 | 18.51 |
| Separate planes inverse (ms) | 40.74 | 46.79 | 46.05 | 40.03 |
| Packed count, 512 × 1,024 (µs) | 3.74 | 3.74 | 3.74 | 3.75 |

Across this sweep and the [first Intel run](../results/cpu/macos-i5-5287u-e2fca26/20261228T140620290163Z/raw.csv),
native packed counting beat shipping in all eight paired launches.
For the plane maximum, the latest shipping/native time ratios were
0.70, 2.11, 1.34 and 2.43. The direction changed even within one run.

## Context for comparison on M1

Start with the [four-machine comparison](../results/cpu/fft-fbcd91e.md).
The three x86 sweeps used `fbcd91e` and Rust 1.101.0. The M1 used
`9789224` and Rust 1.100.1. Only saved results changed between revisions.
Each directory below includes the host settings, raw visits and summary.

| Machine | Archived baseline | Question for the next report |
|---|---|---|
| [Intel Mac](../results/cpu/macos-i5-5287u-fbcd91e/20261228T143412724037Z/) | 162 cases | Can smaller transfers reduce the cost of separate planes at 1,024? |
| [Windows Ryzen](../results/cpu/windows-4800hs-fbcd91e/20261228T144050760169Z/) | 162 cases | Does the [fixed-length experiment](WINDOWS_HANDOVER.md) resolve the 512 slowdown? |
| [Linux EPYC](../results/cpu/linux-epyc7643-fbcd91e/20261228T143523865254Z/) | 162 cases | Does the Ryzen result reproduce with the same driver and plan settings? |
| [Apple M1](../results/cpu/macos-m1-9789224/20261228T145435341833Z/) | 162 cases | Does any proposed shared change affect the [NEON path or row placement](../fft/m1/groups.md)? |

These links point to baselines. The experiments below remain open.
For each incoming result, record the revision, toolchain, flags, power
settings, driver and raw data link. Compare paired times within each host.
Keep a missing measurement marked open. The [earlier Intel run](../results/cpu/macos-i5-5287u-e2fca26/20261228T140620290163Z/)
covers 38 image cases only. Across the newer Intel image sweep the median
slowest/fastest process ratio was 1.20, so repeat small or inconsistent gains.

## 1. Separate the Intel plane penalty from the AMD length effect

Shipping forward complex Z FFT, 4,099 signals, milliseconds per call.
The last column compares separate planes with dense storage at fixed length.

| Host | 512 dense / planes | 1,024 dense / planes | 1,024 planes ÷ dense |
|---|---:|---:|---:|
| Intel Mac | 11.63 / 12.85 | 21.13 / 43.15 | 2.04× |
| Ryzen | 15.36 / 15.69 | 15.36 / 17.88 | 1.16× |
| EPYC | 10.16 / 10.64 | 9.62 / 10.48 | 1.09× |
| M1 | 4.03 / 5.78 | 11.88 / 18.53 | 1.56× |

On Intel the fastest separate-plane forward launch took 39.92 ms and the
slowest dense launch took 22.89 ms. The inverse medians were 43.39 and
20.26 ms respectively. StackProcessing can supply independently allocated
planes, so preserve those borrows and include all transfers in the timing.
Cache or address translation pressure could explain the gap. The sweep
does not establish the cause.

Reuse the [Windows protocol](WINDOWS_HANDOVER.md#experiment) on Intel.
At 1,024 compare the [current group of eight](../../crates/chunkprocessing-fft/src/portable.rs)
with forced eight and four. With the recorded 8 KiB plan scratch, four
would reduce active scratch from 72 to 40 KiB. Verify the plan query.
At 512 compare the default 16 with 16, eight and four for the AMD comparison.

Hold the plan, addresses and scratch base fixed within each comparison.
Test both layouts, both directions and the tail. Time the complete call,
then isolate transfer and transform costs. If placement appears important,
repeat with fresh allocations. Check the effect on a real 3D workload
before prioritizing a shared change. The isolated Z penalty does not
predict a twofold improvement in an entire volume.

## 2. Investigate packed counting before broader image tuning

The table gives paired shipping time divided by native time
(`shipping_over_native`). Above 1 means the native build was faster.
Whole-build targeting changes multiple instructions and loop choices.

| Case and shape | Intel Mac | Ryzen | EPYC | M1 |
|---|---:|---:|---:|---:|
| Packed count, 512 × 1,024 | 1.68 | 1.33 | 1.29 | 1.00 |
| Packed threshold and count, 512 × 1,024 | 1.24 | 1.29 | 1.18 | 0.99 |
| UInt16 maximum on planes, 5 × 256 × 512 | 1.72 | 1.68 | 1.43 | 1.01 |
| UInt16 to UInt8 stretch, 512 × 1,024 | 1.10 | 1.08 | 1.04 | 1.00 |
| Float32 median, 128 × 128 output | 1.11 | 0.82 | 1.04 | 1.02 |

- **Packed count.** Intel took 3.74 µs shipping, 2.22 µs with AVX2,
  2.24 µs with AVX2 and FMA, and 2.23 µs native. The earlier Intel
  shipping/native ratio was 1.61. Inspect the generated code for the
  [existing POPCNT loop](../../crates/chunkprocessing/src/types/binary.rs).
  Compare independent accumulators and unrolling against the existing
  loop before trying AVX2. Check tails, exact counts and zero extra
  storage. Measure the combined threshold and count separately. Saving
  about 1.5 µs on an already packed mask may matter little in a full pipeline.
- **UInt16 maximum.** Both AMD hosts support an isolated AVX2 trial.
  Intel's plane ratio changed from 0.92 to 1.72 across runs, with a
  1.60 slowest/fastest shipping ratio in the latter. Repeat dense and
  plane cases at fixed addresses before relying on an Intel gain.
- **Defer broader tuning.** The Ryzen Float32 median slowed down under
  native targeting. Intel shipping already achieved 30.85× and 22.78×
  over portable for five- and three-tap Float32 X passes at 256 × 512.
  Keep the existing dispatch and generic package target.

## Suggested decision criteria for M1

For each candidate, report **adopt, repeat or defer** with the supporting
machines, absolute time saved, paired ratios and ranges, active scratch,
reserved capacity, allocations and correctness results. Rank by expected
StackProcessing workload benefit and memory cost. If the hosts disagree,
identify the specific layout or length that needs another measurement.

Use the [probe protocol](README.md#protocol) and [numerical criteria](../../spec/numerics.md).
Retain first visits, warm-ups and seven timed visits in four fresh processes.
Require exact image fingerprints, zero timed allocations and unchanged
borrowed layouts. For FFT require finite relative L2 error below `2e-5`,
repeatable fingerprints and bitwise agreement between dense and separate
planes within each method. Investigate any change from the default before
recommending it. Keep the safe fallback and existing consumer behavior
while these benchmark experiments are pending.
