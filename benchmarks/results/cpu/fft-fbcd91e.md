# CPU sweep on four machines, 28 December 2026

The [probe](../../cpu/README.md#protocol) ran on clean checkouts. The
three x86-64 hosts used `fbcd91e` with Rust 1.101.0. The M1 used
`9789224` with Rust 1.100.1. Only the three sets of results changed
between revisions. The links below lead to each run's metadata, raw
observations and summary.

| Host | Options |
|---|---|
| [EPYC 7643, Linux](linux-epyc7643-fbcd91e/20261228T143523865254Z/) | `--sweep --fma-control --store epyc7643` |
| [Ryzen 7 4800HS, Windows](windows-4800hs-fbcd91e/20261228T144050760169Z/) | `--sweep --fma-control --store 4800hs` |
| [Core i5-5287U, macOS](macos-i5-5287u-fbcd91e/20261228T143412724037Z/) | `--sweep --fma-control --store i5-5287u` |
| [Apple M1, macOS](macos-m1-9789224/20261228T145435341833Z/) | `--sweep --store m1` |

All four summaries were recomputed from 104,976 raw observations including
first and warm-up visits. All timed calls reported zero allocations.
The 102 image cases agreed across machines on fingerprints and scratch.
For all 60 FFT cases the maximum relative L2 error was 2.59 × 10⁻⁷ or
less against a limit of 2 × 10⁻⁵. Dense and independent Z outputs
matched bitwise within each build. The three x86 shipping builds shared
all 60 FFT fingerprints. The M1 fingerprints differed, within tolerance.

## Real 3D FFT

Single-worker time in milliseconds, forward / normalized inverse.
Each value is the median of four process medians, seven calls per
process after first and warm-up calls. Use `fft_xyz_forward` and
`fft_xyz_inverse`, `shipping_ns` divided by 10⁶. These thin volumes
exercise the long Y and Z axes. The manuscript's cubic volumes are
[separate experiments](../../fft/m1/report/README.md).

| Host | 256 × 256 × 16 (ms) | 512 × 512 × 16 (ms) |
|---|---:|---:|
| EPYC | 3.27 / 3.86 | 21.37 / 23.74 |
| Ryzen | 5.11 / 5.41 | 32.70 / 34.22 |
| Intel Mac | 6.07 / 5.75 | 33.12 / 33.03 |
| M1 | 2.79 / 2.69 | 12.79 / 12.59 |

The Float32 transform packs the last axis into nine complex samples.
The inverse consumes that spectrum. Planning and allocation precede
timing. The forward row copy is timed. At 512 × 512 × 16 the reusable
work buffer is 68 KiB on x86 and 64 KiB on M1, plus 64 bytes for the
forward row. The probe does not measure process RSS.

The M1 NEON path delivered paired forward / inverse speedups over the
portable build of 1.19× / 1.27× at 256 and 1.10× / 1.12× at 512.
On x86 all profiles use RustFFT for strided passes. Across 60 FFT cases
the median shipping/native time ratio was 1.032 on EPYC, 1.017 on Ryzen
and 1.013 on Intel. The corresponding AVX2 without/with FMA time ratios
were 1.001, 1.003 and 1.004. RustFFT can dispatch internally in every
profile. These ratios cannot isolate its SIMD instructions.

## Complex Z axis, 4,099 signals

Forward milliseconds for dense / independently allocated planes,
from `fft_z_dense_forward` and `fft_z_planes_forward`, width 4,099.

| Host | Length 256 | Length 512 | Length 1,024 |
|---|---:|---:|---:|
| EPYC | 1.92 / 2.04 | 10.16 / 10.64 | 9.62 / 10.48 |
| Ryzen | 2.99 / 2.99 | 15.36 / 15.69 | 15.36 / 17.88 |
| Intel Mac | 3.74 / 4.54 | 11.63 / 12.85 | 21.13 / 43.15 |
| M1 | 1.64 / 2.50 | 4.03 / 5.78 | 11.88 / 18.53 |

On both AMD hosts the dense 512-point case costs around twice as much
**per sample** as 1,024 points. Across all five builds and both
directions, twice the 512 time divided by the 1,024 time ranges from
1.96 to 2.15. This persists with independent planes (1.71 to 2.03).
Intel shows a separate cost for fragmented storage at length 1,024.
Even its fastest shipping forward plane launch (39.92 ms) exceeded the
slowest dense launch (22.89 ms).

At length 512 with 2,047 / 2,048 / 2,049 independent signals the forward
plane timings in ms were 5.28 / 5.30 / 5.30 on EPYC, 7.83 / 7.83 / 7.81
on Ryzen, 5.94 / 6.04 / 6.16 on Intel and 2.68 / 2.83 / 1.60 on M1.
The [M1 sensitivity to row placement](../../fft/m1/groups.md) is not
apparent in those x86 plane timings.

**Next experiment.** Hold length 512, addresses, width and RustFFT
plan fixed. Compare 4, 8 and 16 signals per transfer in the
[portable path](../../../crates/chunkprocessing-fft/src/portable.rs).
It currently gathers 16 at length 512 and eight at 1,024. Consecutive
signals in the 512-point work buffer start 4,096 bytes apart. Cache
conflicts are plausible. The existing length comparison changes both
the transform and grouping, so it cannot establish a cause. Measure
transfer and transform separately and verify both layouts and directions
before changing defaults. Eight signals would halve the staging area at
512 from 64 to 32 KiB.

## Image checks

Against the previous [EPYC](linux-epyc7643-1177ceb/20261228T135440332920Z/),
[Ryzen](windows-4800hs-1177ceb/20261228T135342948061Z/) and
[Intel](macos-i5-5287u-e2fca26/20261228T140620290163Z/) runs, the median
of current/previous shipping times across shared cases was 1.001, 1.000
and 0.927 respectively. Intel shared only 38 cases and had a median
slowest/fastest launch ratio of 1.20 across the new image sweep.

EPYC UInt16 threshold took 27% longer at 1,024 × 1,024. The matching
copy control took 25% longer. The portable and native threshold controls
changed by about 1% or less. Repeat with fixed CPU placement and
alternating revisions before attributing the change to a kernel.

UInt16 3³ maximum remains a good candidate for an isolated AVX2 trial.
At 5 × 256 × 512 the shipping time divided by the AVX2 control time was
1.41× dense and 1.44× planes on EPYC, 1.69× and 1.65× on Ryzen.
The control targets the entire build. A kernel-only change still needs
its own measurement.
