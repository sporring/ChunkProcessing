# CPU tuning decisions, 28 December 2026

The [Windows findings](M1_HANDOVER.md) and [Intel proposals](INTEL_MAC_HANDOVER.md)
can use one set of benchmarks. The evidence supports different decisions
by operation and length. Production defaults remain unchanged.

## Fixed-length evidence

Forward complex Z transforms of 4,099 signals. Each time is the median
of four process medians in milliseconds. The speedup column uses the
median of paired default / candidate times. Groups count signals moved
together. The cases reuse the same addresses and RustFFT plans.

| Host and length | Layout | Default → trial | Default ms | Trial ms | Paired speedup (range) |
|---|---|---:|---:|---:|---:|
| Ryzen 512 | Dense | 16 → 8 | 15.34 | 7.34 | 2.09× (2.02–2.16) |
| Ryzen 512 | Planes | 16 → 8 | 15.42 | 8.07 | 1.91× (1.86–1.97) |
| M1 portable 512 | Dense | 16 → 8 | 4.87 | 4.89 | 1.00× (0.99–1.00) |
| M1 portable 512 | Planes | 16 → 8 | 6.71 | 8.71 | 0.77× (0.76–0.85) |
| Ryzen 1,024 | Dense | 8 → 4 | 15.38 | 12.11 | 1.26× (1.23–1.29) |
| Ryzen 1,024 | Planes | 8 → 4 | 18.89 | 20.50 | 0.92× (0.92–0.92) |
| M1 portable 1,024 | Dense | 8 → 4 | 11.64 | 11.55 | 1.01× (1.00–1.01) |
| M1 portable 1,024 | Planes | 8 → 4 | 18.91 | 24.89 | 0.75× (0.75–0.77) |

Across widths 2,047, 2,048, 2,049 and 4,099 at length 512, eight
won all 64 paired process medians on Ryzen and only 4 of 64 on M1
portable, all four dense. For separate planes at 4,099 the forward
transfer-only control went from 13.11 to 5.72 ms on Ryzen and from
3.08 to 5.36 ms on M1. Pre-gathered FFT time changed by less than 1%
on both machines. In the composed 512 × 512 × 16 test, eight changed
forward time from 31.69 to 24.68 ms on Ryzen and from 13.74 to 15.24 ms
on M1 portable. The shipping M1 implementation uses NEON at 512.

At 512 active complex scratch fell from 68 to 36 KiB, with 68 KiB
reserved. At 1,024 it fell from 72 to 40 KiB, with 136 KiB reserved
to also test 16. On M1 the larger group of 16 at 1,024 brought plane
forward time down to 16.43 ms but required 136 KiB active. Keep eight
for the lower memory cost. These figures exclude caller data and plans.

### Reproduction

The [Ryzen archive](../results/cpu/windows-4800hs-groups-d516d7a/20261228T151119Z/)
and [M1 archive](../results/cpu/macos-m1-groups-08986f0/20261228T152913Z/)
use byte-identical [Rust drivers](z_groups.rs), RustFFT 6.4.1 and the
[fixed-length protocol](README.md#fixed-length-portable-fft-comparison).
M1 used Rust 1.100.1, AC power and the portable profile at `08986f0`.
The dirty flag records benchmark and documentation work. Production
sources were unchanged. The M1 Python hash predates lint-only changes
to variable names and list and dictionary literals. The final script
reproduced both summaries. The portable profile permits a bitwise check
of the composed RustFFT passes against a RustFFT public plan.

Each host verified
8,928 calls with zero timed allocations and zero differing components
from its own control. Maximum relative L2 was below 2.6 × 10⁻⁷.
All 26 overlapping full and XYZ fingerprints matched the prior
[Windows shipping](../results/cpu/windows-4800hs-fbcd91e/20261228T144050760169Z/summary.csv)
and [M1 portable](../results/cpu/macos-m1-9789224/20261228T145435341833Z/summary.csv)
profiles respectively. The Intel and EPYC fixed-group results are pending.

## What can share an implementation

| Candidate | Decision | Next check |
|---|---|---|
| 512-point FFT, eight signals per transfer | Repeat on EPYC and Intel. Strongest measured opportunity. | Compare against 16 at the same addresses for both layouts and directions, including width 2,048. |
| 1,024-point FFT, four signals | Defer changing the default. Intel has measured a layout penalty. The benefit of four on Intel is unknown. | Check the independent-plane and dense cases separately. On Ryzen, four already loses on planes. |
| 256-point FFT | Retain 16 in the portable path. | The Ryzen plane forward time increased from 3.22 to 3.75 ms with eight. |
| Packed mask count | Test an x86-only loop with independent accumulators first. | Compare against the current POPCNT loop, then test AVX2 only if justified. Include partial words, row padding and combined threshold plus count. |
| UInt16 maximum | Test an isolated AVX2 kernel on both AMD hosts. Repeat on Intel. | Hold addresses fixed across dense and borrowed planes. Check narrow widths, tails, halos, partial rows and exact output. |

### Boundaries between processors

The [FFT axis plan](../../crates/chunkprocessing-fft/src/lib.rs) selects
Apple NEON for 256 and 512 on shipping macOS arm64. The
[portable selector](../../crates/chunkprocessing-fft/src/portable.rs)
also serves the M1 at 1,024, plus builds without CPU dispatch at all
lengths. A global upper-bound change reaches more builds than the AMD
measurements cover. Group size is a memory access choice. It requires
no new instruction set or vendor check.

If the x86 results agree, first try a compile-time x86-64 choice for
exactly 512 with width ≥16. Keep the existing selector elsewhere. Both
the scratch query and execution must use the same choice. This changes
Y as well as Z. Test widths 15, 16 and 17, lengths 511, 512 and 513,
the preserving inverse, uneven slabs, exact and one-short scratch, then
the public 3D plan. Keep the 1,024 decision separate. A layout-dependent
choice would need a reservation sufficient for every supported partition
and proof that new batch boundaries preserve output bits. If the hosts
disagree, retain the existing default while investigating the cause.

For image kernels the existing [x86 helper](../../crates/chunkprocessing-cpu/src/lib.rs)
and [dispatch macro](../../crates/chunkprocessing/src/lib.rs) already
isolate optional instructions. Keep a safe baseline and the existing Arm
loops. Dispatch once per call outside the pixel loop. The
[packed count](../../crates/chunkprocessing/src/types/binary.rs) already
checks POPCNT. Across two Intel runs native targeting won eight of eight
paired launches at 512 × 1,024. The latest median difference was about
1.5 µs per mask. Check generated code and total pipeline savings before
adding another instruction path. The [maximum kernel](../../crates/chunkprocessing/src/morphology/extrema.rs)
shares machinery with minimum and other dtypes. Limit a trial to UInt16
maximum. Whole-binary native targeting also slowed Ryzen Float32 median.
Retain the generic distribution target, bindings and caller-owned storage.
