# CPU tuning decisions, 28 December 2026

**Implementation after Linux and Intel replication.** The x86-64 public
plan now stages at most eight signals for 512-point strided FFTs. Arm,
256 and 1,024 keep their existing groups. The measurements below used
forced groups before the change. The [native follow-up](../results/cpu/x86-afa8734.md)
confirms gains on the public plan. Packed count now uses AVX2 by default from 16 words.
The [isolated trials](../results/cpu/x86-ae04e2a.md) confirm gains for
packed count and UInt16 maximum. The earlier EPYC Z FFT loss did not
recur at the same scale. In the maximum-only executable the Intel
five-tap loop shrank again. The [native comparison](../results/cpu/x86-3fc118f.md)
showed 192 wins in 192 maximum pairs and much smaller convolution
losses on Ryzen and Intel. The [placement repeat](../results/cpu/x86-bf45051.md)
confirmed a 1.55% three-tap loss on Ryzen across all four load orders.
The Intel five-tap loss did not recur.
The [implemented policy](../../docs/CPU.md#default-image-kernels-by-build-target)
enables maximum on x86-64 Linux and macOS and keeps it optional on
Windows. Five-tap grouping is enabled on x86-64 macOS from width 512.
Both AMD hosts retain the ordinary convolution loop.

## Fixed-length evidence

Forward complex Z transforms of 4,099 signals. Each time is the median
of four process medians in milliseconds. The speedup column uses the
median of paired default / candidate times. Groups count signals moved
together. The cases reuse the same addresses and RustFFT plans.

| Host and length | Layout | Default → trial | Default ms | Trial ms | Paired speedup (range) |
|---|---|---:|---:|---:|---:|
| Ryzen 512 | Dense | 16 → 8 | 15.34 | 7.34 | 2.09× (2.02–2.16) |
| Ryzen 512 | Planes | 16 → 8 | 15.42 | 8.07 | 1.91× (1.86–1.97) |
| EPYC 512 | Dense | 16 → 8 | 10.35 | 4.06 | 2.56× (2.54–2.65) |
| EPYC 512 | Planes | 16 → 8 | 10.70 | 4.71 | 2.28× (2.26–2.36) |
| Intel Mac 512 | Dense | 16 → 8 | 11.49 | 7.81 | 1.47× (1.43–1.48) |
| Intel Mac 512 | Planes | 16 → 8 | 12.27 | 12.19 | 1.00× (0.99–1.03) |
| M1 portable 512 | Dense | 16 → 8 | 4.87 | 4.89 | 1.00× (0.99–1.00) |
| M1 portable 512 | Planes | 16 → 8 | 6.71 | 8.71 | 0.77× (0.76–0.85) |
| Ryzen 1,024 | Dense | 8 → 4 | 15.38 | 12.11 | 1.26× (1.23–1.29) |
| Ryzen 1,024 | Planes | 8 → 4 | 18.89 | 20.50 | 0.92× (0.92–0.92) |
| EPYC 1,024 | Dense | 8 → 4 | 10.25 | 8.45 | 1.21× (1.21–1.26) |
| EPYC 1,024 | Planes | 8 → 4 | 9.99 | 9.71 | 1.03× (1.02–1.07) |
| Intel Mac 1,024 | Dense | 8 → 4 | 17.41 | 17.10 | 1.02× (1.01–1.02) |
| Intel Mac 1,024 | Planes | 8 → 4 | 38.45 | 56.06 | 0.68× (0.68–0.72) |
| M1 portable 1,024 | Dense | 8 → 4 | 11.64 | 11.55 | 1.01× (1.00–1.01) |
| M1 portable 1,024 | Planes | 8 → 4 | 18.91 | 24.89 | 0.75× (0.75–0.77) |

Across widths 2,047, 2,048, 2,049 and 4,099 at length 512, eight won
all 64 paired process medians on each AMD host. On Intel it won 32/32
dense and 19/32 plane comparisons. Intel plane median ratios were
0.992–1.004 except at width 2,049, where they were 1.13 forward and
1.15 inverse. Individual ratios varied from 0.85 to 1.22. Check this
layout again with the public plan. On M1 portable it won only 4/64,
all dense. The shipping M1 implementation uses NEON at 512.

At 4,099 signals, EPYC dense forward transfer alone fell from 8.52 to
2.24 ms. The pre-gathered FFT took 2.02 ms in both cases. Intel dense
transfer fell from 9.12 to 5.61 ms, while its separate-plane transfer
went from 9.81 to 10.00 ms. The benefit depends on moving the signals.
These controls do not identify a specific cache mechanism.

### Composed 512 × 512 × 16 real 3D FFT

The driver combines public XY plans with a controlled Z pass. Only the
Z group changes. Times include transfers and inverse normalization.
The single-call 3D plan still needs a direct comparison.

| Host | Forward ms, 16 → 8 | Inverse ms, 16 → 8 | Paired speedup, forward / inverse |
|---|---:|---:|---:|
| EPYC | 20.81 → 13.70 | 23.72 → 16.31 | 1.52× / 1.44× |
| Ryzen | 31.69 → 24.68 | 34.18 → 27.58 | 1.28× / 1.26× |
| Intel Mac | 29.66 → 25.96 | 30.76 → 27.08 | 1.14× / 1.14× |
| M1 portable | 13.74 → 15.24 | 14.22 → 16.09 | 0.90× / 0.88× |

At 512 active complex scratch fell from 68 to 36 KiB, with 68 KiB
reserved. At 1,024 it fell from 72 to 40 KiB, with 136 KiB reserved
to also test 16. On M1 the larger group of 16 at 1,024 brought plane
forward time down to 16.43 ms but required 136 KiB active. Keep eight
for the lower memory cost. Intel also benefited from 16 on planes
(38.45 → 30.39 ms forward), but dense time rose from 17.41 to 24.98 ms.
On EPYC, 16 more than doubled the plane time. These scratch figures
exclude caller data, the 64-byte real forward row and plans.

### Reproduction

The [EPYC](../results/cpu/linux-epyc7643-groups-8a9ae3c/20261228T153354Z/),
[Intel Mac](../results/cpu/macos-i5-5287u-groups-8a9ae3c/20261228T153522Z/),
[Ryzen](../results/cpu/windows-4800hs-groups-d516d7a/20261228T151119Z/)
and [M1](../results/cpu/macos-m1-groups-08986f0/20261228T152913Z/) archives
use byte-identical [Rust drivers](z_groups.rs), RustFFT 6.4.1 and the
[fixed-length protocol](README.md#fixed-length-portable-fft-comparison).
EPYC and Intel used clean checkouts of `8a9ae3c`, Rust 1.101.0 and the
shipping profile. Intel reported AC power. Linux reported the ondemand
governor and 192 permitted logical CPUs. Its mains and quota readings
were unavailable. Ryzen used Rust 1.101.0 and the shipping profile with
the benchmark added to `d516d7a`.
M1 used Rust 1.100.1, AC power and the portable profile at `08986f0`.
The dirty flag records benchmark and documentation work. Production
sources were unchanged. The M1 Python hash predates lint-only changes
to variable names and list and dictionary literals. The final script
reproduced all four summaries. The portable profile permits a bitwise check
of the composed RustFFT passes against a RustFFT public plan.

Each host verified 8,928 calls with zero timed allocations and zero differing components
from its own control. Maximum relative L2 was below 2.6 × 10⁻⁷.
All 26 overlapping full and XYZ fingerprints per host matched the
[prior CPU sweeps](../results/cpu/fft-fbcd91e.md) using the shipping
profile on x86-64 and portable on M1.

## What can share an implementation

| Candidate | Decision | Next check |
|---|---|---|
| 512-point FFT, eight signals per transfer | Enabled for x86-64 in the public plan. | Compare both directions and layouts with the archived shipping sweeps, especially Intel planes. |
| 1,024-point FFT, four signals | Retain eight. Four slows Intel, Ryzen and M1 planes. | Investigate Intel plane placement separately before considering a larger buffer. |
| 256-point FFT | Retain 16 in the portable path. | The Ryzen plane forward time increased from 3.22 to 3.75 ms with eight. |
| Packed mask count | Compare independent POPCNT accumulators and AVX2 against shipping. | Check validated counts and the combined threshold plus count. |
| UInt16 maximum | Test the full-row AVX2 kernel on both AMD hosts and Intel. | Check dense and borrowed planes, tails, halos, partial rows and exact output. |

### Boundaries between processors

The [FFT axis plan](../../crates/chunkprocessing-fft/src/lib.rs) selects
Apple NEON for 256 and 512 on shipping macOS arm64. The
[portable selector](../../crates/chunkprocessing-fft/src/portable.rs)
also serves the M1 at 1,024, plus builds without CPU dispatch at all
lengths. A global upper-bound change reaches more builds than the AMD
measurements cover. Group size is a memory access choice. It requires
no new instruction set or vendor check.

The compile-time change affects exactly 512 points with width ≥16 in
Y as well as Z. The scratch query and execution use the same selector.
[Plan tests](../../crates/chunkprocessing/tests/fft.rs) cover widths
15–17, lengths 511–513, uneven slabs, exact and one-short scratch and
the preserving inverse. The allocation tests cover plan reuse.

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

### Local verification before native replication

On the M1 with Rust 1.100.1, Rosetta exposed POPCNT without AVX2.
All 540 observations in each of the old, updated and trial x86-64
`cp-cpu --fft-only --sweep` runs matched in fingerprint and relative
L2 error (maximum below 2.44 × 10⁻⁷). Timed allocations were zero.
Y, Z and XYZ at 512 dropped from 68 to 36 KiB, plus 64 bytes for the
XYZ real forward row. Translation timings are excluded. The x86-64
release trial passed 51 operator, binary, FFT and allocation tests
through the fallback paths.

With the trial enabled, workspace and test targets compiled for
x86-64 macOS, Linux GNU and Windows MSVC. Release assembly included
256-bit `vpshufb` and `vpsadbw` in the packed reduction and `vpmaxuw`
in the UInt16 maximum specialization on all three. This verifies
instruction selection. The [subsequent native trials](../results/cpu/x86-afa8734.md#image-trials)
measure both kernels and their controls.

Use the [native image trial commands](README.md#x86-64-image-trials)
before deciding whether to enable either image change. Each profile
reuses its own buffers. Separate processes cannot guarantee equal
addresses. Investigate small or unstable wins with a fixed-address
experiment before changing defaults.

### M1 check

The [development sweep](../results/cpu/macos-m1-4f376a9/20261228T161322118216Z/)
used the working tree at `4f376a9` with these changes, on AC power with
Low Power Mode off. Compare with the [clean baseline](../results/cpu/macos-m1-9789224/20261228T145435341833Z/).
Both used Rust 1.100.1, one worker and `macos.sh --sweep --store m1`.
All 162 cases in all three profiles matched in fingerprint, maximum
relative L2 and scratch. All 17,496 visits per sweep had zero timed
allocations. The probe measures caller scratch and heap requests,
not peak RSS.

An intermediate helper moved unrelated instructions in the M1 executable.
Keeping the dispatch inside the existing function restored the shipping
probe's entire Mach-O `__TEXT,__text` section. The 1,003,752 bytes have
SHA-256 `dee6f3527ab0b7b920792af14fc96a3f654a492a239dce242d98daa6585e26dc`
in both executables. Whole files differ. The two `host.json` files
record their individual digests.

Across sessions the median current/baseline shipping time ratio was
1.036. Even the 2,048 × 4,096 copy control rose by 34%. For a closer
comparison we re-ran the two verified shipping executables with
`--sweep` in four pairs, old/new, new/old, new/old, old/new. The
[paired observations](../results/cpu/macos-m1-4f376a9/20261228T161322118216Z/paired-raw.csv)
retain process order. The [paired summary](../results/cpu/macos-m1-4f376a9/20261228T161322118216Z/paired-summary.csv)
divides each sample by its call count, takes the median of seven
samples per process, then takes the median and range of the four
new/old ratios per case. Values above one mean slower.

| Shipping cases | Cases | Median ratio | Range of case medians |
|---|---:|---:|---:|
| All | 162 | 0.993 | 0.845–1.058 |
| FFT | 60 | 0.988 | 0.940–1.014 |
| Packed count, alone and after threshold | 6 | 0.996 | 0.982–1.000 |
| UInt16 maximum | 4 | 0.999 | 0.998–1.000 |

The paired copy ratio was 1.023. The largest slowdown was UInt16
threshold at 512 × 1,024 (1.058, individual pairs 0.927–1.167).
The 65-point dense forward and inverse ratios were 0.961 and 0.966.
All 11,664 visits passed output and allocation checks. With identical
machine code and matching scratch, the paired data give no indication
of a systematic M1 regression. Treat the observed gains with the same
caution. Repeat from a clean revision for publication.
