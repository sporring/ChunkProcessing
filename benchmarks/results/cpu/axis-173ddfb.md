# Five-tap Float32 X pass, 28 December 2026

The [first AVX2 trial](x86-afa8734.md) changed the compiled five-tap
loop on EPYC and Intel Mac even though the source for that pass was
unchanged. The new `x86-image-trials` build keeps AVX2 maximum and
packed count enabled and explicitly groups 32 interior outputs in the
[axis kernel](../../../crates/chunkprocessing/src/convolution/axis.rs).
Each group reads 36 consecutive inputs. The five coefficients are held
locally. Each output retains its ordered fused sum, with no horizontal
reduction. Edges and the last 0–31 outputs use the ordinary routines.
The [contract](../../../spec/operations/axis-pass.md#experimental-five-tap-grouping)
requires no heap or caller scratch.

## Code generation

Measurements below are pixels per inner-loop iteration, inferred from
AVX Float32 stores and FMAs. The local builds use Rust 1.101.0 and LLVM
23.1.8 on an Apple M1, targeting x86-64 with default compiler flags
and release optimization. Source is the working tree based on `173ddfb`.

| Target and evidence | Three taps | Five taps |
|---|---:|---:|
| Intel macOS, linked probe, previous trial | 32 | 16 |
| Intel macOS, linked probe, shipping | 32 | 32 |
| Intel macOS, linked probe, new trial | 32 | 32 |
| Linux GNU x86-64, new trial, compiler assembly | 32 | 32 |
| Windows MSVC x86-64, new trial, compiler assembly | 32 | 32 |

For Linux and Windows the benchmark driver was compiled to assembly
against the cross-built release library. Each new five-tap loop had
20 vector FMAs and four vector stores. All three builds retained
256-bit `vpmaxuw` in the maximum code and `vpshufb` and `vpsadbw`
in the packed count specialization. The Intel macOS trial passed
70 release tests under Rosetta, which exposed neither AVX nor FMA.
The grouped helper is tested directly on all hosts. Native timing and
execution of the dispatched AVX path remain open on all three x86 hosts.

## Apple M1 control

The [final development sweep](macos-m1-173ddfb/20261228T172306451088Z/summary.csv)
and [prior sweep](macos-m1-029e717/20261228T165630039721Z/summary.csv)
both used AC power and the same compiler. Both working trees were dirty.
The 162 cases had identical fingerprints, FFT error values and scratch
sizes in all three profiles, with zero measured allocations. The median
change in shipping time across the 34 five-tap shapes was +0.85%.

To check drift, the two archived shipping executable digests were
verified against their respective host files. The [paired visits](macos-m1-173ddfb/paired-final.csv)
contain four new runs of each executable with `--sweep`, alternating
which ran first. AC and Low Power Mode off were checked before each
process. Each launch retains the first visit, warm-up and seven samples.
Take median elapsed ns per call over the seven samples. The time columns
show the medians across launches. The last column uses the median of
updated/original ratios within each launch pair.

| Shipping pass on 256 × 512 | Original µs | Updated µs | Paired time change |
|---|---:|---:|---:|
| Three taps | 19.56 | 20.03 | +2.39% |
| Five taps | 25.15 | 26.00 | +2.80% |

Across all five-tap shapes the median paired change was +0.89%
(range −0.67% to +3.96%). At 256 × 512 the four paired changes ranged
from −0.90% to +6.85%. Across all 162 cases the median was +0.28%.
The largest increase was UInt16 threshold at 128 × 1024, +10.82%
(−0.79% to +11.44%). All paired results matched again with zero
measured allocations. The Float32 axis routine differed only in
address immediates in ARM64 `adrp` instructions.

An [earlier development sweep](macos-m1-173ddfb/20261228T171756416210Z/summary.csv)
and [its paired visits](macos-m1-173ddfb/paired.csv) preceded an explicit
X-axis guard for builds targeting FMA at compile time. Their median
five-tap changes were +1.29% and −1.75% respectively. The grouped loop
is excluded from both ARM64 builds. These controls show variability
around a small difference. They cannot establish exact timing parity.

## Native replication

Use the [three commands](../../cpu/README.md#x86-64-image-trials) from
the same clean revision. Check the two widths in each profile in
`host.json`. Inspect `image_speedup` and the paired ranges in
`summary.csv` for `axis_fma_f32` at 256 × 512 and across all 34 shapes.
Check both `axis3_fma_f32` controls, especially the Intel Mac where the
prior five-tap loss was largest. Verify the maximum and packed count
gains survive, with zero measured allocations and identical fingerprints
and scratch. The shipping and trial profiles use separate processes,
so absolute addresses may vary. A matching instruction count alone is
insufficient evidence for adopting the trial.
