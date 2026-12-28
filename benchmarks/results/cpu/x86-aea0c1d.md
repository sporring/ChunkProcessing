# Native x86-64 repeat, 28 December 2026

**Keep the combined trial opt-in.** The Intel Mac recovered the large
five-tap loss. Both AMD processors still ran the trial slightly slower
on most five-tap shapes. On EPYC, dense 512-point Z FFTs also slowed
consistently. Test packed population count and UInt16 maximum separately
before enabling either in production.

## Evidence

All three runs used clean `aea0c1d`, Rust 1.101.0, LLVM 23.1.8 and the
[full image trial sweep](../../cpu/README.md#x86-64-image-trials). Each
profile ran in four fresh processes with one worker. For each launch,
exclude the first and warm-up visits, then take the median of seven
elapsed times divided by call counts. Divide shipping time by trial
time within each launch pair. Tables show the median of the four
ratios. Values above one favour the trial. Absolute times are medians
across launches. Each shape receives equal weight in a sweep median.

| Host and raw evidence | Power information | Inferred five-tap pixels per iteration, shipping → trial |
|---|---|---|
| [EPYC 7643, Linux](linux-epyc7643-aea0c1d/20261228T172713874442Z/) | ondemand, mains unknown | 32 → 32 |
| [Ryzen 7 4800HS, Windows 11](windows-4800hs-aea0c1d/20261228T173631989312Z/) | Balanced, mains unknown | Disassembler unavailable, WinError 2 |
| [Core i5-5287U, macOS](macos-i5-5287u-aea0c1d/20261228T172821108684Z/) | AC | 32 → 32 |

Replaying the 71,280 new observations and the 71,280 from the
[previous campaign](x86-afa8734.md) through `probe.summarize`
reproduced every summary field. All 165 cases on each host retained
fingerprints, scratch sizes and FFT error values in every profile.
Shipping fingerprints and scratch also agreed across all three hosts.
Maximum FFT relative L2 error was below 2.59 × 10⁻⁷. No measured call
allocated on the heap. The probe measures caller scratch, excluding RSS.
The [M1 control](axis-173ddfb.md#apple-m1-control) ran separately.

## Five-tap Float32 X pass

| Host | Prior 256 × 512 trial, µs | Current 256 × 512 shipping → trial, µs | Current paired speedup (range) | Median over 34 shapes, prior → current | Shapes slower in all four pairs, prior → current |
|---|---:|---:|---:|---:|---:|
| EPYC | 34.40 | 29.51 → 31.32 | 0.951× (0.933–0.964) | 0.969× → 0.980× | 17 → 16 |
| Ryzen | 37.91 | 38.89 → 40.60 | 0.959× (0.821–1.125) | 0.983× → 0.983× | 18 → 15 |
| Intel Mac | 88.77 | 55.10 → 51.63 | 1.066× (1.061–1.112) | 0.765× → 1.028× | 32 → 1 |

The three-tap 256 × 512 controls measured 0.986×, 1.011× and 0.971×
respectively. Both inspected hosts retained 32 pixels at three taps.
The changed grouping resolved the largest Intel loss. Equal loop widths
alone do not guarantee equal performance. In particular, EPYC lost
26 of the 34 shape medians and Ryzen lost 28.

## AVX2 candidates

| Operation | EPYC | Ryzen | Intel Mac |
|---|---:|---:|---:|
| UInt16 maximum, dense 5 × 256 × 512 | 1.450× | 1.723× | 1.045× |
| UInt16 maximum, independent planes, same shape | 1.475× | 1.677× | 1.309× |
| Packed count, 512 × 1024 | 1.276× | 1.318× | 1.692× |
| Packed threshold and count, 512 × 1024 | 1.073× | 1.005× | 1.015× |

Standalone count won all 36 pairs and independent-plane maximum won
all 24. Intel dense maximum at the larger size varied from 0.793× to
1.289×. The combined threshold and count includes creating and checking
the mask. On Ryzen the small 32 × 257 combined case lost all four pairs
(0.947× median). Avoid extrapolating the standalone gain to a pipeline.

## FFT control

Across seven signal counts (1023–1025, 2047–2049 and 4099), both
directions and four pairs, the EPYC trial lost all 56 dense 512-point
Z comparisons. The median of 14 case speedups fell from 1.005× in the
previous campaign to 0.907×, about 10.2% more time. Shipping times
changed by less than 0.1% at the median across those cases. The new
trial measured 0.985× with independent planes. Ryzen and Intel dense
medians were 1.011× and 0.981× respectively.

For 4099 signals EPYC dense forward took 3.87 ms shipping and 4.31 ms
trial. The previous pair took 3.87 and 3.87 ms. The FFT sources and
transfer group are unchanged. Linux GNU release cross-builds with
`fft` and `fft,x86-image-trials` produced matching pre-link instructions
for `Plan::complex_in_place`, `Axis::apply` and `portable::gather` after
normalizing crate hashes. The native linked code, buffer addresses
and CPU placement were not compared. No cause can be assigned yet.

For a focused follow-up, first run the two existing EPYC binaries on
the same idle core with alternating order and record the selected core.
Then compare the image kernels independently using the same input,
output and scratch addresses within a process. Include the unchanged
FFT in each candidate build to check for effects of binary layout.
Keep the current FFT transfer group and production dispatch during
these checks.
