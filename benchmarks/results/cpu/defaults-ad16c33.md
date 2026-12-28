# CPU defaults after the x86-64 changes, 28 December 2026

The [platform defaults](../../../notes/CPU.md#default-image-kernels-by-build-target)
improved UInt16 maximum and packed population count on both x86-64 hosts.
The Intel Mac has a trade-off in Float32 X convolution. Wide five-tap
rows usually improved, but every narrow shape took longer.

## Evidence

| Host | Current sweep | Earlier shipping comparison | Additional control |
|---|---|---|---|
| EPYC 7643, Linux | [ad16c33](linux-epyc7643-ad16c33/20261228T205654792937Z/) | [aea0c1d](https://github.com/sporring/ChunkProcessing/tree/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/linux-epyc7643-aea0c1d/20261228T172713874442Z) | [ae04e2a](https://github.com/sporring/ChunkProcessing/tree/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/linux-epyc7643-ae04e2a/20261228T180425142609Z) |
| Core i5-5287U, macOS | [ffd1cc6](macos-i5-5287u-ffd1cc6/20261228T210739443884Z/) | [aea0c1d](https://github.com/sporring/ChunkProcessing/tree/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/macos-i5-5287u-aea0c1d/20261228T172821108684Z) | [ae04e2a](https://github.com/sporring/ChunkProcessing/tree/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/macos-i5-5287u-ae04e2a/20261228T180652169379Z) |
| Apple M1, macOS | [ad16c33](macos-m1-ad16c33/20261228T205757676483Z/) | [173ddfb development build](https://github.com/sporring/ChunkProcessing/tree/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/macos-m1-173ddfb/20261228T172306451088Z) | [029e717 development build](https://github.com/sporring/ChunkProcessing/tree/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/macos-m1-029e717/20261228T165630039721Z) |

All three new runs were clean. Only the EPYC and M1 results were added
between `ad16c33` and `ffd1cc6`. Both Macs reported AC power. EPYC
reported the ondemand governor with mains status unknown. Rust 1.101.0
and LLVM 23.1.8 were used throughout. Windows has [earlier evidence](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/x86-bf45051.md)
only. This [Rust probe](../../cpu/README.md#protocol) measures the numerical
core separately from the M1 manuscript campaign, bindings and process RSS.

Replaying the raw data through `probe.summarize` reproduced every summary
field for the nine linked runs. The new sweeps contain 75,816 visits
including first calls and warm-ups. Each covered 102 image and 60 FFT
cases with zero measured heap allocations. All 162 shipping fingerprints,
scratch sizes and FFT error values matched both previous sweeps on each
host. Image fingerprints also matched across all three hosts. Maximum
relative FFT L2 error was below 2.59 × 10⁻⁷.

## Shipping results

Use the median time per call over seven samples in each of four processes,
then the median across processes. Divide the earlier shipping time by the
current shipping time on the same host. These ratios compare separate
campaigns. The x86 sweeps changed the set of comparison builds and their
launch sequence. The two older M1 sweeps had local edits.

| Operation and output shape | EPYC | Intel Mac | M1 |
|---|---:|---:|---:|
| UInt16 maximum, dense 5 × 256 × 512 | 1.462× | 1.358× | 1.007× |
| UInt16 maximum, independent planes 5 × 256 × 512 | 1.451× | 1.348× | 1.008× |
| Packed count, 512 × 1024 | 1.277× | 1.690× | 1.004× |
| Packed threshold and count, 512 × 1024 | 1.054× | 1.015× | 1.011× |
| Float32 three taps, 256 × 512 | 0.964× | 0.942× | 1.003× |
| Float32 five taps, 256 × 512 | 0.984× | 1.064× | 1.012× |
| Five taps, median across 10 shapes at width <512 | 1.012× | 0.856× | 1.006× |
| Five taps, median across 24 shapes at width ≥512 | 1.095× | 1.068× | 1.009× |
| FFT, median across 60 cases | 0.976× | 1.002× | 1.013× |

### Intel Mac

Against `aea0c1d`, the five-tap pass fell from 55.10 to 51.77 µs at
256 × 512. It improved on 21 of 24 wide shapes, with a notable loss at 384 × 1024 (184.18 to
262.85 µs). Below width 512 all ten medians regressed against both
earlier comparisons. The median time increase was 16.8% against each.
At 32 × 257 all four new process medians were between 5.14 and 5.15 µs,
up from 4.37–4.40 µs. Both three-tap cases also slowed.

A local macOS x86-64 cross-build of the new probe emitted 32 pixels per
grouped iteration and 16 in the ordinary five-tap loop. The earlier
[measured executable](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/x86-aea0c1d.md) had 32 for the ordinary loop.
The cross-build cannot establish the exact instructions on the Intel
host. The [previous grouping trial](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/x86-ae04e2a.md) alone gives
insufficient evidence to lower the cutoff. For v0.2.0 retain both paths.
At the next [toolchain comparison](../../cpu/README.md#comparing-rust-toolchains),
check whether the narrow-row slowdown persists before experimenting
with explicit grouping on identical buffers.

### EPYC

The three small copy controls at width 1024 and heights 4, 8 and 16
took 16–30 times longer than at `aea0c1d`. All five current builds show
the effect. These use Rust slice copying alone. Each is within 0.3% of
the later `ae04e2a` shipping control. FFT time rose about 2.5% against
`aea0c1d`, but was within 0.2% of `ae04e2a` across 60 cases. The wide
five-tap result also depends on the baseline, with a 3.2% median time
increase against `ae04e2a`. That study pinned CPU 0. This sweep used OS
scheduling. Keep the existing AMD convolution and FFT choices.

### Apple M1

The five UInt16 threshold shapes with width 1024 and heights 128, 256,
384, 512 and 768 took 12–26% longer than in the later `173ddfb` run.
All five were within 0.5% of the earlier `029e717` run. The same timing
shift occurred in the portable and native controls.

To check drift, the [paired follow-up](macos-m1-ad16c33/paired.csv)
used the cached shipping executables for `029e717` (original) and
`ad16c33` (updated). Both SHA-256 digests matched their linked host
records. Before each launch we checked AC power and Low Power Mode off.
Run each executable with `--sweep` in eight pairs, alternating which
starts first for four pairs, then reversing that sequence. Use
`probe.summarize` with eight launches and seven samples. All 23,328
observations passed allocation and numerical checks. Both executables
reproduced the recorded fingerprints, scratch and FFT errors.

Take the median percentage time change (updated / original − 1) over
pairs for each shape, then the median across shapes. The first four
pairs gave +1.96% overall and the reversed four gave −0.001%. Across
all eight, the median was +0.25% overall, +0.20% for five taps, −0.14%
for maximum and +0.23% for FFT. The largest increase was +7.8% for
threshold at 96 × 1024, with individual changes from −15.8% to +14.9%.
These controls provide no clear evidence of a systematic M1 regression.
