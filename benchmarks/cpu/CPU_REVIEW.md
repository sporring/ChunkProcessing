# CPU tuning decisions, 28 December 2026

The [FFT selector](../../crates/chunkprocessing-fft/src/portable.rs)
stages up to eight signals for 512-point x86-64 strided transforms.
The scratch query and execution use the same selector. Apple Silicon
keeps its [NEON plans](../../notes/CPU.md#fft-plans). Packed counts
use AVX2 from 16 words on supported x86-64 CPUs.

The [implemented policy](../../notes/CPU.md#default-image-kernels-by-build-target)
enables maximum on x86-64 Linux and macOS and keeps it optional on
Windows. Five-tap grouping is enabled on x86-64 macOS from width 512.
Both AMD hosts retain the ordinary convolution loop.

The [first sweep with these defaults](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/defaults-ad16c33.md)
confirms gains for maximum and packed count. On the Intel Mac all ten
narrow five-tap shapes regressed against both earlier shipping controls.
Keep the current cutoff for v0.2.0. Recheck narrow rows at the next
[toolchain comparison](README.md#comparing-rust-toolchains).

## Windows verification pending

Use the [stored Windows sweep](README.md#saving-results-on-the-checked-out-branch)
on the Ryzen 7 4800HS. Compare the shipping profile, correctness fingerprints,
scratch sizes and allocation counts with the [earlier sweep](https://github.com/sporring/ChunkProcessing/tree/084a587/benchmarks/results/cpu/windows-4800hs-fbcd91e/20261228T144050760169Z).
Check 512-point FFTs against the [fixed-length trials](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/windows-4800hs-groups-d516d7a/20261228T151119Z/README.md).
Keep maximum and convolution controls separate from the FFT comparison.

See the [original CPU studies](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/cpu/CPU_REVIEW.md)
for earlier group sizes, loop placement and processor-specific trials.
