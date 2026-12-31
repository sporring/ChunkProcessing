# Intel Mac follow-up for M1 · 31 December 2026

**Prioritize 3D Sobel, Y-axis convolution and typed fixed convolution.**
The strongest new result is 3D Sobel at 8.998 → 0.672 ms. Y differences
already use the prepared axis kernel, so investigate that shared code
before adding derivative-specific dispatch. Keep the
[Gaussian recommendation](INTEL_FILTERS_HANDOVER.md) in place.

This Intel-only sweep estimates the opportunity from compiler targeting.
M1 owns integration. No production changes were made in this follow-up.

## Results

Median shipping time divided by AVX + FMA time, paired by process.
The last two columns hold AVX2 enabled and change only the FMA target
feature. Larger ratios favor FMA. Volume shape is 9 × 64 × 129.

| Operation | 128² | 512² | Volume | AVX2 512² | AVX2 volume |
|---|---:|---:|---:|---:|---:|
| First Y difference | 16.00× | 13.44× | 11.82× | 13.03× | 12.35× |
| Sobel | 1.12× | 1.33× | 13.28× | 1.01× | 13.24× |
| Hessian field | 3.67× | 5.24× | 1.62× | 4.83× | 1.82× |
| Structure tensor | 2.21× | 2.25× | 3.85× | 2.29× | 3.98× |
| Tensor with integration | 4.62× | 4.75× | 7.06× | 4.89× | 7.14× |
| Linear affine sampling | 1.33× | 1.34× | 1.02× | 1.23× | 0.99× |
| Harris | 10.70× | 3.90× | 7.42× | 3.58× | 7.40× |
| Förstner | 7.15× | 2.87× | 6.31× | 2.64× | 5.82× |
| Blob response | 4.98× | 2.96× | 5.38× | 2.70× | 5.22× |
| Tube response | 1.02× | 1.00× | 1.01× | 1.01× | 1.01× |
| Eigenvalues | 1.38× | 1.36× | 1.49× | 1.35× | 1.47× |
| UInt16 convolution | 7.84× | 8.68× | 7.73× | 11.59× | 9.71× |
| Int32 convolution | 6.46× | 7.75× | 7.36× | 8.26× | 7.60× |
| Float64 convolution | 8.86× | 9.78× | 7.82× | 10.12× | 8.27× |

Harris through eigenvalues use 3 × 3 symmetric matrices at all sizes.
The shape specifies the number of matrices. These timings exclude
construction of the fields.

## Where to experiment

1. **3D Sobel and prepared axis passes.** The linked Sobel volume
   function has 168 static calls to `_fmaf` in shipping. AVX + FMA
   replaces these with 42 packed and 168 scalar fused instruction sites.
   Each launch improved by at least 11.6×. The planar stencil uses a
   different expression. Leave it alone. For Y differences, 512² took
   2.181 → 0.161 ms. Trace [Partial](../../crates/chunkprocessing/src/derivatives/finite_difference.rs)
   through [Kernel](../../crates/chunkprocessing/src/convolution/prepared.rs)
   and measure the guarded block in isolation. Keep short X unchanged.
2. **Typed convolution.** At 512², UInt16 took 6.752 → 0.780 ms,
   Int32 7.842 → 1.008 ms and Float64 7.466 → 0.767 ms. All six
   launches improved by at least 6.9× on each of these 512² cases.
   Their linked `convolve_windowed_into` variants contain respectively
   64 calls to `_fmaf`, 46 and 36 to `_fma`. The targeted versions
   have zero such calls and 13, 25 and 45 packed FMA sites. Test
   sharing the existing guarded Float32 approach while retaining each
   accumulator width, tap order, conversion and saturation rule.
3. **Tensor integration and Hessians.** The integrated tensor saved
   16.9 ms at 512² and 13.0 ms on the volume. Recheck after shared
   Gaussian and axis work to avoid counting the same gains twice.
   The 2D Hessian stencil also has 30 shipping `_fmaf` calls and five
   packed plus ten scalar fused sites in the targeted build. Try guarding
   the whole row. Preserve the existing streaming workspace.
4. **Matrix responses.** Harris, Förstner and blob merit separate trials.
   Harris goes from 15 static `_fmaf` calls to three packed and three
   scalar fused sites. Check larger working sets before extrapolating
   small-batch ratios. Eigenvalues saved 5.5 ms at 512² despite a modest
   ratio. Test clustered spectra before deciding. Defer tube scoring,
   3D affine and planar Sobel for FMA work. Planar affine is lower priority.

Static sites include edge and alternate paths. A library call leaves
the implementation inside macOS unresolved. The evidence supports testing
guarded kernels, without assuming software emulation or promising these
whole-build gains from a local patch. Keep portable fallbacks and check
dispatch cost, no-FMA hardware, AMD and M1 before adoption.

## Evidence and limits

[Commands and checks](intel_candidates/README.md) ·
[Host and build hashes](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-candidates-2abec72/host.json) ·
[Times and workspace](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-candidates-2abec72/summary.csv) ·
[Launches](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-candidates-2abec72/launches.csv) ·
[Raw visits](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-candidates-2abec72/raw.csv) ·
[Linked assembly counts](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-candidates-2abec72/assembly.csv)

Branch `version-0.1.1` at `2abec72ace431b7b9885332f82a7807d5c063209`,
dirty including the earlier Float32 fixed-kernel work. The crates diff
hash was unchanged before and after the sweep. Intel i5-5287U,
MacBookPro12,1, 16 GiB, macOS 12.7.6, Rust 1.101.0, LLVM 23.1.8.
AVX, AVX2, FMA, OSXSAVE, BMI1/2 and POPCNT. At setup on AC with 100%
battery, four logical CPUs available, scheduler and speed limits 100%,
no thermal or performance warning. Frequency and placement uncontrolled.

One worker, six builds and six launches. All 13,608 visits including
warm-ups matched full independent expected outputs bitwise and recorded
zero timed Rust heap allocations. Only the tensor cases required explicit
scratch. In table order by size, bare tensors used 3,584 / 14,336 /
891,648 bytes and integrated tensors 6,656 / 26,624 / 1,320,960 bytes.
These are finite synthetic dense cases. They leave special values,
degenerate matrices, fragmented input, wider supports, other borders,
RSS and client-level performance untested.
