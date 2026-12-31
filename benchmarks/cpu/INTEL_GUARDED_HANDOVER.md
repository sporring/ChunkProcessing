# Intel Mac guarded FMA handover for M1

**Recommendation for M1.** Keep the guarded Y/Z blocks, Float32 Gaussian
runs, 3D Sobel and three-tap typed window kernels for AMD and M1 review.
Every launch of both final runs improved on shipping for these workloads.
The unsmoothed 512² tensor warrants a separate regression check.

31 December 2026 · branch `version-0.1.1` · clean start at
`092ab2d95eb505e00aa14c81ae2ef340aa85f2cc`. Shipping includes
the previous Float32 fixed optimization. The candidate is the local
source diff against this revision. [Build hashes and dirty state](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-guarded-092ab2d/final/host.json)
identify the measured build. [Commands and protocol](intel_guarded/README.md)
cover both stages. All measurements used one worker.

Intel Core i5-5287U, MacBookPro12,1, 16 GiB, macOS 12.7.6, Rust 1.101.0,
LLVM 23.1.8. AVX, AVX2, FMA, OSXSAVE, POPCNT and BMI1/2 present. At
10:18:53 CET the machine was on AC at 100% charge with four logical
CPUs available, scheduler and speed limits at 100% and no thermal or
performance warning. Frequency and core placement were uncontrolled.

## What the shared code changed

The [first stage](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-guarded-092ab2d/shared/summary.csv)
guarded axis blocks, the one-coefficient row used by prepared Y/Z
passes, paired and compact Gaussian runs and first-derivative pair
differences. The 512² nine-tap Y pass improved 25.25× and the volume
nine-tap Z pass 20.68×. Default Gaussian smoothing improved 9.32× on
512² but only 2.40× on the volume. Eight of nine Z planes intersect
the radius-four boundary. This motivated guarding constant-edge
derivative columns and general smoothing edge columns in the final run.

| 9 × 64 × 129 | Shipping ms | Shared ms | Paired speedup |
|---|---:|---:|---:|
| Sobel | 8.984 | 8.995 | 0.99× |
| Gaussian first X | 3.655 | 2.750 | 1.32× |
| Gaussian second X | 4.848 | 4.709 | 1.06× |
| Gaussian first Z | 3.986 | 1.590 | 2.45× |
| Structure tensor | 1.466 | 0.366 | 4.06× |
| Tensor with integration | 15.225 | 7.098 | 2.19× |

The tensor uses the prepared partial derivative and Gaussian operations.
Sobel has its own stencil. Its shared-stage ratios ranged from 0.97×
to 1.06×, which prompted a separate guard around the 3D volume traversal.
Planar Sobel and the tensor implementation were left alone.

## Final comparison

Times are milliseconds per call. Each speedup is the median of six
paired shipping/guarded ratios. The range gives the lowest and highest
launch ratios. Disabled uses the candidate without default features.

[All shapes including 128² and workspace](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-guarded-092ab2d/final/summary.csv)
· [Launch medians](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-guarded-092ab2d/final/launches.csv)
· [Raw including warm-ups](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-guarded-092ab2d/final/raw.csv)

### 512 × 512

| Operation | Shipping | Guarded | Disabled | Speedup | Range |
|---|---:|---:|---:|---:|---:|
| Short X control | 0.123 | 0.133 | 2.121 | 0.98× | 0.85–1.02 |
| Y, 3 taps | 2.236 | 0.158 | 2.117 | 13.98× | 9.77–15.79 |
| Y, 9 taps | 6.558 | 0.274 | 6.630 | 24.38× | 22.79–31.61 |
| Default Gaussian | 9.518 | 1.043 | 9.711 | 9.08× | 7.23–10.64 |
| Reflected Gaussian | 9.602 | 1.387 | 9.830 | 6.91× | 4.72–7.06 |
| Whole window | 10.082 | 1.274 | 9.680 | 7.67× | 3.98–9.79 |
| Compact Gaussian | 5.043 | 0.588 | 5.119 | 8.67× | 7.26–9.66 |
| Gaussian first X | 8.663 | 1.846 | 8.318 | 4.70× | 4.26–4.91 |
| Gaussian second X | 10.792 | 6.491 | 10.852 | 1.68× | 1.54–1.90 |
| First Y difference | 2.128 | 0.176 | 2.188 | 12.08× | 4.10–16.39 |
| Sobel | 0.418 | 0.414 | 0.412 | 1.00× | 0.88–1.02 |
| Tensor | 7.003 | 7.403 | 7.328 | 0.96× | 0.69–1.15 |
| Integrated tensor | 22.404 | 15.664 | 22.582 | 1.42× | 1.37–1.54 |
| Float32 fixed control | 0.276 | 0.251 | 6.741 | 1.08× | 0.99–1.46 |
| UInt16 fixed | 6.943 | 0.791 | 6.741 | 8.68× | 8.39–8.90 |
| Int32 fixed | 8.059 | 1.048 | 7.958 | 7.55× | 6.23–8.86 |
| Float64 fixed | 7.849 | 0.891 | 8.088 | 8.58× | 4.23–10.33 |

### 9 × 64 × 129

| Operation | Shipping | Guarded | Disabled | Speedup | Range |
|---|---:|---:|---:|---:|---:|
| Short X control | 0.032 | 0.032 | 0.572 | 0.99× | 0.99–1.31 |
| Y, 3 taps | 0.629 | 0.049 | 0.599 | 12.89× | 8.08–13.26 |
| Y, 9 taps | 1.824 | 0.094 | 1.706 | 19.70× | 18.37–21.75 |
| Default Gaussian | 4.017 | 0.557 | 4.203 | 7.14× | 6.52–9.51 |
| Reflected Gaussian | 3.913 | 0.695 | 4.221 | 5.73× | 4.07–6.54 |
| Whole window | 4.835 | 2.085 | 4.561 | 2.24× | 2.02–2.47 |
| Compact Gaussian | 2.085 | 0.380 | 2.075 | 6.00× | 4.61–6.70 |
| Gaussian first X | 3.664 | 1.573 | 3.915 | 2.44× | 2.20–2.48 |
| Gaussian second X | 4.735 | 3.624 | 4.892 | 1.37× | 1.14–1.51 |
| Z, 3 taps | 0.575 | 0.036 | 0.573 | 15.90× | 13.37–16.14 |
| Z, 9 taps | 1.419 | 0.068 | 1.580 | 21.19× | 17.85–22.16 |
| Gaussian first Z | 3.889 | 0.612 | 3.710 | 6.28× | 5.43–7.10 |
| First Y difference | 0.678 | 0.081 | 0.705 | 9.10× | 7.59–11.21 |
| Sobel | 9.076 | 0.736 | 9.365 | 12.12× | 10.29–12.89 |
| Tensor | 1.497 | 0.385 | 2.037 | 4.04× | 3.59–6.49 |
| Integrated tensor | 15.339 | 6.961 | 15.677 | 2.32× | 1.85–2.48 |
| Float32 fixed control | 0.203 | 0.205 | 5.094 | 1.00× | 0.98–1.09 |
| UInt16 fixed | 5.327 | 0.686 | 5.332 | 7.82× | 6.42–8.00 |
| Int32 fixed | 6.222 | 0.761 | 5.919 | 7.92× | 7.51–8.43 |
| Float64 fixed | 6.488 | 0.800 | 6.231 | 7.95× | 5.01–9.75 |

### Repeatability and controls

A [second six-launch run](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-guarded-092ab2d/repeat/summary.csv)
used the identical executable. The 128² Float32 fixed control initially
measured 0.87× and repeated at 1.00×. The linked targeted plane loops
matched after normalizing addresses and excluding alignment instructions.
Short X at 512² measured 0.98× and 0.97× with ranges spanning parity.
The 512² unsmoothed tensor gave 0.96× in both runs. Its second range was
0.88–0.98×. It bypasses the changed smoothing loops when both scales
are absent. Check code layout and end-to-end effects on another host
before attributing this to dispatch. The integrated case improved 1.42×
and 1.43×. Neither planar Sobel nor the bare planar tensor is a claimed
speedup.

All 17,496 final visits across both runs agreed bitwise with the scalar
references. Allocation counts and workspace matched across profiles.
Only Gaussian derivatives allocated during timing, two arrays totaling
144 bytes in 2D and three totaling 216 bytes in 3D. For the volume,
default smoothing used 66,048 bytes of caller scratch, compact smoothing
132,096 and the integrated tensor 1,320,960. Axis, Sobel and fixed
convolution used zero caller scratch. Each launch retained the first
call and warm-up. The locked workspace passed 561 tests and the targeted
no-default-features run passed 34. All five independent tests passed
against the measured release cores.

## Assembly and correctness

The [linked executable](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-guarded-092ab2d/final/assembly.csv)
contains generic and guarded symbols. Direct calls are identified using
the Mach-O stub addresses. The shipping Gaussian columns and smooth X
symbols have 32 and 9 static calls to `_fma`. The new guarded pair loops
contain packed double `vfmadd213pd` instructions. The Y/Z block symbols each
contain 17 packed `vfmadd213ps` sites and a `vfmadd213ss` tail. The three
typed shipping window functions have 64 `_fmaf` sites for UInt16 and
46 and 36 `_fma` sites for Int32 and Float64. The guarded block functions
have 13 packed single, 25 packed double and 45 packed double sites,
respectively. These are counts across static branches. A call to the
macOS library does not establish how the library implements FMA.

In the [first dedicated Sobel trial](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-guarded-092ab2d/interior/assembly.csv),
three outlined `sobel_at` helpers still had 42 `_fmaf` calls each.
The interior was vectorized, yet rows on the clipped Y/Z planes still
used these helpers. This gave [3.06×](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-guarded-092ab2d/interior/summary.csv).
Forcing those helpers into the guarded context leaves 42 packed and 168
scalar single-precision FMA sites in the specialized volume function
with zero direct library FMA calls. The fallback retains 168 `_fmaf`
sites. The dispatch-disabled core has no observed hardware FMA sites.

[Independent tests](../../crates/chunkprocessing/tests/guarded_runs.rs)
cover separate owners, grid seams, physical clipping, singleton axes,
partial blocks, asymmetric coefficients, exact workspace and guards,
nearest-even ties, clamps, large Int32 samples, infinities and NaNs.
Sobel uses a separate multi-pass reference. Fused operation order,
accumulator precision, plan layout and caller-owned scratch are unchanged.

## Integration boundaries

* [axis.rs](../../crates/chunkprocessing/src/convolution/axis.rs)
  selects AVX + FMA for Float32 Y/Z blocks. The X control retains its
  existing dispatch. [mod.rs](../../crates/chunkprocessing/src/convolution/mod.rs)
  guards one-coefficient Float32 row contributions used by prepared
  Y/Z kernels, and validated UInt16, Int32 and Float64 convolution
  regions with X width three. The typed direct plane API, wider kernels
  and correlation retain the generic path. The earlier Float32 fixed
  specialization remains in place. No AVX2 requirement was added.
* [gaussian.rs](../../crates/chunkprocessing/src/convolution/gaussian.rs)
  and [smoothing.rs](../../crates/chunkprocessing/src/convolution/smoothing.rs)
  guard contiguous runs for Float32 samples. The two numerical profiles,
  dense and window scheduling, and pass order remain separate. Z planes
  and Y rows retain their existing scratch. The second derivative still
  uses its own line arithmetic. Its gains include shared smoothing.
* [sobel.rs](../../crates/chunkprocessing/src/derivatives/sobel.rs)
  selects once after volume coverage validation. No changes were made to
  the CPU helper crate, the Windows study, platform launchers or clients.
  The Intel driver and results have their own directories.

Before integration, repeat on Ryzen and EPYC with generic targets and
dispatch disabled. Check short X and Float32 fixed controls, tiny rows,
wide radii, split owners and typed stores. Test a real non-FMA processor
for fallback cost. The portable build on this Mac cannot measure the
runtime feature-miss branch. On M1 verify the same numerical cases,
workspace and dense/window throughput, especially compiler inlining
in shared generic functions. Check binary size and the binding builds
before shipping. No AMD, ARM, client or peak-RSS measurements were made here.
