# CPU portability and specialization

The platform studies linked below record past tuning decisions. Current
planar measurements are in [the benchmark table](../benchmarks/layout/planar/cross-platform.tex).
Windows and Intel macOS have not yet been rerun with the current code.

The baseline is safe Rust compiled with the target's normal release settings. It already benefits from compiler vectorization. Measurements cover Apple M1 on macOS arm64 with Rust 1.100.1 and [AMD Ryzen 7 4800HS on Windows 11](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/windows-4800hs-20aa80f/README.md) with Rust 1.101.0. The Windows results motivated instruction selection for short Float32 X passes.
The [AMD EPYC 7643 Linux probe](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/linux-epyc7643-20e3c88/summary.csv)
with Rust 1.101.0 motivated separate checks for stretch and byte reductions.

The [portable numerical contract](../spec/numerics.md) requires fused multiply-add for every convolution tap, including physical edges. Use Float64 sums for Int32, UInt32 and Float64, Float32 for smaller integers and Float32. Use Rust `mul_add` regardless of hardware support. Measure software fallback costs on generic x86-64 builds. CPU dispatch must preserve these results. For integer planes run the [native comparison](../reference/stackprocessing/integer_planes.py) separately from the hand-derived fixtures. Check UInt8 fixed rows, clipped X taps, width-one Y and Int32 inputs outside the exact Float32 integer range.

See the [Rust performance audit](PERFORMANCE_AUDIT.md) for source-level opportunities, correctness checks and proposed experiments.

## Compiler tuning policy

Prefer algorithms that reduce work or memory traffic, such as rolling
histograms, packed masks and blocked FFTs. Keep CPU specializations when
representative workloads show substantial, reproducible gains. Preserve
the portable fallback, [numerical contract](../spec/numerics.md), borrowed
layouts and workspace bounds on every target.

Leave instruction scheduling, loop unrolling and vector widths to LLVM
by default. A change in the generated instructions alone warrants no
workaround. Reconsider a compiler-specific optimization when a material
slowdown persists across toolchain versions on the same hardware. Check
unaffected kernels and the native library used by consumers before
adopting it. Investigate correctness or memory regressions immediately.

Use the [toolchain comparison protocol](../benchmarks/cpu/README.md#comparing-rust-toolchains)
when upgrading Rust or LLVM. Keep timing comparisons separate from
routine correctness tests.

## Probing a new machine

Use the [command-line CPU probe](../benchmarks/cpu/README.md) for a
single-worker comparison with a build tuned to that machine. Keep each
host’s metadata, raw samples and summary together. Inspect compile-time
and detected features before attributing a timing difference to SIMD.

## Fixed Float32 convolution

The [Intel Mac study](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-fixed-b6d84e4/README.md)
found scalar `fmaf` calls inside the original generic x86-64 fixed row.
The [fixed plane path](../crates/chunkprocessing/src/convolution/mod.rs)
shares the short-axis AVX + FMA guard for X widths 3 and 5 that fit
the row. Check the linked `with_fma…accumulate_plane` symbol when
changing the compiler or inlining. Preserve one fused operation per tap
including the clipped edges. Other widths and fragmented row traversal
remain on their previous paths.

## Short Float32 X convolution

For [axis passes](../spec/operations/axis-pass.md#short-float32-x-passes-on-x86-64)
with three or five taps the default x86-64 build checks AVX and FMA once
per plane using Rust's cached feature detection. The private
[CPU helper](../crates/chunkprocessing-cpu/src/lib.rs) isolates the one
guarded target-feature call. It requires no third-party dependency. The
[core](../crates/chunkprocessing/src/convolution/axis.rs) keeps its unsafe-code ban.
Both variants use the same validated borrows, edge rules and ordered
`mul_add` operations. LLVM generates the vector
code. AVX2 is optional. Baseline processors use LLVM's usual lowering,
which can call a software fused operation.

AArch64 including M1, other architectures and compile-time FMA builds skip
the dispatcher. Cargo enables `cpu-dispatch` by default. Direct standalone
rustc builds without the feature and the probe's portable control omit
dispatch. Use Cargo defaults to test a consumer build. Full 3D convolution,
Y/Z, longer filters and other types remain separate controls.

Inspect release assembly inside the `with_fma...fused` symbol when changing
the [row loop](../crates/chunkprocessing/src/convolution/axis.rs) or compiler. The
closure must inline into its target context. A jump to the baseline loop
can pass every numerical check yet lose the intended acceleration. See
[paired M1 and cross-target checks](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/m1-axis-dispatch/README.md).

## Integer stretch and binary reductions

The generic x86-64 build uses the same cached detection mechanism for
four more loops. The checks are independent of short X convolution.

| Loop | Features | Limits |
|---|---|---|
| Integer stretch | AVX, AVX2, FMA | Float32 arithmetic after endpoint validation for integer pairs or a full-range integer store, including Float32 sources |
| UInt8 and Int8 statistics | AVX, AVX2 | Preserve partial sums, block boundaries and merge order |
| Count nonzero bytes | AVX, AVX2 | Each nonzero sample contributes one |
| Count packed bits | AVX, AVX2 from 16 words | POPCNT on shorter spans or without AVX2, portable fallback |

[Packed counting](../spec/operations/binary-images.md#packed-population-count-dispatch)
uses the same exact sum of UInt64 population counts on every path.
In [three-host testing](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/x86-ae04e2a.md)
the AVX2 reduction won all 72 same-buffer pairs. This justifies enabling
`x86-packed-count` by default. Combined threshold and count improved
by about 1% on those workloads. The cutoff is in words across the
validated mask, independent of the number of rows.

## Default image kernels by build target

Cargo enables `x86-image-defaults` for the core, native binding library
and standard CPU probe. Target selection happens at compile time. Existing
AVX, AVX2 and FMA checks still protect each specialized call. The same
library serves Python and .NET. Neither caller needs a new option.

| Build target | Radius-one UInt16 maximum | Five-tap Float32 X convolution |
|---|---|---|
| x86-64 Linux | AVX2 on full-width 3D rows | Ordinary fused loop |
| x86-64 macOS | AVX2 on full-width 3D rows | [Groups of 32](../spec/operations/axis-pass.md#five-tap-grouping) at widths ≥512 with AVX and FMA |
| x86-64 Windows | Ordinary loop | Ordinary fused loop |
| AArch64 and other targets | Existing target loop | Existing target loop |

The [native comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/x86-3fc118f.md)
found 192 maximum wins in 192 pairs across dense and independently
allocated planes. The [placement follow-up](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/x86-bf45051.md)
confirmed a 1.55% three-tap loss on Windows Ryzen in the maximum build.
Changing a runtime CPU check cannot undo a change in the linked code,
so Windows keeps the previous kernel selection at compile time.
For a maximum-heavy Windows build, add
`--features chunkprocessing/x86-maximum-trial` to the native Cargo build
and measure the workload.

On the Intel Mac, grouping beat the ordinary five-tap loop in 64/64
pairs at widths 512 and 1024. The smaller width is the conservative
cutoff. Narrower rows retain the ordinary loop. The policy extrapolates
to other x86-64 Macs and wider rows. Performance on those machines
remains unverified. Neither AMD machine benefited from forcing grouping.
These decisions apply to the build target, with no CPU brand lookup.
All paths preserve the same tap order, edges and scratch bounds.

### Deferred Intel Mac optimization

For v0.2.0 keep the 512-pixel cutoff. On one Core i5-5287U, the
[default-build sweep](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/defaults-ad16c33.md#intel-mac)
showed a median 16.8% increase in five-tap Float32 X pass time across
ten shapes below the cutoff. At and above it, 21 of 24 shapes improved
against `aea0c1d` and 20 of 24 against `ae04e2a`.
Both earlier baselines used the same Rust 1.101.0 and LLVM 23.1.8 as the
new build. The cause remains unconfirmed. Recheck narrow rows at the next
toolchain upgrade. This observation does not block v0.2.0.

### Comparing builds

Use the [normal probe](../benchmarks/cpu/README.md) for today's Cargo
defaults. The [native comparison](../benchmarks/cpu/NATIVE.md) and
[isolated probe](../benchmarks/cpu/ISOLATION.md) reproduce fixed feature
combinations. The comparison features `x86-maximum-trial` and
`x86-axis-trial` force eligibility for maximum and grouping respectively
on x86-64. `x86-image-trials` enables both alongside packed counting.
Even the forced builds require the respective hardware features.

The [CPU helper](../crates/chunkprocessing-cpu/src/lib.rs) checks features
once per span. Builds which already target the requested features use the
loop directly. LLVM lowers the same expression for the fallback, including
software fused arithmetic where needed. Keep the closure inlined and
inspect the specialized symbol when changing compilers. AArch64 keeps
its existing direct loops and dot-product specialization. See the
[numerical criteria](../spec/numerics.md#short-integer-stretch-and-byte-reductions-on-x86-64)
and [M1 controls and x86 checks](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/m1-byte-dispatch/README.md).

## Arithmetic and instruction selection

The [operator measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/operators/README.md) compare
the same input and destination addresses with the Rust kernels at
`262d89c`. See the [acceptance criteria](../spec/numerics.md#cpu-optimization-acceptance).
Rust selects the scalar type at compile time. LLVM selects instructions
for the build target. The following decisions require no new runtime
dispatch, public CPU flags, dependencies or unsafe code.

| Family | Implementation and limits |
|---|---|
| Integer saturation | [SaturatingFrom](../crates/chunkprocessing/src/types/conversion.rs) exposes each exact integer clamp to the caller's vectorizer. Float-to-integer stores retain nearest-even rounding and NaN to zero. A rounded right shift or rounded pair average has different tie behavior. The [flat grayscale differences](../crates/chunkprocessing/src/morphology/mod.rs) explicitly wrap. [Non-flat morphology](../crates/chunkprocessing/src/morphology/structured.rs) keeps signed heights and intermediate extrema wide until the final store. Saturating each intermediate would change both contracts. |
| Fused arithmetic | [Convolution](../crates/chunkprocessing/src/convolution/mod.rs), [Gaussian](../crates/chunkprocessing/src/convolution/gaussian.rs), stretch and [tensor scores](../crates/chunkprocessing/src/derivatives/response.rs) already request fused operations where specified. A negative multiplier expresses a fused subtraction. Keep real coefficients, tap order and accumulator width. A fixed-point or pairwise integer dot product would need a separate exactness and overflow proof. |
| Widening and dot products | [Statistics](../crates/chunkprocessing/src/statistics/mod.rs) accumulates 32,768 byte samples at a time in Int32. Even 32,768 × 255² = 2,130,739,200 fits. On AArch64 with `dotprod`, translate UInt8 by −128 in registers for signed dot products. The centered numerator nΣx² − (Σx)² is translation invariant. Restore the exact sum before computing the mean. All other builds accumulate unshifted bytes. Keep Int64 for 16-bit samples and Int128 for the centered numerator. |
| Extrema | [Window extrema](../crates/chunkprocessing/src/morphology/extrema.rs) initialize full output rows from the first group of up to three real inputs. Partial rows still use a neutral initial value and explicit side halos. Integer min/max vectorize directly. Floating total order and the optional NaN propagation policy require their own comparisons. |
| Mask logic and population count | [Binary lines](../crates/chunkprocessing/src/morphology/ball.rs) combine the center with the signed forward neighbor in one pass, then fold any remaining offsets. Keep canonical 0/1 bytes through the .NET boundary. A popcount discards positions. Converting for [one horizontal pass](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/operators/README.md#packed-mask-control) costs more than it saves. The [full-chain experiment](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/packed/README.md) finds time and memory savings on M1 when intermediate planes stay packed through opening and closing. Default masks remain byte-addressable. The [packed API](../docs/API.md#packed-binary-images) uses native words and UInt64 counts. |
| Two-field cross | One loop over six borrowed inputs and three outputs. Preserve separate products in Float32 and Float64. | [M1 measurements and cancellation controls](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fields/README.md). Check disassembly for contraction and vector tails. |
| Vector math | [Projection and constant-vector cross product](../crates/chunkprocessing/src/linear_algebra/mod.rs) reuse 4,096-sample blocks on AArch64. Other targets and short spans use the direct rows. Preserve Float32 product rounding and XYZ order. For example, 4097² rounds to 16785408 in Float32. Subtracting that rounded value gives zero, while a fused operation gives one. See the [cancellation test](../crates/chunkprocessing/tests/cpu_operators.rs). Keep exact square root and division for normalized vectors. |
| Absolute differences | [Registration](../crates/chunkprocessing/src/registration/mod.rs) uses Euclidean point distances. A sum of absolute byte differences would change the metric. Revisit `abs_diff` with a widened sum if an image block matching operation needs that metric. |

Do not set `target-cpu=native` on package builders. Retain the generic
target and check the shipping build against the portable and native
controls on each host.

## Where to look

Run `rg 'CPU tuning|CPU numerics' crates/chunkprocessing/src`. A tuning choice may change after measurement. A numerical choice affects compatibility and requires an oracle before it changes.

| Location | Current decision | What to verify on another build |
|---|---|---|
| [Batched eigensystems](../crates/chunkprocessing/src/linear_algebra/batched.rs) | Load the six named planes directly and inline the common root calculation in each specialized loop. | [M1 measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/SYMMETRIC_TENSOR.md). Check for helper calls inside the sample loop, register spills and code size. Compare ordinary and repeated eigenvalues separately. |
| [Intensity stretch](../crates/chunkprocessing/src/types/transform.rs) | Check once whether the affine map reaches the requested integer output endpoint after clamping. AArch64 rounds Float64 to Int64 before saturating 32-bit stores. | [M1 measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/TYPED.md#mixed-type-stretch). Check ties, cancellation, full-range saturation and scalar tails on other architectures. |
| [Ordered replay](../crates/chunkprocessing/src/statistics/equalization.rs) · `validate` | Independent prefix and rank checks allow vectorization while rejecting invalid state before writes. | [Measure small and large calls](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/REPLAY.md) with full UInt16 support. Preserve Float64 FMA and final nearest-even rounding. |
| [Noise](../crates/chunkprocessing/src/noise/mod.rs) | One generator position per active sample. Rejection draws cannot shift the next sample. | Check Philox vectors and split invariance per build. Compare moments across targets where transcendental implementations can differ. |
| [Resize](../crates/chunkprocessing/src/resampling/resize.rs) and [affine](../crates/chunkprocessing/src/resampling/affine.rs) | Resize reuses one or four input rows. An affine transform checks up to two cached owners for each sample. | [Measure](../benchmarks/layout/README.md#traversal-across-operations) singleton, independent planes, uneven slabs and X seams. Include non-monotone owner changes and exact integral samples. |
| [Gaussian first pass](../crates/chunkprocessing/src/convolution/gaussian.rs) | Up to nine references to complete XY owners on the stack, including pitched XY. Reuse an X row across all taps. | Check both pass orders, wide Z support, X seams and clipped outputs. Nine covers a common radius-four support. It is an optimization threshold only. |
| [Window traversal](../crates/chunkprocessing/src/types/window.rs) | Uniform slabs use a relative index. Threshold, crop and Gaussian identity share a traversal of contiguous intersections. Full-width radius-one extrema cache up to three owners on leading-axis slabs. | [Owner measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/WINDOWS.md#threshold-and-maximum-owner-lookup). Compare fixed addresses and independent slabs, including clipped lists, dense input and split X rows. |
| [Threshold and pairwise comparison](../crates/chunkprocessing/src/types/threshold.rs) | Dispatch the comparison once per run. Zip input and output directly for scalar thresholds. Packed masks share 1024-sample blocks across rows without padding. | On M1 the way iterators are paired affects vectorization. Check exact 0/1 bytes, extremes, offsets, short tails and widths on either side of 64. [Threshold measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/THRESHOLD.md) |
| [Maximum](../crates/chunkprocessing/src/morphology/extrema.rs) · `maximum_into` | Reduce other axes first, then apply X once in place. Combine three contiguous rows per update. Three is a grouping choice independent of SIMD lane count. | Compare order and grouping independently. At 512 × 512 on M1 grouping saved 36% with vectorization and under 1% with vectorization disabled. Test partial X, split rows, all axes and short groups. [Controlled comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/FILTER_SIMD.md#what-contributes-to-maximum-speed) |
| [Float32 median](../crates/chunkprocessing/src/median/float.rs) | Count both strict sides of four candidate keys over a rolling cube. The M1 build vectorized comparisons and reductions. | [Plane timings](../benchmarks/median/FLOAT.md). Check generated instructions and full-range noise as well as ramps on other CPUs. Keep the explicit NEON partition experiment out of production. |
| [Integer median](../crates/chunkprocessing/src/median/integer.rs) | 16 UInt8 or 8 UInt16 lanes for 3³. Keep 64 columns including halos for UInt8, pack fine UInt16 counters at 5³. | [M1 plane measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/median/PRODUCTION.md). Check packed min/max, short rows, full-range input, histogram cache pressure and pool capacities on other processors. |
| [Median](../crates/chunkprocessing/src/median/mod.rs) · `MAX_ROWS` and `copy_rows` | Cache up to 121 row references per output row and specialize copies of length 3, 5 and 7. Wider or fragmented support can use the general gather. | Compare [dense, slab and pinned plane calls](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/MEDIAN.md) on the target. Preserve total order for floating samples and check stack use per worker. |
| [Convolution](../crates/chunkprocessing/src/convolution/mod.rs) · `accumulate_full_row`, `accumulate_fixed` | Specialize X widths 3, 5, 7, 9 and 11. The shifted-row loop handles the others and rows shorter than a kernel. | Check register spills, edge cost, unaligned rows and tails. Keep ZYX order and one rounding per fused term. Compare output bits with a scalar FMA loop. [Results](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/FILTER_SIMD.md#float32-convolution) |
| [UInt16 convolution](../spec/operations/convolution-3d.md#uint16-fixed-plane) · `convolve_plane_into::<u16>` | Up to 128 Float32 partial sums per worker. Fused multiply-add matches the M1 low-level library. | Compare the [generic paths](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/GENERIC_CONVOLUTION.md). Run the [native comparison](../reference/stackprocessing/u16.py) before dispatch. Check tie cases, support across block boundaries and cost on CPUs lacking hardware FMA. |
| [Gaussian](../crates/chunkprocessing/src/convolution/gaussian.rs) · `reflect_forward`, `reflect_x` | Accumulate up to 64 contiguous samples per block. Pair opposite X borders when disjoint. The block size has no measured optimum. | Recheck [individual passes and full ZYX timings](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/GAUSSIAN.md), widths around block boundaries, overlapping borders and split rows. |
| [Gaussian](../crates/chunkprocessing/src/convolution/gaussian.rs) · `pairwise_sum` | Use binary64 pairwise normalization and one FMA per symmetric pair at every radius. Integer truncation can expose a one-bit difference in weights. | Check [singletons and intermediate results](../spec/operations/gaussian-3d.md#evidence) and split spans against the scalar fused calculation. |
| [Wide correlation](../crates/chunkprocessing/src/convolution/mod.rs) · `short_row`, `correlate_wide_into` | Reuse contiguous input runs across X taps. Combine three or five taps on complete runs. Preserve each output's ZYX order. | [M1 results](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/WIDE.md) cover three and seven taps per axis. Recheck fragmented rows, narrow images and targets without hardware FMA. |

The [additional CPU measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/EXTENSIONS.md) include two .NET compilation settings. Repeat the matched scheduling and warm-up conditions when comparing platforms. FFT trigonometry and eigensolvers need numerical checks on each platform. The M1 phase probe found a one-ULP difference for `atan2f(-0,-1)`. The negative real axis now uses Float32 π with the sign of the imaginary zero. Compare isolated eigenvectors up to sign and repeated eigenspaces via projectors.

The [Float32 axis comparison](../reference/README.md#float32-axis-probe) on M1 shows why the old fixed and axis kernels sometimes disagreed. The same fused accumulation now applies to both. The old C++ X pass still rounds some products separately. Compare against scalar FMA on each target and record differences from the consumer independently.

### Float32 FMA spot check on Apple M1

One worker, Rust 1.100.1 release, before and after the Float32 change. Each call writes one 512 × 512 center plane from three preallocated Float32 planes. X uses only the center plane. The 7³ support is clipped to the three available Z planes at the physical boundaries. The same Python ctypes driver alternated library order, warmed each up for two batches, then took the median of 18 batches of five calls. Each cell gives milliseconds per call. Both builds matched their respective scalar C calculations bit for bit over the entire output, using explicit `fmaf` and implicit contraction disabled. These measurements exclude managed scheduling and I/O.

| Operation | Previous arithmetic | Fused throughout |
|---|---:|---:|
| X sixth difference | 0.269 | 0.260 |
| Fixed 3³ | 0.568 | 0.558 |
| Fixed 7³ with three contributing Z planes | 3.254 | 2.764 |

This local comparison gives no evidence of a slowdown. Small differences can fall within timing variability. Recheck full support and other CPUs before drawing throughput conclusions.

## Scalar specialization check on Apple M1

The first generic Gaussian build moved specialization into the FFI crate. Its release assembly called the reflection helper inside the sampling loop. A 64 × 96 × 128 UInt16 reflected Gaussian with sigma one took 16.57 ms against 15.02 ms on the previous build. Inline hints on the former `reflected` helper and `Boundary::map` made that calculation visible to the compiler again. The current `reflected_pair` handles distances up to the axis length without division. Preserve the existing order of floating operations.

A local repeat compared the Python functions from d70bd2f against the new dtype-dispatched functions on matching native builds. Both used the same source and destination addresses, one worker, release compilation and preallocated scratch. Alternate old, new, new, old three times. Discard one warm-up per group and take the median of 18 calls per version. Check the full output after each group. Timings are local observations in milliseconds.

| Operation | Previous | Generic |
|---|---:|---:|
| UInt16 threshold | 0.0457 | 0.0465 |
| UInt16 maximum | 0.747 | 0.747 |
| UInt16 minimum | 0.755 | 0.757 |
| UInt16 median, radius 1, depth 4 | 16.99 | 16.48 |
| UInt16 Gaussian | 14.89 | 14.93 |
| Float32 correlation, 3³ | 2.058 | 2.093 |
| Float32 linear resize to 56 × 119 × 123 | 37.30 | 36.86 |
| UInt16 maximum, 256 × 512 × 512 | 40.78 | 40.75 |

Default input shape here was 64 × 96 × 128. Large maximum timings varied with the destination allocation. Compare releases on the same buffers before attributing a difference to dispatch. These checks cover established paths only. Measure new types and other processors separately.

## StackProcessing plane bindings

[Plane window timings](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/PLANE_WINDOW.md) cover exact and
reused input intervals. The derivative kernels resolve their input
descriptors once per output plane. Keep this outside the edge loops
and test narrow images as well as long interior rows.

The [plane comparisons](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/PLANES.md) use the M1 lowlevel build. Its explicit-spacing interpolation and Euler mapping use binary64 fused multiply-add. The fused derivative path keeps Float32 stores between successive first differences and computes the trace in component order. The interior row loops expose contiguous spans to the vectorizer. Sobel uses a shared inlined 3 × 3 × 3 calculation with a separate path at cell seams. Retest generated code, edges and very thin volumes on other processors. The performance advantage over a preallocated Rust axis sequence varies by operation and size.

## When a second implementation earns its place

1. Start with the marked loop. Inspect the release binary and measure the same data and output policy on that host. Keep a portable implementation that passes the shared fixtures. Retain the current public Rust, C, Python and .NET signatures.
2. Share validation, halo lookup, edge handling and owner lifetimes. Extract only the measured inner loop behind a private function taking checked slices and scalar parameters. Compare both functions directly in tests. Avoid an abstraction layer while only one implementation exists.
3. Prefer normal target compilation. A future optional instruction set must have a safe fallback on CPUs that lack it. If needed, choose the implementation once outside the row loops using Rust's platform feature checks. Keep processor details out of clients. Never distribute a generic binary compiled with `target-cpu=native`. Keep `forbid(unsafe_code)` in the core. Any required unsafe intrinsics belong in a separately reviewed implementation with a safe boundary.
4. Require the same output, error-before-write behavior, alignment support and memory bounds. Recheck actual host calls, realistic shapes, odd widths, tiny inputs and multiple workers. Avoid enabling a variant on a new architecture based on an M1 result or a shared CI timing alone.

## Comparing hosts

Use the [benchmark commands](../benchmarks/README.md) with both revisions on the same host. Record CPU, OS, compiler and LLVM versions, target flags, worker count, build revisions and input hashes. Retain first calls, warm-ups and steady samples, reverse launch order and report variation. Check the entire output. Treat the [OS test matrix](../.github/workflows/rust.yml) as correctness coverage when it runs. Cross-compilation and disabling SIMD on one processor cannot establish performance on another.

## FFT plans

The optional [FFT implementation](../crates/chunkprocessing/src/fft/transforms.rs)
uses RealFFT or RustFFT on contiguous X. The internal
[chunkprocessing-fft crate](../crates/chunkprocessing-fft/src/lib.rs)
plans Y, Z and standalone batches. The same plan covers dense storage,
independent planes and uneven slabs. The logical signal length and batch
width determine the arithmetic. Physical splits can change how many
signals travel together during gather and scatter.

With the default CPU dispatch, macOS arm64 builds with NEON use
[radix-4 butterflies](../crates/chunkprocessing-fft/src/radix4.rs)
for strided lengths 256 and 512. The 512-point case ends with a radix-2
stage. Four neighbouring signals occupy SIMD lanes. Fixed-volume
plans stage 16 signals at widths of at least 2048 and four below that.
A standalone axis already reserves 16 lines. It uses them from 1024
signals, or 256 when each block contains one sample position. The
[M1 staging experiment](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/m1/groups.md) checks bitwise
agreement between the two transfer sizes. Inactive tail lanes are zero in scratch.
Inverse scaling and bit reversal happen on scatter. The public complex
layout retains four-byte alignment. The helper uses intrinsics and a
checked scratch reinterpretation. The image crate remains safe Rust.

For other lengths, targets and builds without CPU dispatch, RustFFT
processes groups of up to 16 signals at lengths 16–511 on x86-64 and
16–512 elsewhere. Other lengths use up to eight, with smaller groups
at the tail. RustFFT retains its own
CPU selection. To exercise this route locally run
`cargo test --locked -p chunkprocessing --no-default-features --features fft --test fft --test window_allocations`.
Use the plan's workspace query on each build. At 512 points the largest
specialized line buffer uses 64 KiB with no extra butterfly scratch.
Equal Y and Z lengths share the immutable coefficient table.

The [EPYC, Ryzen, Intel Mac and M1 comparisons](../benchmarks/cpu/CPU_REVIEW.md)
motivate a compile-time x86-64 limit of eight at length 512. The staging
area for 16 or more signals falls from 64 to 32 KiB plus RustFFT scratch.
The same selector governs strided Y and Z, dense and fragmented buffers,
both directions and the plan's workspace query. All four hosts retain
eight at length 1,024.

The preserving inverse can gather directly from its read-only source
on a first pass of 512–1024 rows with a stride of at most 8 KiB.
Other cases use a linear copy followed by in-place passes. On M1 the extra sequential
copy was cheaper than writing separate widely strided output at 512³.
See the [M1 measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/m1/integrated.md) for the
length decisions and [earlier controls](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/m1/phases.md).
The [first measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/README.md)
cover macOS arm64 only. Require the direct DFT and relative L2 checks on
every target. Different FFT decompositions can change the last bits.
