# Portable CPU numerical contract

This is the ChunkProcessing contract for Windows, Linux and macOS. Target verification is separate. Initial evidence comes from Apple M1 and the local StackProcessing lowlevel release, with source at b6fcde8d plus the consumer's working edits. The [operation index](README.md) specifies [reflected Gaussian](operations/gaussian-3d.md) and [median total order](operations/median.md). Preserve the specified precision, reduction order, borders and conversion points across storage partitions, optimization levels and processors. Do not select different arithmetic by CPU. Use ordinary IEEE binary32 and binary64, gradual underflow and round-to-nearest ties-to-even. Modified host rounding or flush-to-zero modes are outside this contract.

## Acceptance evidence

1. State the operation, support, coordinate convention, precision,
   intermediate rounding, final conversion and exceptional-value policy.
   Distinguish the exact mathematical value from the value representable
   in the requested destination.
2. Establish independent expectations first. Use hand calculations and
   direct enumeration with arbitrary-precision integers where practical.
   For floating work use analytic identities or a higher-precision
   formulation that does not repeat the production algorithm. Set error
   budgets before implementation. Separate rounding near a tie from
   errors in support, coordinates or boundaries.
3. Run deterministic cases without SciPy on Windows, Linux and macOS.
   Compare exact integers and specified bit patterns, including signed
   zeros where significant. Check NaN classification and infinity signs
   separately. Compare supported equivalent paths, partitions, vector
   tails and optimization levels under the same rounding contract.
4. Use SciPy as a reference implementation. A disagreement prompts
   investigation. Record a minimal reproducer, version and platform,
   independent expectation, observed result and explanation. Keep known
   differences visible even when a later reference release changes.
   Preserve existing consumer profiles until adoption is explicit.

## Division and scaling

Assess a divisor relative to the scale and uncertainty of its inputs.
Document the zero case and test small nonzero values separately. A fixed
epsilon cutoff can erase valid results when the units change. For ratios
of differences, check cancellation against an independent reference with
nearly equal inputs and a large common offset.

Prefer one final division when the intermediate products retain their
range and accuracy. Scale intermediate terms when powers or products could
overflow or underflow before a representable result is reached. Move
invariant work into coefficient preparation where possible. Multiplying
by a rounded reciprocal can change the last bit or overflow even when
the quotient is finite. Verify any such substitution against the operation's
rounding and exceptional-value contract.

For example, [Gaussian partials](operations/qim3d-extensions.md#gaussian-derivatives)
incorporate the scale into the weights before processing the image.
The pixel loop combines symmetric samples without dividing their difference
by a small scale.

## CPU optimization acceptance

Apply the same rules in vector lanes and scalar tails. Prefer portable
Rust with compile-time instruction selection. Keep the default target
usable on the supported baseline CPUs. A faster host or extra instruction
set must never be required to read a given image. Retain the operation's
existing rounding points. A small average error cannot justify an
outlier beyond the numerical contract.

For the following optimizations require exact results against the previous
implementation, including finite Float32 bits and signed zeros. Check NaN
classification separately. Preserve length checks before mutation, the
existing caller buffers, constant local storage and zero kernel allocations.

* [Typed spans](operations/typed-spans.md) — integer casts clamp the exact
  source to the destination range before narrowing. Check all 30 distinct
  integer pairs, including negative values and both 32-bit extremes. The
  optimized cross-crate loop should have no per-pixel conversion call.
* [Statistics](operations/typed-spans.md) — for byte inputs keep the
  existing 2²⁰-sample outer blocks and Float64 merge order. Exact partial
  integer sums and sums of squares may use narrower registers if proven
  safe even for a constant image of the largest magnitude. Test lengths
  either side of every internal block size.
* [Components](operations/cpu-extension.md#components-and-color) — projection
  evaluates each row as `(a*x + b*y) + c*z` with separately rounded
  Float32 products and sums. Cross products subtract separately rounded
  products. For [two XYZ fields](operations/typed-spans.md#two-field-xyz-cross-product)
  keep the two multiplies and subtraction in the component precision.
  Test cancellation, shared input slices and scalar tails.
* [Mixed stretch](operations/typed-spans.md#fusion-conditions) uses
  pair-dependent precision and one destination conversion. Intermediate
  clipping, rounding or precision changes can make fusion observable.
* [Binary lines](operations/binary-morphology.md) — a length-two pass
  combines the center and the signed forward neighbor. Preserve canonical
  bytes, including zero exterior independently on every axis. Test all
  directions, erosion and dilation, singleton axes and odd widths.
* [Window extrema](windows.md) — preserve the storage order including
  signed zero and NaN bits for total-order selection. Test clipped and
  full rows, short groups and split owners.

Inspect optimized assembly and compare alternating warmed batches on
identical inputs. Retain changes with a repeatable benefit and no
systematic slowdown on the measured workloads. Report other targets'
code generation and execution results separately.

## Fixed and axis plane calls

Follow the [convolution type table](operations/convolution-3d.md#rust-calls)
for windows, fixed planes and axis passes. Start at +0, use finite coefficients
and visit samples in ZYX order with X fastest. Reverse kernel indexing for
convolution and use stored order for correlation. Omit exterior taps without renormalization.
Use one correctly rounded fused multiply-add per term. Keep the assigned
precision across all terms, edges and partitions. Each single-axis fixed kernel
must match its axis call bit for bit. Agreement across different types requires
the same accumulator precision and representable results.

Int32 and UInt32 convert directly to Float64 with exactly widened Float32 taps.
Version 0.1.0 rounded Int32 16777217 to 16777216 even with an identity kernel.
The new result is 16777217. With unit weights the sum of [16777217, 1,
−16777216] is now 2. Twice the largest finite Float32 weight fits in Float64,
so opposite such terms now cancel exactly. Float32 correlation, finite
differences and the Float32 Gaussian and box passes retain binary32 arithmetic.
Reflected Gaussian and wide correlation use the binary64 rule below.

**Intentional change from StackProcessing on M1.** Some C++ Float32 paths rounded products separately, including fixed kernels and groups of four taps in X or width-one Y. The original sixth-order [axis witnesses](operations/convolution-3d.md#stackprocessing-axis-compatibility-limit) distinguish the results. Always use fused arithmetic, even on targets without hardware acceleration.

Some C++ integer paths rounded products separately for groups of four or eight taps depending on type and clipping. For samples [1,7,0,0,0] and convolution taps [0,0,0,float32(1/7),−0.5], the split second product yields exactly 0.5 after addition and stores 0. Fusing yields 0.5000000596046448 and stores 1. Both UInt8 and Int8 now store 1 at the X center. With extreme coefficients, fusion can also avoid intermediate product overflow. Do not assume differences are bounded by one intensity level.

Integer stores round once to nearest even and saturate to the destination range. NaN maps to zero, infinities to the corresponding endpoint. Store after **each** separable pass. For Float32 require finite inputs and representable partials. Do not scan images for eligibility. Require exact integer results and exact bit patterns for specified Float32 rounding witnesses. Report external Float32 differences exceeding 1e−6 + 1e−6 × |reference|. Validate changed results against a correctly rounded FMA calculation in tap order. Keep the legacy tolerance as a compatibility diagnostic. Consumer rollout remains a separate decision. [Dense correlation](scalar-types.md) shares the convolution precision table. No FFT, Gaussian planning or consumer dispatch changes follow from this specification.

## Wide correlation and reflected Gaussian

Use binary64 fused multiply-add with one rounding per term. [Wide correlation](scalar-types.md) starts at +0, visits each contributing tap in Z, Y, X order with X fastest and converts once at the end. [Reflected Gaussian](operations/gaussian-3d.md) applies Z, Y, X passes with a typed store between passes. Start at +0, fuse the center term, then fuse one weight times each symmetric pair sum, outermost first. Preserve the existing binary64 coefficient normalization. Never choose between separate and fused operations by radius, alignment, vector width, compiler or CPU. A platform's exponential function may still round computed weights differently.

For locality, accumulate adjacent X outputs together even when the kernel runs along Y or Z. Keep the same per-output tap order over dense, slab and grid storage. Processing order across independent outputs is free. Neither a full transpose nor an assembled halo is required. Historical SciPy rounding is comparison evidence. Use the specified fused arithmetic as the oracle.

## Interfaces and resource bounds

Rust accepts full borrowed XY planes in a [PlaneWindow](windows.md#full-xy-plane-windows).
Use `convolve_plane_into(src, z, kernel, dst)` with a contiguous origin-zero
ZYX kernel view or `convolve_axis_plane_into(src, z, axis, taps, dst)`.
The volume and kernel have independent `Shape<3>` values. The global plane
index uses `usize`. Both operations support all eight Rust types and return
`Result<(), ImageError>`. A single UInt8 value of 5 with a one-tap
Float32 weight of 0.1 produces 0.

The [private C header](../crates/chunkprocessing-ffi/include/chunkprocessing.h) uses cp_v1_convolve_{u8,i8,u16,i16,i32} and cp_v1_convolve for fixed Float32, and cp_v1_convolve_axis_{u8,i8,u16,i16,i32,f32}. Same typed input and output. The .NET methods have concrete overloads for byte, sbyte, ushort, short, int and float. Median planes support byte, ushort, int, float, long and ulong.

```csharp
int Native.PlaneWorkspaceBytes(int planeCount)
void Native.ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
    ReadOnlySpan<float> weights, Span<T> output, Span<byte> planeWorkspace = default)
void Native.ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
    Span<T> output, Span<byte> planeWorkspace = default)
void Native.MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
    Span<T> dst, Span<T> scratch, Span<byte> planeWorkspace = default)
```

All positive odd extents that fit the actual buffers and checked index arithmetic are eligible. The [axis query](operations/axis-pass.md) also gives the fixed support with Axis.Z and tapCount = kz. Pass only real planes in ascending Z over [max(0,z−r), min(D,z+r+1)), with r = kz/2 for fixed or half the Z tap count for a Z pass. X and Y always take one plane. Use [MedianRequirementsFor](operations/median.md) for median support and typed selection scratch. Dense median also accepts feasible UInt32 radii. Shape-aware queries ignore singleton axes even if the conservative cube would overflow. Require positive extents and exact active lengths.

On 64-bit .NET request PlaneWorkspaceBytes(planes.Length). Up to 64 actual inputs use the stack. For larger windows supply at least 32 bytes per actual plane aligned to 8, exclusive of inputs, weights, output and typed scratch. The adapter clears the active table on return including partial pin failures. Reserve independent workspace per worker. For example, 65 Z planes require 2080 bytes, a 65-tap X pass requires none. The native side borrows the validated table directly. Keep the bounded 128 Float32 or 64 Float64 partial sums for integer and axis convolution, and the [minimum or preferred median scratch](operations/median.md#preferred-integer-workspace). No image conversion, heap allocation, copied halo or worker pool. Reject incomplete windows, aliases, invalid dimensions, insufficient capacity or overflow before pixel writes. Managed spans and byte rentals must fit their respective Int32 lengths. Unused rental capacity outside the active span remains untouched. Host lifetime and budgeting follow the [binding contract](bindings.md).

## Short integer stretch and byte reductions on x86-64

Keep the public interfaces, validation, storage and fallbacks of
[typed spans](operations/typed-spans.md) and [binary images](operations/binary-images.md).
Select instructions once per call, independently for these three operations.
Check each required feature before entering specialized code. Preserve the
ordinary LLVM path when dispatch is disabled. Other architectures keep
their existing code, including AArch64 dot products.

| Operation | Eligible work | Required result |
|---|---|---|
| `View::stretch_into` | AVX2 and FMA for clamped integer pairs and eligible full-range integer stores with Float32 working precision | Exact rounded, saturated output. For [0,4000] → [255,7], the rounded Float32 scale gives 23 at 3750. Splitting the multiply and add incorrectly gives 22. Preserve endpoint checks, constant ranges and the Float64 paths. |
| `Statistics::of` | AVX2 for UInt8 and Int8 | Identical records including the centered moment. Preserve 2¹⁵ integer partials, 2²⁰ outer blocks and ordered floating merges. |
| `BinaryView::count` | AVX2 for byte truth and packed spans from 16 words, POPCNT for shorter or non-AVX2 packed spans when available | Each nonzero byte counts once. Count all active bits of validated words, including short final rows. Accumulate in UInt64. |

Test misaligned starts, vector boundaries, zero-length typed spans, signed
extremes, partial blocks, reversed ranges, scratch-free execution and guard
regions. Check full masks and separate the cost of counting already validated
views from creating masks and validating padding in the CPU probe.

## x86-64 image kernel selection

With Cargo defaults, use the AVX2 specialization for full-width 3D
UInt16 radius-one maximum on x86-64 Linux and macOS when AVX and AVX2
are available. Preserve the existing Windows loop by default. Keep
the explicit maximum feature for the isolated comparison and for
Windows workloads dominated by maximum. Unsupported CPUs use the same
portable calculation. Minimum, clipped X regions, other types and
other ranks retain their existing paths. See the [five-tap selection
rule](operations/axis-pass.md#five-tap-grouping) for X convolution.

Compare [default packed counting](operations/binary-images.md#packed-population-count-dispatch)
with the POPCNT control and an independently accumulated reduction.
Validate the borrowed words once. Include unaligned vector starts,
word and row tails, invalid padding, zero and full masks, and the
combined threshold and count. The sum is exact in UInt64.

For radius-one UInt16 maximum, compare the ordinary full-row loop with
the same computation compiled for AVX2. Check both dense and independent
planes, clipped destination regions, axis selection, vector tails and
physical faces against a direct neighbourhood scan. Preserve signed,
floating, mixed storage and minimum paths. Both trials require exact
results, intact guards, zero timed allocations and no image scratch.
Keep CPU checks outside pixel loops. Test the fallback on a baseline
build and measure candidates against the current shipping profile on
the same host before promotion.
