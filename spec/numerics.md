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

## Fixed and axis plane calls

Apply finite binary32 coefficients as supplied, X fastest, in Z then Y then X order. Omit taps beyond physical edges without renormalization. Start each output at +0. Convert each source sample directly to binary32 before multiplication. A one-tap identity maps Int32 16777217 to 16777216. Keep the running sum in binary32.

**All six plane types** use one correctly rounded Float32 fused multiply-add per contributing tap, in supplied order. This applies to every axis, kernel length, physical edge and chunk layout. Never round the product separately, widen the accumulator or reassociate terms. A single-axis fixed kernel and the corresponding axis call must produce identical output, including Float32 bits. Nonnegative inputs representable in several integer types must yield the same result wherever the output fits all of those types.

The same rule applies to Rust Float32 window convolution, dense Float32 correlation, finite differences and zero-exterior Gaussian and box passes. Preserve each typed intermediate between passes. Reflected Gaussian and wide correlation use the binary64 rule below. These choices do not change Int32 input precision.

**Intentional change from StackProcessing on M1.** Some C++ Float32 paths rounded products separately, including fixed kernels and groups of four taps in X or width-one Y. The original sixth-order [axis witnesses](operations/convolution-3d.md#stackprocessing-axis-compatibility-limit) distinguish the results. Always use fused arithmetic, even on targets without hardware acceleration.

Some C++ integer paths rounded products separately for groups of four or eight taps depending on type and clipping. For samples [1,7,0,0,0] and taps [−0.5, float32(1/7),0,0,0], the split second product yields exactly 0.5 after addition and stores 0. Fusing yields 0.5000000596046448 and stores 1. Both UInt8 and Int8 now store 1 at the X center. With extreme coefficients, fusion can also avoid intermediate product overflow. Do not assume differences are bounded by one intensity level.

Integer stores round once to nearest even and saturate to the destination range. NaN maps to zero, infinities to the corresponding endpoint. Store after **each** separable pass. For Float32 require finite inputs and representable partials. Do not scan images for eligibility. Require exact integer results and exact bit patterns for specified Float32 rounding witnesses. Report external Float32 differences exceeding 1e−6 + 1e−6 × |reference|. Validate changed results against a correctly rounded FMA calculation in tap order. Keep the legacy tolerance as a compatibility diagnostic. Consumer rollout remains a separate decision. [Dense correlation](scalar-types.md) retains its own precision. No FFT, Gaussian planning or consumer dispatch changes follow from this specification.

## Wide correlation and reflected Gaussian

Use binary64 fused multiply-add with one rounding per term. [Wide correlation](scalar-types.md) starts at +0, visits each contributing tap in Z, Y, X order with X fastest and converts once at the end. [Reflected Gaussian](operations/gaussian-3d.md) applies Z, Y, X passes with a typed store between passes. Start at +0, fuse the center term, then fuse one weight times each symmetric pair sum, outermost first. Preserve the existing binary64 coefficient normalization. Never choose between separate and fused operations by radius, alignment, vector width, compiler or CPU. A platform's exponential function may still round computed weights differently.

For locality, accumulate adjacent X outputs together even when the kernel runs along Y or Z. Keep the same per-output tap order over dense, slab and grid storage. Processing order across independent outputs is free. Neither a full transpose nor an assembled halo is required. Historical SciPy rounding is comparison evidence. Use the specified fused arithmetic as the oracle.

## Interfaces and resource bounds

Rust accepts full borrowed XY planes as slices of plane owners implementing AsRef<[T]>. The functions take shape [D,H,W], z, ordered planes, then kernel shape [kz,ky,kx] and weights for fixed calls or Axis and taps for axis calls, then a disjoint mutable typed destination slice. All dimensions use usize. All return Result<(), ConvolutionError>. Use convolve_integer_plane_into for u8, i8, u16, i16 or i32, convolve_f32_plane_into for Float32 and convolve_axis_plane_into for all six. Keep convolve_u16_plane_into. For example, convolve_integer_plane_into([1,1,1], 0, &[&[5u8]], [1;3], &[0.1], &mut out) writes 0. UInt32 and Float64 have no corresponding StackProcessing plane request and would lose input precision. Use the existing dense interfaces when their arithmetic is intended.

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

On 64-bit .NET request PlaneWorkspaceBytes(planes.Length). Up to 64 actual inputs use the stack. For larger windows supply at least 32 bytes per actual plane aligned to 8, exclusive of inputs, weights, output and typed scratch. The adapter clears the active table on return including partial pin failures. Reserve independent workspace per worker. For example, 65 Z planes require 2080 bytes, a 65-tap X pass requires none. The native side borrows the validated table directly. Keep the bounded 128 Float32 partial sums for integer and axis convolution, and the [minimum or preferred median scratch](operations/median.md#preferred-integer-workspace). No image conversion, heap allocation, copied halo or worker pool. Reject incomplete windows, aliases, invalid dimensions, insufficient capacity or overflow before pixel writes. Managed spans and byte rentals must fit their respective Int32 lengths. Unused rental capacity outside the active span remains untouched. Host lifetime and budgeting follow the [binding contract](bindings.md).
