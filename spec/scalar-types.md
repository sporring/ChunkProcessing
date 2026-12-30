# Scalar image types

[TIFF transport](operations/tiff.md) supports exact native UInt8/16/32/64,
Int8/16/32/64 and Float32/64 storage across Rust, Python and .NET.
RGB8 and interleaved pairs of IEEE samples use explicit page layouts.
Packed Boolean data and implicit complex conversions are excluded.
Represent byte masks explicitly as UInt8.

[Int64 and UInt64](operations/integer64.md) extend threshold, extrema and
median in both bindings. Python also accepts these pixels for labeling,
EDT and restricted point sampling. .NET adds exact comparisons and sparse
key replay. Keep the general arithmetic matrix below unchanged.

[Subpixel stationary points](operations/stationary.md) accept UInt8/16/32,
Int8/16/32 and Float32/64 samples in all three interfaces. Converting
64-bit integer inputs to Float64 before differences could erase distinct
neighbor values. Use Float64 for geometric coordinates, interpolated
Hessians, trace and determinant.

[Open isosurfaces and display caps](operations/surface.md) accept signed
and unsigned 8–32 bit samples and Float32/64 in Rust and .NET. Rust
[zero contours](operations/zero-geometry.md) use the same set. All
vertices and interpolation calculations use Float64. Int64 and UInt64
can lose the distinction between adjacent levels in Float64. Python
does not yet expose these routines.

[Six-connected plane scans](operations/slab-labels.md) accept UInt8 masks
and matching UInt32 or UInt64 labels, parents and maps in Rust and .NET.
Offsets index the supplied table. The .NET span length limit still applies.

[Array revision 2](operations/array-round-two.md) extends the original subset below with mixed-output filters, widened Sobel, per-axis extrema, integer splines and YX measurements.

Use this checklist for each scalar operation. State which combinations of source, result, coefficients and scratch are supported in each interface. Give a numerical or performance reason for each exclusion. This first set applies to the seven dense operations below. For fixed and axis convolution see the [default arithmetic for window, fixed-plane and axis calls](numerics.md). Slab, affine and specialized pointwise contracts remain independent.

| Rust and C suffix | NumPy | .NET |
|---|---|---|
| u8 / i8 | uint8 / int8 | byte / sbyte |
| u16 / i16 | uint16 / int16 | ushort / short |
| u32 / i32 | uint32 / int32 | uint / int |
| f32 / f64 | float32 / float64 | float / double |

In Rust, `Scalar` describes the supported arithmetic samples, their ordering
and representable precision. It is sealed. A generic operation such as
`View::stretch_into` needs only `S: Scalar, D: Scalar`. Conversion at
a kernel's output is private and selected at compile time. Nearest-even
stores consume Float32 or Float64 directly at the operation's working
precision. Keep truncation, interpolation ties away from zero and direct
sample selection distinct. Preserve canonical byte output for Boolean
selection, even when a borrowed source uses other nonzero bytes.
Use `View::saturating_cast_into` for an explicit saturating conversion.

For the seven dense operations below, source, destination and scratch use the same numeric type T except for threshold output. No array conversion, staging volume, implicit casting or per-pixel type dispatch. The set covers integers represented exactly in binary64 and native single and double precision. Wider integers require separate precision rules. Half-precision arithmetic requires a separate CPU and rounding assessment.

NumPy bool supports threshold, min, max, median (majority for odd counts, true on an even tie) and nearest resize. Read nonzero as true and write canonical bytes. The .NET equivalent uses canonical byte masks 0/1 directly. Linear interpolation and weighted filters have no agreed conversion of fractional values to truth. Reject Boolean inputs for these calls in Python. Use explicit numeric images for weighted operations.

The [flat span operations](operations/typed-spans.md) have separate storage rules for typed reductions, stretch and conversions. They use the same eight source types in Rust, the private C ABI and .NET. Stretch accepts all 64 source/destination pairs in these interfaces and Python. Two-field cross products require matching Float32 or Float64 components.

[Equalization and seeded noise](operations/equalization-noise.md) preserve pixel type. Sparse keys use that same type, left edges are Float64, and counts, prefixes, ranks and optional simulation seeds are UInt64. A caller-owned generator tracks sample positions. Dense replay is restricted to the four 8/16-bit integer domains to bound storage.

[Batched symmetric eigensystems](operations/batched-eigen.md) read and write
independent Float32 components. Float64 intermediates stay local to each
matrix. There is no conversion image.

[FFT plans](operations/fft-plans.md) use Float32 real samples and adjacent
Float32 real and imaginary components for complex samples. Rust
`fft::Complex32`, NumPy `complex64` and pairs of .NET `float` share that
eight-byte layout. Complex data is specific to these transforms and is
outside the general scalar dispatch table.

## qim3d dtype policy

Leave standalone casts and general output dtype selection to qim3d and NumPy. Preserve the source dtype by default. An operation can define a different result type. Threshold writes a Boolean mask directly. [Integer Sobel](operations/array-analysis.md#integer-sobel) writes its square root directly to Float16, Float32 or Float64 for 8-, 16- or 32-bit inputs respectively.

Add a mixed input/output pair only when it preserves required computational precision or avoids an otherwise necessary allocation or memory pass. Specify the source, accumulator, per-pass stores, scratch, result, rounding, overflow and nonfinite behavior. Test the numerical distinction or measure the memory saving. Verify direct writes from borrowed input into the caller's destination without a conversion volume.

Accumulator precision alone does not require mixed storage. Reflected Gaussian already accumulates in Float64 and stores in T after each active axis. The [mixed Gaussian path](operations/dense-spatial.md#filter-axes) preserves fractions by storing each pass in Float32 or Float64. [Labels, bounds and distances](operations/dense-spatial.md#global-zyx-operations) have operation-specific result types.

## Dense entry points

Python signatures and defaults are in [python.md](python.md). In .NET, S is Shape3 in ZYX order, R<T> is ReadOnlySpan<T> and W<T> is Span<T>. Each Native method returns void. Pass active spans only. Shapes are nonempty and lengths exact except threshold (equal lengths including empty) and scratch (at least the specified length). Inputs stay immutable, output and scratch are disjoint and exclusive during the synchronous call. Invalid arguments fail before writes with ArgumentException or Python ValueError.

| Python | .NET signature |
|---|---|
| threshold_into | ThresholdInto(R<T> src, T level, W<byte> dst) |
| minimum_into / maximum_into | MinimumInto / MaximumInto(S shape, R<T> src, W<T> dst) |
| median_into | MedianInto(S shape, R<T> src, uint radius, W<T> dst, W<T> scratch, Boundary boundary=Boundary.Zero, T cval=default) |
| resize_into | ResizeInto(S shape, R<T> src, S output, W<T> dst, bool linear=true) |
| correlate_into | CorrelateInto(S shape, R<T> src, S kernel, R<K> weights, W<T> dst, Boundary boundary=Boundary.Zero, double cval=0) |
| gaussian_into | GaussianZyxInto(S shape, R<T> src, R<double> sigma, W<T> dst, W<T> scratch, R<ulong> radius=default, Boundary boundary=Boundary.Zero, double cval=0) |

The [private C declarations](../crates/chunkprocessing-ffi/include/chunkprocessing.h) define pointer order, counts and flags. Pass three sigma values and either zero or three radii. Use the same typed scratch lengths as Python. Rust infers sample types from [complete views](operations/volume.md) or explicit windows. For example, use `View::compare_into` or `Window::compare_into`, and `Gaussian::convolve` with automatic storage or `Gaussian::convolve_with_workspace` and `Gaussian::convolve_windowed` with typed scratch. Both dense bindings default to zero exterior. The compact XYZ preset selects Float32 arithmetic independently of the boundary. Use `correlate_into` for standard correlation and `correlate_wide_into` for explicit Float64 accumulation in Rust.

## Numerical rules

* Threshold compares in T, strictly greater in Python and inclusive in .NET. Both comparisons yield false for a NaN sample or level. Rust accepts a typed NaN level and supports [all six comparisons](operations/threshold.md#rust-comparisons), of which only `NotEqual` is true for NaNs. .NET also accepts a typed NaN level. Python integer levels are in-range integers, Boolean levels are bool or 0/1 and floating levels are finite real scalars rounded to T. Reject unrepresentable levels before dispatch.
* Reflected radius-one extrema and odd median use exact integer order or Rust total_cmp, including negative zero before positive zero and NaNs ordered by sign and payload. Standalone median defaults to zero exterior across all three languages. Request reflection explicitly in the private adapter. Ignore singleton axes in both modes.
* Endpoint resize selects the nearest sample at half ties toward the higher index. Linear resize interpolates X, Y, Z in binary64. Integer results round to nearest, ties to even, then saturate.
* Correlation and convolution use odd finite ZYX weights with zero exterior by default and the same [precision and rounding](operations/convolution-3d.md#rust-calls). Correlation samples at positive kernel offsets and convolution at their negatives. Use at most 512 bytes of partial sums per block.
* ZYX Gaussian uses binary64 weights and fused accumulation at every radius. Store in T after each active Z, Y, X pass, truncating integers toward zero and saturating. Skip zero sigma axes, including exact identity for all zero. See [Gaussian](operations/gaussian-3d.md) for support and workspace.
* Weighted and interpolated arithmetic assumes finite samples and representable intermediate floating results. No input scan or promise of NaN compatibility with external tools. Integer stores never wrap. Exact sample selection and identity preserve floating bits.

## Verification

The [hand-calculated row](../tests/fixtures/scalar-types.json) fixes the comparison at equality, reflected edges and asymmetric kernel direction. The [Rust tests](../crates/chunkprocessing/tests/scalar.rs) split the row across allocations. The [Python tests](../bindings/python/test_native.py) exercise the numeric matrix, saturation, total order, noncanonical true bytes, argument validation and direct addresses. The [F# probe](../bindings/dotnet/scalar.fsx) checks the typed overloads and managed allocation behavior. Use the [optional SciPy comparison](../reference/qim3d/scalar_types.py) for finite inputs.

[Whole-array filters](operations/array-filters.md) cover the eight numeric
types for grayscale neighborhoods and smoothing, also masks for extrema,
median, opening and closing, and Float32/64 for reflected Sobel magnitude.

[Dense analysis](operations/array-analysis.md) adds integer Sobel promotion,
same-type rectangles and floating gradient, Hessian and tensor components.
