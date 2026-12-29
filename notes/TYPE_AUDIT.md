# Typed API audit and migration

For all three interfaces see [the API guide](../docs/API.md).

These changes apply to development sources after `ffe7c84`. The published
0.1.0 artifacts are unchanged. Rebuild the managed wrapper and native
library together. For the median and Gaussian signatures see [boundary rules](../spec/operations/boundary.md).
The Python module and explicit backend share one set of operation names.
The current [backend selection contract](../spec/bindings.md#numerical-compatibility) requires revision 4. Code using
removed convenience names must migrate before upgrading.

| Former call | Current call | What selects the operation |
|---|---|---|
| Rust `Gaussian::apply_f32`, `apply_u16` | `plan.apply_with_workspace(view, work, dst)` or `plan.apply_windowed(window, work, dst)` | The input determines the pixel and scratch type |
| Rust `convolve_f32_plane_into`, `convolve_u16_plane_into`, `convolve_integer_plane_into` | `convolve_plane_into(src, z, shape, weights, dst)` | Pixel type selects weights and accumulator at compile time |
| Rust `intensity::cast_u8_into`, `cast_u16_into` | `intensity::saturating_cast_into(src, dst)` | Destination type selects the range |
| Rust `intensity::threshold_u8_into` | `src.compare_into(level, Comparison::GreaterOrEqual, dst)` | Explicit comparison on matching views. Use `Window::compare_into` for several owners |
| Rust `Statistics::from_samples` | `Statistics::of(src)` | Use `f32` literals to retain Float32 input |
| Rust `Equalizer::apply_u8`, `apply_u16` | `plan.apply(src, dst)` | [Dense replay](../docs/API.md#prepared-histogram-equalization) also accepts i8 and i16 |
| Rust `sampling::float_bounds_f32`, `float_bounds_f64` | `resampling::float_bounds(src)` | Native lane width, finite extrema and two flags |
| Rust `sampling::sample_integer64_into`, `sample_integer64_strided_into` | `resampling::resample_into`, `resample_strided_into` | [Exact point mapping](../spec/operations/integer64.md) for i64 and u64 |
| Python `threshold_u16_into`, `maximum_u16_into`, `minimum_u16_into`, `correlate_f32_into` | `threshold_into`, `maximum_into`, `minimum_into`, `correlate_into` | Same positional arguments. Validate the source dtype in the caller if only one type is permissible. |

Rust callers with untyped literals or empty buffers can specify the sample
type, e.g. `plan.apply::<u16>(src, work, dst)` for a Gaussian plan.
Left-edge `binned_into` now accepts the same eight source types as
`accumulate_binned_into`. The first replaces bins and the second increments.
Dense counts and equalization share one signed bin index calculation.
Python's `threshold_into` uses strict comparison and writes Boolean bytes.
.NET `ThresholdInto` uses inclusive comparison. Both use the same Rust loop.
The separate five-argument private byte export was removed. Use matching
bindings. Python always requires a complete native backend and a supplied
destination for these operations.

## Rust argument order

The 35 calls identified in the argument-order review now use the
[standard Rust signatures](../spec/operations/argument-order.md).
Out-of-place kernels take sources, parameters, workspace and outputs
after any receiver. In-place calls and combined read/write plane
providers have no separate destination. Layout constructors and
workspace queries may start with dimensions.

To avoid confusing two same-typed mutable slices, plane median and
windowed labeling take destination views, PCA groups its two outputs,
and histogram merging uses the new name `merge_counts_into`.
See [Rust modules](../docs/API.md#rust-modules) for examples.

## Where specialization still matters

* A type parameter cannot express a choice between different numerical
  contracts. Keep Float64 correlation distinct from typed fused convolution,
  cast-by-From distinct from saturating conversion, and the wide and
  wrapping Sobel operations distinct. See [scalar rules](../spec/scalar-types.md).
* Exact integer sampling selects an entire traversal at compile time.
  Converting values to Float64 would lose low bits. The [Gaussian
  derivative](../spec/operations/qim3d-extensions.md#gaussian-derivatives)
  integer destination has a separate workspace contract. Byte and packed
  images have different row formats. Prepared and fully checked equalization
  have different state validation costs.
* The [generator](../bindings/generate_scalar.py) emits typed threshold and
  histogram declarations for Rust, the private header and .NET. Concrete
  native symbols keep ABI widths explicit. Python registers common scalar
  and wide-integer signatures together. Host dispatch happens once per call.

## Local checks

Apple M1, macOS arm64, rustc 1.100.1, default release target. Compared
`ffe7c84` with the development build in one Python 3.12 process. Checked
all output bytes before measurement. Alternated build order for 22
batches, excluded the first two, and took median microseconds per call.
Inputs and destinations were preallocated. Coordinates were a regular grid
offset by 0.25, with nearest exterior and linear interpolation. Strided
sources select one of two interleaved channels. Wide inputs included an
offset of 2⁵⁷.

| Case | Baseline µs | Consolidated µs |
|---|---:|---:|
| Python UInt8 threshold, 65,536 | 4.603 | 4.019 |
| Python UInt16 threshold, 65,536 | 5.266 | 5.242 |
| Python UInt16 maximum, 4 × 128² | 35.479 | 35.319 |
| Python Float32 bounds, 786,432 | 254.181 | 253.927 |
| Python Float64 bounds, 786,432 | 511.438 | 511.660 |
| Python dense Int64 sampling, 128² | 245.481 | 245.341 |
| Python strided UInt64 sampling, 8 × 32 × 64 | 314.956 | 315.717 |
| Native UInt16 histogram via ctypes, 65,536 | 54.936 | 54.874 |

The small differences do not establish a general speedup. Sharing the
inner point loop cost over 2× on YX wide inputs, so the final implementation
shares the API and preserves the specialized loop. Calling the new
six-argument byte threshold directly from ctypes cost about 0.09 µs more
at 256 elements than the removed five-argument private call. Python already
used the six-argument version. The actual .NET byte overload had no warmed
managed allocations and improved on short spans. Large managed timings
varied. No cross-platform performance guarantee follows from these checks.

The [allocation test](../crates/chunkprocessing/tests/window_allocations.rs)
checks zero heap activity during application, including exact strided
sampling, both bounds widths and signed replay. The comparison also matched
309 Python native signatures, 523 managed XML member IDs and all 338
public static Native methods including parameter names and defaults. No new
image buffers, worker pools or runtime CPU selection were introduced.

Both debug and release passed 265 Rust tests each. The 114 Python tests,
doctests, 17 managed scripts, qim3d 1.7.0 threshold fixture and 372 SciPy
comparisons passed. These checks cover ChunkProcessing and reference cases.
Full consumer pipelines were outside this run. For other processors start
with the [portable and native probe](../benchmarks/cpu/README.md).
