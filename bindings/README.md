# Local .NET and Python checks

## Optional readers and writers

Each [storage adapter](../docs/API.md#readers-and-writers) has its own native
build and verification suite. Follow the format links for build commands
and Python and .NET interoperability tests.

| Build and test | Python | .NET | Contract |
|---|---|---|---|
| [TIFF and BigTIFF](../tiff/README.md) | [Page and stack I/O](python/chunkprocessing_tiff.py) | [Page handles](dotnet/Tiff.cs) | [Physical pages](../spec/operations/tiff.md) |
| [Zarr v3](../zarr/README.md) | [Blocks and volumes](python/chunkprocessing_zarr.py) | [Block handle](dotnet/Zarr.cs) | [Local arrays](../spec/operations/zarr.md) |
| [HDF5](../hdf5/README.md) | [Region I/O](python/chunkprocessing_hdf5.py) | [Dataset handles](dotnet/Hdf5.cs) | [Named regions](../spec/operations/hdf5.md) |

## Numerical bindings

The native build and .NET binding implement [numerical API revision 11](../spec/bindings.md#numerical-compatibility)
with [streaming mesh extraction and area](../spec/operations/surface.md).
Python and .NET also support [geometry drawing](../spec/operations/drawing.md) and
[physical measures](../spec/operations/measures.md).
Configurable filters default to zero exterior. Use `boundary="reflect"`
in Python and `Boundary.Reflect` in .NET for the previous Gaussian result.
See [physical boundary rules](../spec/operations/boundary.md).

Use `chunkprocessing.open_backend()` in Python or `Native.IsAvailable` in
.NET. Both verify ABI 3, the minimum revision and their required exports
once during selection. Keep the generated managed import list current
with `python -B bindings/generate_scalar.py` after changing P/Invokes.

For StackProcessing scheduling, use the [memory table](dotnet/ChunkProcessing.Memory.csv)
embedded in the matching assembly. The [accounting rules](../spec/bindings.md#net-numerical-memory-accounting)
separate library heap payload from caller-owned loans and retained plans.
The [coverage check](dotnet/memory.fsx) compares the table with the public numerical methods.

See the [installation and verification guide](../notes/PACKAGING.md) for the numerical and storage packages.

These checks target **v0.2.0 development**. Build the Release library
from the same checkout as the adapters. See the [API guide](../docs/API.md).

| Operation | Python | .NET |
|---|---|---|
| [Whole volumes and Z windows](../docs/API.md#paired-operations) | [Arrays and slab lists](python/test_windows.py) | [Spans and slab descriptors](dotnet/Regions.cs) |
| [Six-connected plane scans](../spec/operations/slab-labels.md) | Label a complete array or a complete list of Z slabs | [Pooled labels, face joins and replay](dotnet/labels.fsx) |
| [Int64 and UInt64 pixels](../docs/API.md#64-bit-integer-images) | [Exact ordering, objects and sampling](python/test_integer64.py) | [Spans, planes and sparse keys](dotnet/integer64.fsx) |
| [Real and complex FFT plans](../docs/API.md#fourier-transforms) | [Whole volumes](python/test_fft.py) | [XYZ, XY and Z](dotnet/fft.fsx) |
| [Symmetric 3×3 eigensystems](../docs/API.md#batched-symmetric-matrices) | [Component arrays](python/test_eigen.py) | [Independent spans](dotnet/batched.fsx) |
| [Prepared dense equalization](../docs/API.md#prepared-histogram-equalization) | Ordered replay is a Rust and .NET operation | [State across slices](dotnet/batched.fsx) |

The optional [FFT layout exchange](../reference/README.md#fft-layout-exchange)
also checks packed and full complex data between NumPy and F# pooled chunks.

Both probes load the same Rust **release** library through the [private C header](../crates/chunkprocessing-ffi/include/chunkprocessing.h). The [contract](../spec/bindings.md) covers UInt16 threshold, [UInt16 neighborhood maximum](../spec/windows.md#maximum-binding-subset) and [typed fixed and axis convolution](../spec/numerics.md). The portable Rust crate still forbids unsafe code. Pointer handling is isolated in the separate FFI crate and thin adapters.

The [C# wrapper](dotnet/Native.cs) takes typed spans for threshold, weights and output. For maximum and convolution choose a complete input span, an ordered list of slabs for a Z interval, or the dedicated single-plane call. Each `Plane` describes the first global Z, backing array, active byte offset and byte length. The wrapper pins each array, builds descriptors on the stack or in caller workspace, invokes Rust once and releases the pins in a finally block. The F# caller keeps responsibility for pool references, metadata and cancellation between calls.

The [spatial methods](dotnet/Spatial.cs) add signed line windows for binary morphology, packed RGB8 split, join and lookup, and magnitude from separate Float32 spans. The [F# probe](dotnet/spatial.fsx) checks the active ranges, overlap handling and shared binary fixtures. See the [bounded ring example and component measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/EXTENSIONS.md) for complete managed calls using the StackProcessing pool.

For Harris and Förstner, [plan two scales](dotnet/Keypoints.cs) and
compose the [borrowed plane operations](../spec/operations/keypoints.md).
Use explicit XY replication, caller-provided source padding in Z and
one reusable index span. See the [F# checks](dotnet/keypoints.fsx) and
[complete managed example](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/keypoints/README.md).

For Hessian, LoG and DoG use the same Gaussian plane calls and the
[scale detector handover](../notes/STACKPROCESSING_HANDOVER.md#hessian-log-and-dog).
The caller supplies complete already differenced triples to DoG selection.

For [Python array revision 2](../spec/operations/array-round-two.md), use a
matched library. For example, with UInt16 input and Float32 output call
`cp.gaussian_derivative_into(src, 1., out, axes=(-1,), order=1)` or
`cp.sobel_magnitude_into(src, out, directional="wide")`.
See [sampling, workspace and timings](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/ARRAY_ROUND_TWO.md).

When StackProcessing already owns the gradient components, call
`Native.OuterProduct3Into(gx, gy, gz, xx, xy, xz, yy, yz, zz)` with active
Float32 spans. Keep the six pooled destinations separate and disjoint
from all inputs. See the [contract](../spec/bindings.md#symmetric-outer-product-of-three-float32-components),
[standalone test](dotnet/outer_product.fsx) and [F# SIMD comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/outer-product/README.md).

The [byte logic and vector methods](dotnet/Logic.cs) wrap the existing scalar mask and planar Float32 kernels. The [standalone test](dotnet/logic.fsx) runs every byte pair, guard and overlap checks, parallel calls, GC lifetime checks and a warmed managed allocation check. It requires only the matching managed and native builds. Use the [StackProcessing comparison](../reference/README.md#byte-logic-and-planar-vectors) separately when refreshing compatibility evidence.

Call [Native.PlanGaussianAxis](dotnet/Gaussian.cs) once for each StackProcessing sigma and original optional window size, before renting images. Skip passes with `IsIdentity`. An all-identity stage can forward its original owners. Active `Taps` feed the [dedicated axis call](dotnet/Axis.cs) with [workspace for large Z windows](../spec/numerics.md). See [Gaussian planning](../spec/operations/gaussian-3d.md#identity-and-pass-planning).

The [median methods](dotnet/Median.cs) query the clipped Z interval and typed scratch length, then write one full XY plane from borrowed rentals. Use `Native.MedianPreferredScratchLength<T>(shape, radius)` to opt into UInt8 or UInt16 5³ and 7³ histograms. Pass only the active byte range of a rental. Development builds support [offsets within a shared owner and explicit XY binary morphology](../notes/STACKPROCESSING_HANDOVER.md#borrowing-thick-chunks-and-selecting-xy-morphology). For Python use `cp.median_preferred_scratch_len(src.shape, src.dtype, radius)` elements of the source type. See the [numerical and ownership contract](../spec/operations/median.md) and [pinning comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/MEDIAN.md).

Use [`Native.ClampExtendedInto`](../spec/operations/pointwise-bindings.md#extended-float32-clamp)
for all Float32 bounds, including one-sided limits, reversed intervals
and NaNs. `Native.ClampInto` retains ordered finite validation.
See the [shared fixture](../tests/fixtures/clamp-extended.json) and
[.NET benchmark](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/clamp/README.md).

The [axis methods](dotnet/Axis.cs) report the required input planes and compute one typed XY output. The [pointwise methods](dotnet/Pointwise.cs) work on active spans of any chunk depth. The [reductions](dotnet/Reductions.cs) leave accumulator storage and ordering with the caller. See the [StackProcessing comparisons](../reference/README.md#axis-and-pointwise-compatibility) before selecting a route.

## StackProcessing plane operations

Use the concrete ConvolvePlaneInto and ConvolveAxisPlaneInto overloads with byte, sbyte, ushort, short, int or float. Keep the separately rounded typed result between axis calls. Both fixed and axis calls take Float32 weights and reverse coefficient indices during convolution. Int32 now accumulates in Float64. The five other managed plane types accumulate in Float32. The [arithmetic table](../spec/numerics.md) describes the UInt8 and Int8 rounding cases. Deploy matching native and managed builds together.

The existing call forms handle up to 64 **active planes**, regardless of kernel length or radius. For larger windows use the overload with a final Span<byte> argument. Query Native.PlaneWorkspaceBytes(count) once at maximum live depth and supply a disjoint 8-byte-aligned rental per worker. Reuse it for clipped calls. For median pass the typed scratch first, then the descriptor workspace. For example, the following F# call uses preallocated buffers. The [standalone test](dotnet/kernels.fsx) includes a 65-plane example.

```fsharp
let struct(first,count) = Native.AxisInputRange(depth,z,Axis.Z,taps.Length)
let bytes = Native.PlaneWorkspaceBytes(count)
// planes contains count active descriptors starting at global first.
Native.ConvolveAxisPlaneInto(depth,h,w,z,ReadOnlySpan planes,Axis.Z,
    ReadOnlySpan<float32> taps,output.AsSpan(),workspace.AsSpan(0,bytes))
```


See the [plane and slab contract](../spec/operations/stack-planes.md), [F# calls](dotnet/planes.fsx) and [one-worker comparisons](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/PLANES.md).

* Resample2DInto, ResizePairInto and Euler2DInto accept active typed spans for all eight numeric types. A repeated lower and upper plane is valid. Keep the host's horizontal and vertical spacing and Z fraction. Use the existing endpoint ResizeInto when that is the intended coordinate convention.
* Supply the exact clipped Z neighborhood once to SobelMagnitudePlaneInto, GradientPlaneInto, HessianPlaneInto or LaplacianPlaneInto. Provide distinct component spans in the specified order. Only the last three expect smoothed inputs.
* For SignedDistanceSlabInto, pass the global shape, real input planes and consecutive Float32 output rentals with global Z. Omit physical padding planes. Query DistanceScratchFor once per worker using the maximum emission depth. FieldLength counts doubles. LineBytes counts bytes, aligned to LineAlignment. LineBytes includes handle and descriptor storage when more than 64 combined input and output planes are possible. Reuse even on short tails. Scratch can dominate the stage budget.
* AccumulateHistogramInto increments existing dense UInt64 bins. Clear once per new reduction and discard the accumulator on OverflowException. HistogramInto retains its overwrite contract.

## Typed spans

[Native](dotnet/TypedSpans.g.cs) exposes HistogramInto and AccumulateHistogramInto for signed and unsigned 8- and 16-bit spans. Use 256 or 65,536 bins respectively, starting at the type minimum. It also exposes StatisticsOf, AccumulateProjection, AccumulateBinnedInto and StretchInto on all eight numeric types. CastInto covers all 56 distinct pairs. Reuse a single UInt64 counts span per worker and discard the partial after overflow. StretchInto covers all 64 pairs and handles reversed output ranges in one pass. Working precision is Float64 for UInt32, Int32 or Float64 on either side and Float32 otherwise. Cross3Into takes six independent input components and three outputs in Float32 or Float64. Python offers `stretch_into` and `cross3_into` with [dense arrays](../spec/python.md#stretch-and-xyz-fields). Both kernels use zero scratch. See the [mixed and vector benchmarks](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fields/README.md). See the [contract and F# example](../spec/operations/typed-spans.md), [matrix tests](dotnet/typed.fsx) and [one-worker measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/TYPED.md).

## Ordered replay and noise

The [replay methods](dotnet/Replay.g.cs) use flat spans. Prepare once and
give each enumeration fresh ranks. For a dense 8-bit or 16-bit model call
`EqualizePreparedDenseInto` in order with the immutable prefix and advancing
ranks. Only the [fully checked dense, key and bin routes](dotnet/replay.fsx)
need the original counts during replay. See the [contract](../spec/operations/equalization-noise.md)
and [checked versus prepared timings](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/batched/README.md#prepared-dense-replay).

For `AddNormalInto`, `AddPoissonInto` and `SaltAndPepperInto`, construct a
[RandomGenerator](dotnet/RandomGenerator.cs) per worker and reuse it across
calls. The generator automatically advances. Pass a seed to its constructor
for ordered replay. The indexed overloads remain available for arbitrary
scheduling with a fixed global sample order. See [examples](../docs/API.md#noise-generation)
and [noise measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/REPLAY.md).

## Typed dense arrays

Use the [seven dense operations](../spec/scalar-types.md) with any of the eight numeric image types. The [.NET overloads](dotnet/Volumes.g.cs) pin only the supplied spans during each synchronous call. The [F# probe](dotnet/scalar.fsx) shows how to pass typed arrays and pooled storage. Use the existing plane calls for separately owned inputs. Correlation reads samples at `p + d` and convolution at `p − d` for centered kernel offset `d`. Both follow the same [precision rules](../spec/operations/convolution-3d.md#rust-calls).

ThresholdInto covers all ten numeric types. Use the same public name for byte, UInt16 and other types. The [generator](generate_scalar.py) writes the Rust macro invocations, private header declarations and managed overloads. Run `python -B bindings/generate_scalar.py` after editing its operation table. CI runs the same command with `--check`. The generated files are checked in so Rust and .NET builds have no Python dependency.

## Python volumes

The [Python module](python/chunkprocessing.py) exposes [whole-array operations](../spec/python.md) and explicit [Z windows](../docs/API.md#whole-volumes-and-z-windows). Use the [wheel](../notes/PACKAGING.md#qim3d) or put `bindings/python` on `PYTHONPATH` and set `CHUNKPROCESSING_LIB` to the release library below. Both forms provide [explicit backend selection](../spec/python.md#selecting-a-numerical-backend) and sampling source validation.

```python
import numpy as np
import chunkprocessing as cp

source = np.arange(15, dtype=np.uint16).reshape(1, 3, 5)
result = np.empty_like(source)
cp.minimum_into(source, result)
cp.median_into(source, 1, result, scratch=np.empty(9, dtype=source.dtype))
cp.gaussian_into(source, (0, 1.5, 1.5), result)
cp.threshold_into(source, 7, np.empty(source.shape, dtype=bool))
```

The [whole-array filter contract](../spec/operations/array-filters.md) covers
2D and 3D median and grayscale plans, six boundary rules for Gaussian
smoothing, and reflected floating Sobel magnitude. For example, use
`plan = cp.median_plan(source.dtype, size=2)` and
`plan.apply_into(source, result)` for the upper median. Pass a reusable
flat array of `plan.workspace(source.shape)` elements as the third
argument to avoid repeated scratch allocation. The development adapter
uses the same signatures with the library handle first when creating a
plan or calling a standalone function. Use true YX rank for 2D Sobel. For signed and unsigned 8/16/32-bit inputs
supply Float16/32/64 outputs respectively. See [derivative and tensor
methods](../spec/operations/array-analysis.md) for the explicit 32-bit
directional policy, component order and caller workspace. Full rectangles
with sides over three automatically use a compact separable plan. Always
query the selected plan's workspace before reusing a pool buffer.

Python `tensor_plan` defaults to `method="centered4"` and `vectors="largest"`.
It returns eigenvalues in descending order. Choose `vectors="smallest"` for
a fiber direction, `"middle"` for the intermediate direction or `"full"` for
all three. See [output order and shapes](../docs/API.md#choosing-a-structure-tensor-direction).
Use `method="centered4"` explicitly on `gradient_into` for the same extended
smoothing and five-point differences. Choose `"gaussian"` for sampled
derivatives or `"centered"` for three-point differences.
Recheck `plan.workspace(shape)` when changing methods. The Hessian keeps its
existing stencil. See the [boundary study](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/ANALYSIS.md#where-the-orientation-errors-occur).

The standalone median now defaults to zero exterior, matching Rust and .NET. To keep the earlier reflected result, use `cp.median_into(source, 1, result, boundary="reflect")`. The private adapter also needs explicit reflection for that convention.

Each call borrows aligned C-order arrays, releases the GIL during native execution and returns the supplied output. Keep inputs immutable and outputs and scratch exclusive. Do not resize arrays until return. No per-plane Python loops, halo packing, coercions or staging images. Scratch, when needed, is flat and reusable. Use `threshold_into`, `maximum_into`, `minimum_into` and `correlate_into` for every supported dtype. Backend selection requires all numerical symbols. The consumer controls fallback before execution. See the [type migration guide](../notes/TYPE_AUDIT.md).

These harnesses leave both client repositories unchanged. Test installed wheels and NuGet assets separately on each target before release.

## Reproduce

Use a fresh output directory so the first F# process can test the missing-library path. These POSIX commands run from the project root. Requirements are a 64-bit Rust toolchain, .NET 10 SDK, Python with NumPy and the sibling StackProcessing sources. The host checks build Chunk.Core into the temporary directory. They do not call FFTW or TIFF. Keep the native library off system search paths for the missing-library check. The reference comparison additionally uses [qim3d 1.7.0](../reference/README.md#qim3d).

```sh
out=$(mktemp -d)
cargo test --workspace --locked --target-dir "$out/rust"
cargo build --release --locked -p chunkprocessing-ffi --target-dir "$out/rust"
case $(uname -s) in
  Darwin) asset=libchunkprocessing_ffi.dylib ;;
  Linux) asset=libchunkprocessing_ffi.so ;;
  *) asset=chunkprocessing_ffi.dll ;;
esac
export CHUNKPROCESSING_LIB="$out/rust/release/$asset"
dotnet build bindings/dotnet/ChunkProcessing.csproj -c Release --artifacts-path "$out/dotnet"
managed="$out/dotnet/bin/ChunkProcessing/release"
dotnet build ../stackProcessing/src/Chunk/Chunk.Core.fsproj -c Release --artifacts-path "$out/stack" \
  -p:ChunkProcessingAssembly="$managed/ChunkProcessing.dll" -p:ChunkProcessingNative="$CHUNKPROCESSING_LIB"
host="$out/stack/bin/Chunk.Core/release"
mkdir "$out/missing"
cp "$host/Chunk.Core.dll" "$host/ChunkProcessing.dll" "$out/missing/"
dotnet fsi --lib:"$out/missing" --exec bindings/dotnet/check.fsx --missing
dotnet fsi --lib:"$host" --exec bindings/dotnet/check.fsx
dotnet fsi --lib:"$host" --exec reference/stackprocessing/check.fsx
cp "$CHUNKPROCESSING_LIB" "$managed/"
dotnet fsi --reference:"$managed/ChunkProcessing.dll" --exec bindings/dotnet/planar.fsx
dotnet fsi --reference:"$managed/ChunkProcessing.dll" --exec bindings/dotnet/spatial.fsx
dotnet fsi --reference:"$managed/ChunkProcessing.dll" --exec bindings/dotnet/logic.fsx
for script in memory integer64 labels batched fft outer_product keypoints axis pointwise reductions typed replay median gaussian scalar planes kernels; do
  dotnet fsi --reference:"$managed/ChunkProcessing.dll" --exec "bindings/dotnet/$script.fsx" || exit 1
done
dotnet fsi --lib:../stackProcessing/src/Chunk --reference:"$managed/ChunkProcessing.dll" --exec bindings/dotnet/stream.fsx
python -B bindings/python/test_native.py -v
python -B bindings/python/test_eigen.py
python -B bindings/python/test_integer64.py -v
python -B bindings/python/test_fft.py -v
python -B bindings/python/test_array_filters.py -v
python -B bindings/python/test_analysis.py -v
python -B bindings/python/test_planar.py -v
python -B bindings/python/test_spatial.py -v
python -B bindings/python/test_extensions.py -v
python -B bindings/python/test_array_round_two.py -v
python -B bindings/python/test_wide_morphology.py -v
# Optional SciPy comparisons
python -B reference/qim3d/array_filters.py
python -B reference/qim3d/spatial.py
python -B reference/qim3d/extensions.py
# Optional upstream wheel comparison
python -B reference/qim3d/check.py
```

The [F# check](dotnet/check.fsx) uses the StackProcessing pool (tested at `37b8a8a7`), a scalar comparison and the frozen threshold fixture. A fresh process with only the managed assemblies verifies that the missing runtime raises before any write. The [host integration check](../reference/stackprocessing/check.fsx) calls the Rust-backed host threshold against the same fixture. The native run also checks overlapping windows, rejection of a partial pin setup, unexpected aliasing, metadata, cancellation, weak-reference collection and balanced retain/release counts. [Python tests](python/test_native.py) check direct addresses at the call boundary, Boolean bytes, guard values, all eight numeric input types, source preservation and invalid layouts. The optional [qim3d comparison](../reference/qim3d/check.py) runs the original callable on fallback and checks native results against it.

See the [streaming contract](../spec/streaming.md) and [UInt16 checks and benchmarks](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/BATCH.md) for the optional long stream, C++ comparison and SciPy oracle.

See the [opt-in timing comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/BINDINGS.md) for what the boundary costs on one host.
