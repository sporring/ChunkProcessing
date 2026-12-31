# Checking the upstream implementations

Run these checks explicitly from the ChunkProcessing root when refreshing evidence. Normal `cargo test --workspace --locked` runs without either client. The numerical drivers use [shared fixtures](../tests/fixtures/) and small inline probes and fail on disagreement. They never update the expected results or collect timing baselines.

Apply the [numerical acceptance criteria](../spec/numerics.md#acceptance-evidence).
For example, the [integer morphology suite](../bindings/python/test_wide_morphology.py)
computes votes and differences with Python integers. The [optional
SciPy comparison](qim3d/extensions.py) records observed lower-limit
erosion results alongside the pinned observations. It verifies the
typed and widened native results independently of those observations.

## StackProcessing

For the current host (tested at [37b8a8a7](https://github.com/sporring/stackProcessing/tree/37b8a8a7)), follow the [Release build instructions](../bindings/README.md#reproduce) through the host checks. The threshold driver loads the compiled host and matching wrapper. To repeat it with the same build, run

```sh
git -C ../stackProcessing rev-parse HEAD
dotnet fsi --lib:"$host" --exec reference/stackprocessing/check.fsx
```

This checks `thresholdToUInt8Chunk`, shape and active bytes against the frozen fixture. The host now calls Rust. Comparing the host to the wrapper alone cannot establish numerical correctness. The separate [pool check](../bindings/dotnet/check.fsx) includes a scalar oracle and a missing-runtime case.

### FFT layout exchange

The [optional exchange](stackprocessing/fft_layout.py) uses the matching
release library, NumPy and StackProcessing's [actual pooled chunks](https://github.com/sporring/stackProcessing/blob/fa4ee514/src/Chunk/Chunk.fs).
Use the `managed` directory and `CHUNKPROCESSING_LIB` from the
[binding build](../bindings/README.md#reproduce).

```sh
PYTHONPATH=bindings/python python -B reference/stackprocessing/fft_layout.py "$managed/ChunkProcessing.dll"
```

The two processes exchange native-endian bytes through temporary files.
Each inverts the other's spectrum. Python checks both forwards against
NumPy. The [F# probe](stackprocessing/fft_layout.fsx) loads only Chunk.fs,
uses XY followed by Z on separate pooled planes and checks active lengths,
guard bytes, nonzero global Z indices and releases. This exercises the
ChunkProcessing bindings with StackProcessing storage. The production FFTW
stages and qim3d dispatch remain outside this check. Routine tests use the
[shared manual fixture](../tests/fixtures/fft-layout.json) without the hosts.

### Historical references

Run `python3 -B reference/stackprocessing/check_specs.py` for the [original API index](../spec/stackprocessing.md) only at [291d7e5](https://github.com/sporring/stackProcessing/tree/291d7e53f7540de3c8618dc178d4aeae9e080af4) or the SPDX-only change at `27da9d6`. The checker verifies names and line ranges.

The historical stage comparisons below require their recorded builds. For retired computational C++ exports such as those in the axis and median probes, use a separately preserved pre-retirement library (StackProcessing `1cec8cd0`). Current `lowlevel` provides only TIFF and FFTW. Keep the sibling checkout unchanged.

### Public stages

Use release assemblies and the native lowlevel library built from the same pin. Stale assemblies can lack the current `convolve` call even when the checkout is correct. Set `assemblies` to the build directory containing StackProcessing.dll. Adjust the AsyncSeq path for a custom NuGet cache.

```sh
assemblies=../stackProcessing/src/StackProcessing/bin/Release/net10.0
asyncseq="$HOME/.nuget/packages/fsharp.control.asyncseq/4.15.0/lib/netstandard2.1"
dotnet fsi --lib:"$assemblies" --lib:"$asyncseq" --exec reference/stackprocessing/morphology.fsx
dotnet fsi --lib:"$assemblies" --lib:"$asyncseq" --exec reference/stackprocessing/filters.fsx
dotnet fsi --lib:"$assemblies" --lib:"$asyncseq" --exec reference/stackprocessing/objects.fsx
```

The [object driver](stackprocessing/objects.fsx) checks the hand-labeled [late bridge](../tests/fixtures/label-bridge.json) and signed distances against a direct scan. It exercises depths 1, 2 and 3 and one and two workers. On macOS set `DYLD_LIBRARY_PATH="$assemblies"` for the process if needed. The additional checks used existing assemblies alongside 597b5a66. They establish numbering for this fixture only.

The [morphology driver](stackprocessing/morphology.fsx) checks the public binary erosion and dilation stages. The [filter driver](stackprocessing/filters.fsx) runs 3D convolution, the axis stages, separable convolution and Gaussian smoothing with one and two workers. It checks shapes, values, argument failures and input reference release. Additional probes cover Otsu and moments, quantiles, median, first differences, Sobel magnitude and the contour flag. These tiny drivers materialize their results for comparison. They provide no performance evidence.

For a fresh build, direct artifacts outside the sibling trees. The following macOS example assumes the referenced Zarr.NET project, cached NuGet packages, clang++, pkg-config, FFTW3f and libtiff. Run the stage commands above using the resulting `assemblies` value.

```sh
out=$(mktemp -d)
dotnet build ../stackProcessing/src/StackProcessing/StackProcessing.fsproj \
  --artifacts-path "$out" -c Release -p:GeneratePackageOnBuild=false \
  -p:RestoreSources="$out" -p:DefaultItemExcludes="obj/**"
assemblies="$out/bin/StackProcessing/release"
clang++ -std=c++17 -O3 -dynamiclib ../stackProcessing/lowlevel/lowlevel.cpp \
  -o "$assemblies/liblowlevel.dylib" $(pkg-config --cflags --libs fftw3f libtiff-4)
```

### Byte logic and planar vectors

The [F# comparison](stackprocessing/logic.fsx) uses StackProcessing 05a9e98d and a matching [local binding build](../bindings/README.md#reproduce). Keep `managed` from the binding setup. Set `tests` to an existing release directory containing the client assemblies and their dependencies. Run from ChunkProcessing. The following commands use macOS.

```sh
tests="$PWD/../stackProcessing/tests/StackProcessing.Tests/bin/Release/net10.0"
asyncseq="$HOME/.nuget/packages/fsharp.control.asyncseq/4.15.0/lib/netstandard2.1"
export STACKPROCESSING_BACKEND=stack DOTNET_TieredCompilation=0
export DYLD_LIBRARY_PATH="$tests"
dotnet fsi --lib:"$managed" --lib:"$tests" --lib:"$asyncseq" \
  --reference:"$managed/ChunkProcessing.dll" --exec reference/stackprocessing/logic.fsx
```

On Apple M1 the public And, Or, Xor and Not stages matched exactly over all 65,536 ordered byte pairs. The private Difference stage is checked against its documented truth table. Squared magnitude and the three projected components matched the public stages exactly for 1, 31, 131 and 65,537 randomly generated vectors. Both arrays and production pool buffers are exercised across the standalone and reference probes.

### Float32 axis probe

With uniform Float32 FMA, both calls in StackProcessing’s unchanged `AxisProbe.fsx` report the same ten X6 differences outside the old tolerance on Apple M1. Each repeats with one and three workers for the 31 × 17 × 11 volume. The first is z=0, XY index 516, with −0.645275474 from Rust and −0.645273566 from the reference. No other axis, derivative order or shape exceeded the threshold. This check intentionally still exits nonzero. Its diagnostic counts only the opposite case, where Rust splits and C++ fuses.

The [standalone .NET check](../bindings/dotnet/axis.fsx) reproduces the same System.Random(42) input. Both fixed and axis calls matched `MathF.FusedMultiplyAdd` bit for bit on all 17,391 sixth-order outputs per entry point across X, Y and Z. The Rust [regression](../crates/chunkprocessing/tests/convolution.rs) also checks the historical Y6 and Z6 witnesses through split storage. Use the [fused contract](../spec/numerics.md) for acceptance and retain the original 1e−6 + 1e−6 × |reference| threshold to measure compatibility.

Reproduce the legacy comparison with the matching managed build and installed consumer assets. The tested checkout was 92a533c0. No sibling build is required when the assemblies are available.

```sh
tests="$PWD/../stackProcessing/src/StackProcessing/bin/Release/net10.0"
export DYLD_LIBRARY_PATH="$managed:$tests" STACKPROCESSING_BACKEND=stack DOTNET_TieredCompilation=0
run_axis_probe() {
  dotnet fsi --lib:"$managed" --lib:"$tests" --lib:"$asyncseq" \
    --reference:"$managed/ChunkProcessing.dll" \
    --exec ../stackProcessing/benchmarks/ChunkBackend/AxisProbe.fsx "$@"
}
run_axis_probe --fixed-plane
run_axis_probe
```

**Historical control before uniform FMA.** The original fixed-plane probe **exited with failure** on Apple M1 across 504 output planes. At each of one and three workers the 31 × 17 × 11 case had six Y6 and seven Z6 failures. All failed samples matched separate Float32 multiply/add in the Rust fixed-plane kernel and fused multiply-add in the native reference. No other order or tested shape exceeded the tolerance. The counts repeat the same 13 samples across worker settings.

| First failing sample, zero-based | Former Rust fixed plane | StackProcessing axis |
|---|---:|---:|
| Y6, z=2, XY index 249 | −0.163706020 | −0.163707688 |
| Z6, z=4, XY index 98 | 0.336082399 | 0.336084247 |

### Axis and pointwise compatibility

At StackProcessing b7886c24 the probe invokes the [dedicated axis call](../spec/operations/axis-pass.md) directly. Earlier cfdd1b93 only tested fixed planes. Use the [local release setup](../bindings/README.md#reproduce) and the existing release assets and `asyncseq` path [above](#byte-logic-and-planar-vectors). Select a current StackProcessing build containing the public stages. Put the matching native library first if the client directory also contains an older copy.

```sh
export STACKPROCESSING_BACKEND=stack DOTNET_TieredCompilation=0
export LOWLEVEL="$tests/liblowlevel.dylib" DYLD_LIBRARY_PATH="$managed:$tests"
for script in reference/stackprocessing/gaussian.fsx reference/stackprocessing/passes.fsx; do
  dotnet fsi --lib:"$managed" --lib:"$tests" --lib:"$asyncseq" \
    --reference:"$managed/ChunkProcessing.dll" --exec "$script" || exit 1
done
python -B reference/stackprocessing/axis.py
python -B reference/stackprocessing/integer_planes.py
python -B reference/stackprocessing/u16.py
```

The [Gaussian probe](stackprocessing/gaussian.fsx) matched 14 sigmas × 32 radii exactly against StackProcessing on M1. It also checks the dedicated three-tap UInt16 rounding case. The [older public filter checks](stackprocessing/filters.fsx) retain the historical rejection of zero for that reference version. Test the new [zero-sigma decision](../spec/operations/gaussian-3d.md#identity-and-pass-planning) separately with the Rust and wrapper tests.

Before uniform Float32 FMA the dedicated M1 probe had maximum absolute error **zero across 504 output planes** covering X, Y and Z orders 1–6, three shapes and one and three workers. Before the integer FMA change, the [NumPy driver](stackprocessing/axis.py) compared both C interfaces directly, including widths 1 through 131 at selected boundaries, signed kernels of odd lengths up to 63, clipped support and typed intermediates of Gaussian chains. It found zero unequal samples among 6,940,080 Float32 and 6,940,094 UInt16 results. The [fixed UInt16 comparison](stackprocessing/u16.py) passed for 410,638 samples. See the [benchmark](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/AXIS.md) for native build identity and performance.

The [stage comparison](stackprocessing/passes.fsx) passed on the same host. It checks casts at short lengths and vector tails, paired and scalar arithmetic, IEEE cases including signed-zero clamp, comparisons, thresholds, statistics, five ordered projections, a signed Int16 histogram and population covariance. Only the tested builds and inputs have this evidence. Production dispatch remains a client decision.

### Integer plane profiles

The [integer driver](stackprocessing/integer_planes.py) compares five fixed types and four axis types with the installed StackProcessing lowlevel library. The earlier implementation matched all 219,480 fixed and 873,744 axis samples by reproducing the M1 compiler’s split products. The [current contract](../spec/numerics.md) fuses every integer tap. Both comparison drivers now count differences and independently recompute **every differing output** with scalar C `fma` for Int32 and `fmaf` for smaller types, followed by Python nearest-even rounding and saturation. Any disagreement with this calculation fails the check. Each pass receives identical inputs in the two implementations, using the previous Rust output for chains. Counts measure individual passes.

With the new Int32 profile on Apple M1, using lowlevel SHA-256
`6a94ccd01e629986831e1f63608365bfbb7f7bd591d8defe2131bfe6df9d801f`,
40,224 of 43,896 fixed and 184,364 of 218,436 axis samples differed from
C++. All differing Int32 samples matched the scalar Float64 FMA check.
The maximum absolute differences were 976 and 1,511 levels, respectively.
The input includes full-range integers. These counts describe the probe,
not a typical image. With this C++ build the fixed differences for
UInt8, Int8, UInt16 and Int16 were 11, 11, 42 and 41 respectively. Their
axis counts matched the table below where available. Each difference
for these smaller types was one level and matched the Float32 FMA check.

The table predates Float64 accumulation for Int32 and records the Float32 profile on Apple M1, Rust 1.100.1 release, lowlevel SHA-256 `d8feaeb1524a8f2ad698d6f75e65e86d2dbca1f9aed1532e25a92cc83f8f1f18`. Cases include full-range random input, signed coefficients, independent planes, 65-plane support, 129 taps and deliberately sensitive half-integers. They do not estimate the frequency of changes in a particular dataset.

| Type | Fixed differences / 43,896 | Axis differences / 218,436 | Largest absolute difference |
|---|---:|---:|---:|
| UInt8 | 11 | 24 | 1 |
| Int8 | 0 | 22 | 1 |
| UInt16 | 0 | 75 | 1 |
| Int16 | 0 | No C++ export | 0 for fixed |
| Int32 | 0 | 25,956 | 1,152 |

All changed values matched the scalar FMA check exactly. The separate axis sweep found 1,204 changes among 6,940,094 UInt16 samples, all verified, and 720,900 changes among 6,940,080 Float32 samples. Every changed Float32 value matched scalar `fmaf` and all were within the legacy tolerance in this sweep. The sixth-order probe above uses different inputs and coefficients. The separate fixed UInt16 comparison still matched all 410,638 samples. Full-range Int32 exceeds the exact integer precision of binary32. Do not apply a blanket one-level tolerance or assume exact C++ parity when enabling this route.

The [fixture](../tests/fixtures/plane-arithmetic.json) uses hand-derived rounding and saturation examples. For the paired terms, binary32 1/7 is slightly above the mathematical value. Multiplication by 7 rounds to 1 when split. With the preceding −0.5 accumulated in a fused operation the result lies above 0.5. The [portable tests](../crates/chunkprocessing/tests/plane_arithmetic.rs) additionally compute independent integer quarter sums. These checks require no C++ installation.

### Cubic median

The [median probe](stackprocessing/median.fsx) uses the same local build, environment and release assets as the [axis and pointwise check](#axis-and-pointwise-compatibility). Run it separately from the standalone managed tests.

```sh
dotnet fsi --lib:"$managed" --lib:"$tests" --lib:"$asyncseq" \
  --reference:"$managed/ChunkProcessing.dll" --exec reference/stackprocessing/median.fsx
```

On M1, 40 direct comparisons and eight separate singleton policy checks passed. The original stage returns zero for a positive-radius one-voxel image. ChunkProcessing preserves that voxel. They cover UInt8, UInt16, Int32 and finite Float32, six shape/radius cases and one or three reference workers. The probe passes active pooled bytes to the Rust wrapper, checks each output against its specified behavior, checks input preservation and verifies the reference count before returning each owner. The [separate benchmark](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/MEDIAN.md) uses a bounded rolling ring.

## qim3d

Use a Python 3.12 environment with [qim3d 1.7.0](https://pypi.org/project/qim3d/1.7.0/) and its filter dependencies. Run this in the existing qim3d environment or a dedicated virtual environment.

```sh
python -B reference/qim3d/check.py
python -B reference/qim3d/filters.py -v
```

The [threshold](qim3d/check.py) and [filter](qim3d/filters.py) checks use the upstream wheel. The latter covers maximum and Gaussian functions and classes, dtype, shape, samples, unchanged source, destination identity, slabs and validation. It also checks Otsu, median, Sobel and trim for [client differences](../spec/README.md#client-compatibility). Its separate SciPy correlation test is an independent arithmetic check for StackProcessing. qim3d grayscale dilation and erosion have different semantics from the binary approximation.

The NumPy reference run used Python 3.12.16, qim3d 1.7.0, NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0, Dask 2026.11.0 and dask-image 2026.5.0. Dask execution is outside these cases. Keep this environment separate when native dispatch is introduced.

## Updating expectations

Keep one reviewed case per behavior. Record the new reference revision, the observed difference and the reason for accepting it in the same change. A new Rust result on its own is insufficient evidence to change a reference value.

## Whole-volume integration check

Run the current filter suite directly against the [matching release build](../bindings/README.md#reproduce) in a qim3d test environment. The client owns its public dispatch and fallback. The separate SciPy oracle exercises whole-array functions independently of that dispatch.

```sh
suite=$(mktemp -d)
PYTHONPATH="$PWD:$PWD/../qim3d:$PYTHONPATH" QIM3D_TEST_NATIVE=1 QIM3D_BACKEND=auto \
  python -B -m pytest -p no:cacheprovider --confcutdir=../qim3d/tests/filters \
  --basetemp="$suite/tmp" --import-mode=importlib -q ../qim3d/tests/filters
python -B reference/qim3d/maximum_batch.py
python -B reference/qim3d/scalar_types.py
```

The [scalar comparison](qim3d/scalar_types.py) runs 168 finite-data checks across the eight numeric types. It uses NumPy for strict threshold and SciPy for neighborhood filters, nearest resize and correlation. For integer correlation it applies the specified saturation and ties-to-even rounding to the binary64 reference. Keep this optional comparison outside routine correctness tests.

The [SciPy driver](qim3d/maximum_batch.py) checks 150 whole-volume maximum and minimum pairs, 24 Gaussian cases with full and partial axis selection, 36 reflected or zero-padded medians, and 12 endpoint resizes, including planes, lines and single voxels.

## Geometry, distance and stencil comparisons

See the [reproduction commands](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/PLANES.md#reproduce). The [geometry and distance driver](stackprocessing/planes.py) borrows real planes from separate arrays and compares to the existing native exports. The [F# stencil driver](../benchmarks/stencils.fsx) checks the released Chunk.Core entry points and the axis composition before timing. Use the existing sibling release assets read-only. Normal tests require neither reference.
