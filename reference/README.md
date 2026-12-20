# Checking the upstream implementations

Run these checks explicitly from the ChunkProcessing root when refreshing evidence. Normal `cargo test --workspace --locked` runs without either client. The numerical drivers use [shared fixtures](../tests/fixtures/) and small inline probes and fail on disagreement. They never update the expected results or collect timing baselines.

## StackProcessing

Use a read-only checkout of [StackProcessing at 291d7e5](https://github.com/sporring/stackProcessing/tree/291d7e53f7540de3c8618dc178d4aeae9e080af4) and the .NET 10 SDK. Check the revision and run the threshold driver directly from source.

```sh
git -C ../stackProcessing rev-parse HEAD
python3 -B reference/stackprocessing/check_specs.py
dotnet fsi --lib:../stackProcessing/src/Chunk --exec reference/stackprocessing/check.fsx
```

The [binding probes](../bindings/README.md) also use StackProcessing 27da9d6. Compared with 291d7e5, the two Chunk source files and StackProcessing.fs each gained one SPDX header. The index checker ignores that exact header to retain the original line numbers.

The optional [index check](stackprocessing/check_specs.py) compares the public named bindings and line ranges in [the specification index](../spec/stackprocessing.md) with the pinned façade. It checks coverage by name only.

The F# script loads the two files compiled by [Chunk.Core.fsproj](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/Chunk/Chunk.Core.fsproj). It invokes [thresholdToUInt8Chunk](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/Chunk/ChunkFunctions.fs#L2177) directly. This checks the numerical kernel, active buffer length and shape. It leaves pipeline metadata, reference counting across stages and asynchronous behavior for tests in StackProcessing. This particular kernel does not call the native lowlevel library.

If the image project has since moved, add a new reference driver and record the new revision. Keep the existing fixture until any behavioral difference has been reviewed.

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

The original probe at 05a9e98d was untracked. StackProcessing b7886c24 reproduces that historical control with `--fixed-plane`. Expect the following command to report a mismatch on the tested M1.

```sh
dotnet fsi --lib:"$managed" --lib:"$tests" --lib:"$asyncseq" \
  --reference:"$managed/ChunkProcessing.dll" \
  --exec ../stackProcessing/benchmarks/ChunkBackend/AxisProbe.fsx --fixed-plane
```

The unchanged probe **exited with failure** on Apple M1 across 504 output planes. At each of one and three workers the 31 × 17 × 11 case had six Y6 and seven Z6 failures. All failed samples matched separate Float32 multiply/add in the Rust fixed-plane kernel and fused multiply-add in the native reference. No other order or tested shape exceeded the tolerance. The counts repeat the same 13 samples across worker settings.

| First failing sample, zero-based | Rust fixed plane | StackProcessing axis |
|---|---:|---:|
| Y6, z=2, XY index 249 | −0.163706020 | −0.163707688 |
| Z6, z=4, XY index 98 | 0.336082399 | 0.336084247 |

The [standalone regression](../crates/chunkprocessing/tests/convolution.rs) takes the seven input values for each row above in exact Float32 bits from the probe's System.Random(42) sequence. It preserves the [fixed-plane contract](../spec/operations/convolution-3d.md#stackprocessing-axis-compatibility-limit) and shows why this fixed-plane call cannot replace those axis stages. There is no change to dispatch or the integration tolerance.

### Axis and pointwise compatibility

At StackProcessing b7886c24 the probe invokes the [dedicated axis call](../spec/operations/axis-pass.md) directly. Earlier cfdd1b93 only tested fixed planes. Use the [local release setup](../bindings/README.md#reproduce) and the existing release assets and `asyncseq` path [above](#byte-logic-and-planar-vectors). Select a current StackProcessing build containing the public stages. Put the matching native library first if the client directory also contains an older copy.

```sh
export STACKPROCESSING_BACKEND=stack DOTNET_TieredCompilation=0
export LOWLEVEL="$tests/liblowlevel.dylib" DYLD_LIBRARY_PATH="$managed:$tests"
for script in ../stackProcessing/benchmarks/ChunkBackend/AxisProbe.fsx reference/stackprocessing/gaussian.fsx reference/stackprocessing/passes.fsx; do
  dotnet fsi --lib:"$managed" --lib:"$tests" --lib:"$asyncseq" \
    --reference:"$managed/ChunkProcessing.dll" --exec "$script" || exit 1
done
python -B reference/stackprocessing/axis.py
python -B reference/stackprocessing/u16.py
```

The [Gaussian probe](stackprocessing/gaussian.fsx) matched 14 sigmas × 32 radii exactly against StackProcessing on M1. It also checks the dedicated three-tap UInt16 rounding case. The [older public filter checks](stackprocessing/filters.fsx) retain the historical rejection of zero for that reference version. Test the new [zero-sigma decision](../spec/operations/gaussian-3d.md#identity-and-pass-planning) separately with the Rust and wrapper tests.

On M1 the dedicated probe had maximum absolute error **zero across 504 output planes** covering X, Y and Z orders 1–6, three shapes and one and three workers. The [NumPy driver](stackprocessing/axis.py) compared both C interfaces directly, including widths 1 through 131 at selected boundaries, signed kernels of odd lengths up to 63, clipped support and typed intermediates of Gaussian chains. It found zero unequal samples among 6,940,080 Float32 and 6,940,094 UInt16 results. The [fixed UInt16 comparison](stackprocessing/u16.py) passed for 410,638 samples. See the [benchmark](../benchmarks/AXIS.md) for native build identity and performance.

The [stage comparison](stackprocessing/passes.fsx) passed on the same host. It checks casts at short lengths and vector tails, paired and scalar arithmetic, IEEE cases including signed-zero clamp, comparisons, thresholds, statistics, five ordered projections, a signed Int16 histogram and population covariance. Only the tested builds and inputs have this evidence. Production dispatch remains a client decision.

### Cubic median

The [median probe](stackprocessing/median.fsx) uses the same local build, environment and release assets as the [axis and pointwise check](#axis-and-pointwise-compatibility). Run it separately from the standalone managed tests.

```sh
dotnet fsi --lib:"$managed" --lib:"$tests" --lib:"$asyncseq" \
  --reference:"$managed/ChunkProcessing.dll" --exec reference/stackprocessing/median.fsx
```

On M1, 40 direct comparisons and eight separate singleton policy checks passed. The original stage returns zero for a positive-radius one-voxel image. ChunkProcessing preserves that voxel. They cover UInt8, UInt16, Int32 and finite Float32, six shape/radius cases and one or three reference workers. The probe passes active pooled bytes to the Rust wrapper, checks each output against its specified behavior, checks input preservation and verifies the reference count before returning each owner. The [separate benchmark](../benchmarks/MEDIAN.md) uses a bounded rolling ring.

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

See the [reproduction commands](../benchmarks/PLANES.md#reproduce). The [geometry and distance driver](stackprocessing/planes.py) borrows real planes from separate arrays and compares to the existing native exports. The [F# stencil driver](../benchmarks/stencils.fsx) checks the released Chunk.Core entry points and the axis composition before timing. Use the existing sibling release assets read-only. Normal tests require neither reference.
