# 0.1.0 source verification

On 22 December 2026 the source candidate passed the checks below on an
Apple M1 running macOS 26.7.4 arm64. This is the comparison point for
[local wheel and NuGet tests](PACKAGING.md#verification-record).
The checks used source builds and local native libraries. They establish
neither installation from a package nor performance on other processors.

## Inputs

| Source | Revision and configuration |
|---|---|
| ChunkProcessing | `2574ee8` plus the 0.1.0 cleanup, metadata, notices and documentation changes in this working tree |
| StackProcessing | `0549865e`, chunkProcessingBackend, with pre-existing local benchmark edits |
| Zarr.NET | `4375831` |
| qim3d | `5bb1a48`, chunkProcessingBackend for integration, separate pinned 1.7.0 wheel for reference fixtures |
| geotiff-rust | `39e1615f2f94d68b27ccc6f69615943907a38ee5` |

Toolchains were rustc 1.100.1, .NET SDK 10.0.203 and CPython 3.12.16.
The Python checks used separate environments. Reference and storage
dependencies included NumPy 2.5.5, SciPy 1.18.1, tifffile 2026.12.12,
imagecodecs 2026.11.11, zarr 3.4.2, numcodecs 0.17.1, h5py 3.16.0
and hdf5plugin 7.1.0.

## Numerical library

| Check | Result |
|---|---|
| Rust workspace, locked | 210 passed in debug and 210 in release |
| Rust core without default features | 177 passed |
| Source snapshot excluding ignored build products | 210 passed in a fresh debug target, Python imports and generator check passed, managed release build had zero warnings |
| Formatting, Clippy, rustdoc | Passed, including public documentation with FFT enabled |
| Python | 104 passed in 11 test scripts, module doctests and scalar generator check passed |
| .NET 10 | 17 F# scripts passed against the release DLL and matching native library, plus keypoint verification |
| Documentation | README example and API introduction examples ran in Python, Rust, C# and F# |
| Reference checks | Frozen StackProcessing and qim3d threshold fixtures, native dispatch and missing-library behavior passed |

Follow the [core workflow](../.github/workflows/rust.yml),
[binding instructions](../bindings/README.md#reproduce) and
[reference setup](../reference/README.md). Additional checks from the root
were `cargo test --locked -p chunkprocessing --no-default-features`,
`cargo clippy --workspace --locked --all-targets -- -D warnings`,
`cargo fmt --all -- --check` and `python -B tools/check_source.py`.
The assembly retained version 1.0.0.0 with file version 0.1.0.0.

The Python and C# maximum examples also ran in a separate directory
containing only the numerical native library, numerical Python modules,
managed assembly and example files. Python used an explicit
`CHUNKPROCESSING_LIB` path. .NET resolved the native library beside
the application. No storage adapter or native storage library was needed.

## Storage

| Release build | Rust | Independent and managed interoperability |
|---|---|---|
| TIFF portable | 4 regular tests and 1 explicit large-file test passed | 15 passed including libtiff, qim3d examples and .NET |
| TIFF libdeflate | Same 5 passed | Same 15 passed |
| Zarr | 3 passed | 96 profiles verified and .NET checks passed |
| HDF5 | 2 passed | 64 reads, 30 writes or patches, 2 sparse region checks and .NET checks passed |

See the [storage workflow](../.github/workflows/storage.yml) and the
[TIFF](../tiff/README.md), [Zarr](../zarr/README.md) and
[HDF5](../hdf5/README.md) instructions. For each TIFF build run the
normally ignored test separately with `cargo test --release --locked
--manifest-path tiff/Cargo.toml -- --ignored`, adding `--features libdeflate`
before the separator for the second build. Run `tiff/tests/accept.py`
with `CP_TIFF_LIBTIFF=1`, `CP_TIFF_SPARSE=1`, `CP_TIFF_EXAMPLES` pointing
at the sibling's `qim3d/examples` and `CP_TIFF_NET` pointing at the
managed assembly. Use separate output directories for the two native
libraries with the same filename. The sparse HDF5 tests accessed regions
of datasets with a logical size of 1 PiB each.

## Consumer acceptance

### StackProcessing

All **203 tests passed** in StackProcessing.Tests. Its separate
StorageInterop driver passed with Python verification. Both used the
matching numerical, portable TIFF, Zarr and HDF5 libraries. For the
source build place those four native libraries alongside the release
`ChunkProcessing.dll` in `build/consumer/lib`. With a populated NuGet
cache, run from the ChunkProcessing root in a fresh output directory.

```sh
out="$PWD/build/consumer"
for suite in StackProcessing.Tests StorageInterop
do
  dotnet build "../stackProcessing/tests/$suite/$suite.fsproj" \
    -c Release -m:1 --artifacts-path "$out/stack" --disable-build-servers \
    -p:ChunkProcessingAssembly="$out/lib/ChunkProcessing.dll" \
    -p:UseSharedCompilation=false -p:CollectCoverage=false \
    -p:EnableSigGeneration=false -p:GeneratePackageOnBuild=false \
    -p:RestoreSources="$HOME/.nuget/packages" -p:NuGetAudit=false
done
(cd "$out/stack/bin/StackProcessing.Tests/release" && dotnet StackProcessing.Tests.dll --summary)
python -B ../stackProcessing/tests/StorageInterop/check.py \
  "$out/stack/bin/StorageInterop/release/StorageInterop.dll"
dotnet fsi --lib:../stackProcessing/src/Chunk \
  --reference:"$out/lib/ChunkProcessing.dll" --exec bindings/dotnet/stream.fsx --long
```

The last command exercises the test harness with a bounded writer and
cancellation. At depths 17, 257, 4,097 and 1,100,000, peak rented capacity
remained **229,376 bytes**, with up to 226,674 active bytes in seven
buffers. At the largest depth all 2,200,000 rentals were returned.
The cancelled 4,097-plane run released all nine rentals. These figures
measure the pool. The long run cumulatively allocated 851,956,336 managed
bytes. Neither figure measures process RSS or guarantees the memory
requirements of an arbitrary pipeline.

### qim3d

| Test selection | Passed |
|---|---:|
| Required native backend | 253 |
| Automatic dispatch including fallbacks | 388 |
| Storage integration and translation | 89 |

The first two selections overlap. These are focused suites. To reproduce,
use the consumer's source environment and its
`docs/CHUNKPROCESSING.md` test selections at the revision above. Set
`QIM3D_TEST_NATIVE=1` and run each selection with `QIM3D_BACKEND=require`
or `auto` respectively. Use absolute paths to the tests from a scratch
directory with `python -B -m pytest -p no:cacheprovider -o addopts=`
and a fresh local `--basetemp`. For the third run use the default backend
with `QIM3D_TEST_TIFF=1`, `QIM3D_TEST_ZARR=1`, `QIM3D_TEST_HDF5=1`
and `QIM3D_TEST_NATIVE=1`. Select `tests/io/test_chunkprocessing*.py`
and `tests/processing/test_translation.py`. Set `CHUNKPROCESSING_LIB`
and the corresponding format library overrides to the absolute paths of
the release builds. Direct Python caches outside the consumer tree.

## Findings for packaging

* The qim3d source adapter imports `bindings.python._native`. This run
  placed the ChunkProcessing root, its `bindings/python` directory and the
  qim3d root on `PYTHONPATH`. Verify the loader import from a wheel with
  no checkout on the path before changing consumer defaults.
* Preprocessing the headers with Clang and comparing the declared
  `cp_*` names with `nm -gUj` showed exact matches for computation (535),
  each TIFF build (11), Zarr (7) and HDF5 (7). This checks symbol names.
  The binding tests exercise argument layouts and semantics.
* `otool -L` showed only system dependencies and a build-local install
  name on each dylib. Check relocation and signing on packaged files.
* The [notice inventory](../notices/README.md) reproduces the macOS
  source dependency set. Review the actual payload and blosc-src credits
  before publication. No wheel, NuGet installation, Windows or Linux
  result is claimed here.
