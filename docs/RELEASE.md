# 0.1.0 release definition

The [candidate packages](PACKAGING.md) include numerical operations and three optional storage components. Registry publication requires a [separate manual dispatch](PACKAGING.md#manual-publication) for each registry. See the [source baseline](BASELINE.md) for what has actually run and [the API guide](API.md) for supported operations.

The [preview announcement](ANNOUNCEMENT.md) includes Python and C# examples
for an extracted candidate feed. Use it for testing before registry publication.

## Scope

Ship the synchronous CPU kernels and FFT plans as the numerical component.
The Rust core keeps FFT opt-in. The Python and .NET numerical builds include
FFT. No storage library or reader should be necessary to import or use
numerical operations. Keep one repository and version all four components
together initially.

| Component | Python distribution | NuGet ID | Rust native library |
|---|---|---|---|
| Numerical | chunkprocessing | ChunkProcessing | chunkprocessing_ffi |
| TIFF and BigTIFF | chunkprocessing-tiff | ChunkProcessing.Tiff | chunkprocessing_tiff |
| Local Zarr v3 | chunkprocessing-zarr | ChunkProcessing.Zarr | chunkprocessing_zarr |
| HDF5 | chunkprocessing-hdf5 | ChunkProcessing.Hdf5 | chunkprocessing_hdf5 |

No registry reservation or public availability is implied. The Python
extras tiff, zarr and hdf5 install matching distributions. Each storage
wheel is also usable independently. Each .NET add-on includes its native
assets and a dependency on the exact numerical package version.
Keep the existing public storage types in ChunkProcessing.dll. Numeric-only
users pay no native storage dependency. Each format has its own source,
lockfile, documentation and tests. The TIFF build requires the [pinned
fork](../tiff/README.md#source-and-build).

The local packages include identical native bytes and matching license
texts. Rebuilding the numerical source ZIP produced both numerical packages
and passed 210 Rust tests. Binary hashes varied across builds. Retain the
checksum file with each candidate and repeat installed tests for any new
build, even when reusing the same version.

## Compatibility for 0.1

* Preserve public operation names, defaults, supported layouts, error
  contracts, numerical rules and buffer ownership within 0.1.x. Record
  fixes and intentional numerical changes in [the change log](../CHANGELOG.md).
  Review incompatible changes with both consumers before a new minor release.
* A kernel borrows input until its synchronous return. The caller supplies
  destinations and schedules work. Workspace and internal allocation vary
  by operation. Partition invariance applies to valid calls providing
  the required support. Global labelling and spline prefiltering can
  require full-domain storage. See [numerical rules](../spec/numerics.md)
  and [the window contract](../spec/windows.md).
* Python accepts the per-operation subset of native-endian, aligned,
  C-contiguous arrays. Only the documented sampling paths additionally
  accept certain positive-stride sources. See [Python](../spec/python.md)
  and [types](../spec/scalar-types.md). Unsupported views do not justify
  implicit conversion images. General ndarray support and full SciPy
  compatibility are outside 0.1. Keep qim3d fallback and Dask scheduling
  in qim3d. Use the public [matched backend](../spec/python.md#selecting-a-numerical-backend)
  for numerical calls without a checkout. Retain the private adapter for
  existing dispatch tests during migration.
* Keep the .NET 10 public span and plane interfaces, the existing
  assembly name and AssemblyVersion 1.0.0.0 for binary references.
  Use 0.1.0 for package and product versions and 0.1.0.0 for file version.
  StackProcessing can still pass a local assembly and the matching
  library paths. Its current source preparation includes Zarr by default,
  with TIFF and HDF5 opt-in. The consumer can select NuGet for numerical
  code alone or [for storage too](PACKAGING.md#stackprocessing).
  Exercise both build and publish.
* The private C ABI uses its own version. Ship a matched wrapper/native
  set. Retain the ABI and missing-library checks. Never infer that all v1
  binaries have the same symbols. Keep the environment overrides for
  development. Never retry a partially executed write on another backend.

## Targets and acceptance

The reference development target is macOS arm64 on Apple M1 with Python
3.12, NumPy 2.5.5 and .NET 10. The [core workflow](../.github/workflows/rust.yml)
also exercises Windows and Linux source builds. The [storage workflow](../.github/workflows/storage.yml)
is manual. The [candidate workflow](../.github/workflows/packages.yml)
requires installed checks on four runners before producing the final
download. See the [package guide](PACKAGING.md) for observed results.
Cross-platform performance studies, unrestricted views, higher derivative
orders and alternative convolution precision are deferred. Int32 plane
convolution uses Float32 inputs to the accumulator. Even an identity
coefficient can change 16,777,217 to 16,777,216.

Before enabling public binary distribution:

1. Build local candidate artifacts from a recorded revision. Check the
   actual linked files, runtime dependencies, source availability and
   per-component notices. On macOS replace build-local install names with
   relocatable names and check signing and loading after relocation.
   Review the [blosc-src attribution](../notices/README.md#sources-outside-the-crate-archives)
   for builds that include it. Keep publishing disabled.
2. On each proposed target install without a compiler, source directory
   on the import path or library path overrides. Run the README examples,
   native dispatch and mismatch checks. Check core alone, each format
   alone with the core, and all formats together.
3. Repeat consumer acceptance against those exact files. Check allocations,
   retained planes, failure cleanup, format round trips, native hits and
   fallbacks. Compare representative workloads with the source baseline.
4. Record supported OS, architecture, runtime versions and limitations
   for the actual artifacts. Obtain release approval before publishing.
