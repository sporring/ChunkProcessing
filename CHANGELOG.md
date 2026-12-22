# Change log

## 0.1.0 (unreleased)

Initial source candidate for low-level scientific image processing in Rust,
Python and .NET 10.

* Synchronous CPU kernels operate on borrowed data and write to
  caller-owned destinations. Supported operations include filters,
  geometry, segmentation, measurements, feature detection and real and
  complex Fourier transforms.
* The Python interface works on resident arrays. Rust and .NET also
  support independently allocated planes for selected operations, including
  separate XY and Z Fourier passes. The host schedules work and retains
  the required input region.
* TIFF and BigTIFF, local Zarr v3 and HDF5 use separate optional native
  libraries. Building the numerical library requires none of them.
* The [local numerical wheel and NuGet package](docs/PACKAGING.md) include
  matched native binaries for macOS arm64. The Python wheel resolves the
  bundled library unless an explicit path override is given.
* Source version 0.1.0 is shared across the Rust, Python and managed
  components. The .NET assembly identity remains 1.0.0.0 so existing
  StackProcessing references continue to resolve.

Consult the [API guide](docs/API.md) for per-operation differences,
the [release definition](docs/RELEASE.md) for limits on layouts and
precision, and the [verification record](docs/BASELINE.md) for tested
configurations. PyPI and NuGet distribution are pending.
