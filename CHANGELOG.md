# Change log

## Unreleased

* [Typed API consolidation](docs/TYPE_AUDIT.md) removes type-suffixed Rust
  and Python convenience calls. Use the generic entry points. .NET callers
  keep the same public overloads. Deploy matching native and managed builds.
* Rust dense equalization now accepts signed 8- and 16-bit spans with a
  custom output interval. Left-edge histogram replacement and accumulation
  accept the same eight source types.

## 0.1.0

Initial source candidate for low-level scientific image processing in Rust,
Python and .NET 10.

* Synchronous CPU kernels operate on borrowed data and write to
  caller-owned destinations. Supported operations include filters,
  geometry, segmentation, measurements, feature detection and real and
  complex Fourier transforms.
* Python API revision 1 adds `open_backend(path=None)` for selecting a
  matched numerical library, `BackendUnavailableError` for pre-execution
  fallback and `validate_sampling_source` for zero-copy layout checks.
* The Python interface works on resident arrays. Rust and .NET also
  support independently allocated planes for selected operations, including
  separate XY and Z Fourier passes. The host schedules work and retains
  the required input region.
* TIFF and BigTIFF, local Zarr v3 and HDF5 use separate optional native
  libraries. Building the numerical library requires none of them.
* The [candidate workflow](docs/PACKAGING.md) builds numerical and optional
  TIFF, Zarr and HDF5 packages for macOS arm64 and x64, Windows x64 and
  Linux x64. It checks installation before assembling the verified download. The Python wheel resolves the
  bundled library unless an explicit path override is given.
* Source version 0.1.0 is shared across the Rust, Python and managed
  components. The .NET assembly identity remains 1.0.0.0 so existing
  StackProcessing references continue to resolve.

Consult the [API guide](docs/API.md) for per-operation differences,
the [release definition](docs/RELEASE.md) for limits on layouts and
precision, and the [verification record](docs/BASELINE.md) for tested
configurations. PyPI and NuGet distribution are pending.
