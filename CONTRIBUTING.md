# Contributing to ChunkProcessing

Start with the [API guide](docs/API.md), [design](DESIGN.md) and
[developer notes](notes/README.md). The host owns storage, lifetime and
scheduling. Keep kernels synchronous and provide an explicit memory
bound for each operation. Document any necessary allocation or copy.

## Finding a Rust implementation

Start with what the operation computes. Keep complete views, windows
and individual plane calls together. A public module can re-export
functions from private files without adding a wrapper or changing how
callers import them.

| Computation | Source |
|---|---|
| Shared image types and sample policies | [types/mod.rs](crates/chunkprocessing/src/types/mod.rs), including [plane windows](crates/chunkprocessing/src/types/plane_window.rs) and [binary views](crates/chunkprocessing/src/types/binary.rs) |
| Symmetric 3 × 3 matrices and matrix fields | [types/symmetric_matrix.rs](crates/chunkprocessing/src/types/symmetric_matrix.rs) |
| Vector fields and complex samples | [types/vector.rs](crates/chunkprocessing/src/types/vector.rs) and [types/complex.rs](crates/chunkprocessing/src/types/complex.rs) |
| RGB channels and color mapping | [color/mod.rs](crates/chunkprocessing/src/color/mod.rs) |
| XYZ vector operations and outer products | [linear_algebra/mod.rs](crates/chunkprocessing/src/linear_algebra/mod.rs) |
| Arithmetic, conversion, masks, thresholding and transforms | [types/mod.rs](crates/chunkprocessing/src/types/mod.rs), [transform.rs](crates/chunkprocessing/src/types/transform.rs) |
| Statistics, histograms and threshold estimation | [statistics/mod.rs](crates/chunkprocessing/src/statistics/mod.rs) and [statistics/histogram.rs](crates/chunkprocessing/src/statistics/histogram.rs) |
| Noise generation | [noise/mod.rs](crates/chunkprocessing/src/noise/mod.rs) |
| Histogram replay, including 64-bit keys | [statistics/equalization.rs](crates/chunkprocessing/src/statistics/equalization.rs) and [statistics/integer64.rs](crates/chunkprocessing/src/statistics/integer64.rs) |
| Fourier transforms and complex samples | [fft/transforms.rs](crates/chunkprocessing/src/fft/transforms.rs) with the `fft` feature, [fft/spectra.rs](crates/chunkprocessing/src/fft/spectra.rs) in all builds |
| Resize, including explicit plane pairs | [resampling/resize.rs](crates/chunkprocessing/src/resampling/resize.rs) |
| Crop, affine and Euler transforms | [resampling/crop.rs](crates/chunkprocessing/src/resampling/crop.rs) and [resampling/affine.rs](crates/chunkprocessing/src/resampling/affine.rs) |
| Coordinate sampling and splines | [resampling/coordinates.rs](crates/chunkprocessing/src/resampling/coordinates.rs), [resampling/integer64.rs](crates/chunkprocessing/src/resampling/integer64.rs) and [resampling/spline.rs](crates/chunkprocessing/src/resampling/spline.rs) |
| Convolution and Gaussian filtering | [convolution/mod.rs](crates/chunkprocessing/src/convolution/mod.rs) and [convolution/gaussian.rs](crates/chunkprocessing/src/convolution/gaussian.rs) |
| Gaussian derivatives | [derivatives/gaussian_derivative.rs](crates/chunkprocessing/src/derivatives/gaussian_derivative.rs) and [derivatives/gaussian_integer_derivative.rs](crates/chunkprocessing/src/derivatives/gaussian_integer_derivative.rs) |
| Extrema and median | [morphology/extrema.rs](crates/chunkprocessing/src/morphology/extrema.rs) and [median/mod.rs](crates/chunkprocessing/src/median/mod.rs) |
| Sobel magnitude | [derivatives/sobel.rs](crates/chunkprocessing/src/derivatives/sobel.rs) |
| Gradients, Hessians and Laplacians | [derivatives/finite_difference.rs](crates/chunkprocessing/src/derivatives/finite_difference.rs) for views, windows and planes |
| Dense derivative and structure tensor plans | [derivatives/dense.rs](crates/chunkprocessing/src/derivatives/dense.rs) and the [five-point centered stencil](crates/chunkprocessing/src/derivatives/centered4.rs) |
| Morphology and footprint ranks | [morphology/mod.rs](crates/chunkprocessing/src/morphology/mod.rs), including [sparse footprints](crates/chunkprocessing/src/morphology/neighborhood.rs), [balls](crates/chunkprocessing/src/morphology/ball.rs) and [rectangles](crates/chunkprocessing/src/morphology/rectangle.rs) |
| Structure tensor fields | [derivatives/structure_tensor.rs](crates/chunkprocessing/src/derivatives/structure_tensor.rs) |
| PCA and symmetric eigensystems | [linear_algebra/pca.rs](crates/chunkprocessing/src/linear_algebra/pca.rs), [linear_algebra/eigen.rs](crates/chunkprocessing/src/linear_algebra/eigen.rs) and [linear_algebra/batched.rs](crates/chunkprocessing/src/linear_algebra/batched.rs) |
| Harris, Förstner and Hessian scores | [derivatives/response.rs](crates/chunkprocessing/src/derivatives/response.rs) |
| Subpixel stationary points | [geometry/stationary.rs](crates/chunkprocessing/src/geometry/stationary.rs) |
| Discrete spatial and scale extrema | [geometry/extrema.rs](crates/chunkprocessing/src/geometry/extrema.rs) |
| Marching tetrahedra and surface area | [geometry/surface.rs](crates/chunkprocessing/src/geometry/surface.rs) and [types/triangle.rs](crates/chunkprocessing/src/types/triangle.rs) |
| Point-set registration and section alignment | [registration/mod.rs](crates/chunkprocessing/src/registration/mod.rs) |
| Connected components | [morphology/labeling.rs](crates/chunkprocessing/src/morphology/labeling.rs) and [morphology/labeling_slabs.rs](crates/chunkprocessing/src/morphology/labeling_slabs.rs) |
| Distance transforms | [morphology/distance.rs](crates/chunkprocessing/src/morphology/distance.rs) |

The [crate root](crates/chunkprocessing/src/lib.rs) declares one public
module per top-level directory. The [module map](docs/API.md#rust-modules)
lists the public submodules. Keep implementation details such as convolution
dispatch private and re-export frequent calls without wrapper functions.
The internal `check_lengths` helper in [types/vector.rs](crates/chunkprocessing/src/types/vector.rs)
checks a fixed number of slices against one expected length before writing.
Color, linear algebra, mask and threshold operations share this check.
The [pointwise types](crates/chunkprocessing/src/types/pointwise.rs) define
`Arithmetic`, `Comparison`, `Logic`, `Operand` and `Unary` for view methods.
Sample ordering, rank storage and rounding are shared across operations
in [types/scalar.rs](crates/chunkprocessing/src/types/scalar.rs).
Use [types::filled](crates/chunkprocessing/src/types/mod.rs) when a kernel
needs a checked, initialized vector. Prefer caller scratch or a reusable
plan for repeated image operations.
Keep operation-specific types such as `Ball` and `Gaussian` with their
algorithms. For connected components, start with `morphology/labeling.rs`.

Import `convolution`, `derivatives` and `median` directly from
the crate root. Each directory's `mod.rs` lists its public operations.
The shared `Boundary` and its internal `boundary` index calculation live in
[types/boundary.rs](crates/chunkprocessing/src/types/boundary.rs).
Gaussian passes
live in [convolution/separable.rs](crates/chunkprocessing/src/convolution/separable.rs).
They share [rolling XY storage](crates/chunkprocessing/src/convolution/rolling.rs)
with [factored convolution](crates/chunkprocessing/src/convolution/prepared.rs).
Keep layout checks and traversal
in [view.rs](crates/chunkprocessing/src/types/view.rs) and
[window.rs](crates/chunkprocessing/src/types/window.rs). Keep numerical
decisions, such as which neighbors to visit, with the operation.

## Changing an operation

1. Write or update the [specification](spec/README.md) first. Include
   the language interfaces, numerical rules, support region, layouts,
   scratch, ownership and failure behavior.
2. Add a failing test with an independent expectation. Exercise physical
   borders, partitions, singleton axes, invalid calls and destination
   guards where applicable. Keep [consumer comparisons](reference/README.md)
   separate from [numerical acceptance](spec/numerics.md).
3. Implement the change. Investigate implementation errors first. Explain
   any correction to a test or specification and check both consumers.
   Keep external checkouts read-only and direct build output here.
4. Update the public documentation and [change log](CHANGELOG.md).
   Include [benchmarks](benchmarks/README.md) for performance-sensitive
   changes, reporting allocations and throughput on the measured CPU.

## Maintaining the reference

Keep user guides and migration instructions in `docs/`. Put implementation
reviews, handovers and release procedures in `notes/` and link them from
the [notes index](notes/README.md). Keep benchmark data and protocols
in `benchmarks/`.

Use [rustdoc](https://doc.rust-lang.org/rustdoc/how-to-write-documentation.html)
for Rust, [PEP 257](https://peps.python.org/pep-0257/) with
[NumPy-style sections](https://numpydoc.readthedocs.io/en/latest/format.html)
for Python and [XML documentation comments](https://learn.microsoft.com/en-us/dotnet/csharp/language-reference/xmldoc/recommended-tags)
for .NET. Keep mathematical conventions in the linked operation
specifications. Update the [API guide](docs/API.md) and the relevant native help together.
Edit `bindings/generate_scalar.py` for generated .NET overloads.
Regenerate the language references from a full checkout with NumPy available.
Use a fresh rustdoc output directory to avoid stale pages. The Rust generator
reads public rustdoc pages, the Python generator compares signatures to
docstrings, and the .NET generator matches the compiler XML to C# declarations.

```sh
cargo doc --locked --no-deps -p chunkprocessing --features fft
python -B tools/rust_api_reference.py
python -B tools/python_api_reference.py
dotnet build bindings/dotnet/ChunkProcessing.csproj -c Release
python -B tools/dotnet_api_reference.py bindings/dotnet/bin/Release/net10.0/ChunkProcessing.xml
```

Append `--check` to each generator command to compare without writing.
If using a custom Cargo target directory, pass its `doc/chunkprocessing`
directory to `tools/rust_api_reference.py`. If using a custom .NET artifacts
directory, pass the matching assembly XML path.
Review the generated output against the operation specifications.

Run `cargo test --workspace --locked`, `cargo doc --locked --no-deps -p chunkprocessing --features fft`,
`python -m doctest bindings/python/chunkprocessing.py` with the [Python source environment](docs/API.md#python), and `dotnet build bindings/dotnet/ChunkProcessing.csproj -c Release`.
For distribution verify help from an installed wheel and ship
`ChunkProcessing.xml` next to `ChunkProcessing.dll` in the NuGet package.
Keep both release checks separate from the local source build.

## Local checks

With Rust and Cargo installed, run the following from the repository root.

```sh
cargo fmt --all -- --check
cargo test --workspace --locked
cargo test --workspace --locked --release
cargo clippy --workspace --locked --all-targets -- -D warnings
```

For binding changes use Python 3.12 with NumPy and the .NET 10 SDK.
Run `python -B tools/check_source.py` and
`python -B bindings/generate_scalar.py --check`. Build the matching
native library and run the [binding tests](bindings/README.md#reproduce).
The [core workflow](.github/workflows/rust.yml) lists the commands.
Use the separate [storage checks](.github/workflows/storage.yml) when
changing a reader or writer.

For changes to the numerical packages follow the [local package checks](notes/PACKAGING.md).

Explain new dependencies and update the [notices](notices/README.md)
when their sources, features or licenses change. Keep core checks usable
without the TIFF fork or either consumer. Describe what ran and what
remains unverified in your pull request.
