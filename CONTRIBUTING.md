# Contributing to ChunkProcessing

Start with the [API guide](docs/API.md), [design](DESIGN.md) and
[release scope](docs/RELEASE.md). The host owns storage, lifetime and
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
| RGB channels and color mapping | [vector/rgb/mod.rs](crates/chunkprocessing/src/vector/rgb/mod.rs) |
| XYZ vector operations and outer products | [vector/linear_algebra/mod.rs](crates/chunkprocessing/src/vector/linear_algebra/mod.rs) |
| Arithmetic, conversion, masks, thresholding and transforms | [intensity/mod.rs](crates/chunkprocessing/src/intensity/mod.rs) |
| Statistics, histograms and threshold estimation | [reductions/mod.rs](crates/chunkprocessing/src/reductions/mod.rs) and [reductions/histogram.rs](crates/chunkprocessing/src/reductions/histogram.rs) |
| Noise generation | [noise/mod.rs](crates/chunkprocessing/src/noise/mod.rs) |
| Histogram replay, including 64-bit keys | [intensity/equalization/mod.rs](crates/chunkprocessing/src/intensity/equalization/mod.rs) and [intensity/equalization/integer64.rs](crates/chunkprocessing/src/intensity/equalization/integer64.rs) |
| Fourier transforms and complex samples | [fft/transforms.rs](crates/chunkprocessing/src/fft/transforms.rs) with the `fft` feature, [fft/spectra.rs](crates/chunkprocessing/src/fft/spectra.rs) in all builds |
| Resize, including explicit plane pairs | [resampling/resize.rs](crates/chunkprocessing/src/resampling/resize.rs) |
| Crop, affine and Euler transforms | [resampling/crop.rs](crates/chunkprocessing/src/resampling/crop.rs) and [resampling/affine.rs](crates/chunkprocessing/src/resampling/affine.rs) |
| Coordinate sampling and splines | [resampling/coordinates.rs](crates/chunkprocessing/src/resampling/coordinates.rs), [resampling/integer64.rs](crates/chunkprocessing/src/resampling/integer64.rs) and [resampling/spline.rs](crates/chunkprocessing/src/resampling/spline.rs) |
| Convolution and Gaussian filtering | [convolution/mod.rs](crates/chunkprocessing/src/filters/convolution/mod.rs) and [gaussian/mod.rs](crates/chunkprocessing/src/filters/gaussian/mod.rs) |
| Extrema and median | [morphology/extrema.rs](crates/chunkprocessing/src/morphology/extrema.rs) and [median/mod.rs](crates/chunkprocessing/src/filters/median/mod.rs) |
| Sobel magnitude | [derivative/sobel.rs](crates/chunkprocessing/src/filters/derivative/sobel.rs) |
| Gradients, Hessians and Laplacians | [derivative/finite_difference.rs](crates/chunkprocessing/src/filters/derivative/finite_difference.rs) for views, windows and planes |
| Dense derivative and structure tensor plans | [derivative/dense.rs](crates/chunkprocessing/src/filters/derivative/dense.rs) and the [five-point centered stencil](crates/chunkprocessing/src/filters/derivative/centered4.rs) |
| Morphology and footprint ranks | [morphology/mod.rs](crates/chunkprocessing/src/morphology/mod.rs), including [sparse footprints](crates/chunkprocessing/src/morphology/neighborhood.rs), [balls](crates/chunkprocessing/src/morphology/ball.rs) and [rectangles](crates/chunkprocessing/src/morphology/rectangle.rs) |
| Structure tensors, PCA and eigensystems | [structure_tensor/mod.rs](crates/chunkprocessing/src/structure_tensor/mod.rs) and [structure_tensor/batched.rs](crates/chunkprocessing/src/structure_tensor/batched.rs) |
| Keypoint responses and spatial selection | [keypoints/mod.rs](crates/chunkprocessing/src/keypoints/mod.rs) |
| Point-set registration and section alignment | [registration/mod.rs](crates/chunkprocessing/src/registration/mod.rs) |
| Connected components | [morphology/labeling.rs](crates/chunkprocessing/src/morphology/labeling.rs) and [morphology/labeling_slabs.rs](crates/chunkprocessing/src/morphology/labeling_slabs.rs) |
| Distance transforms | [morphology/distance.rs](crates/chunkprocessing/src/morphology/distance.rs) |

The [crate root](crates/chunkprocessing/src/lib.rs) declares one public
module per top-level directory. The [module map](docs/API.md#rust-modules)
lists the public submodules. Keep implementation details such as convolution
dispatch private and re-export frequent calls without wrapper functions.
The [vector module](crates/chunkprocessing/src/vector/mod.rs) exports RGB
and vector operations and shares its internal `check_lengths`
helper with mask and threshold operations. The helper checks a fixed
number of slices against one expected length before writing.
Sample ordering, rank storage and rounding are shared across operations
in [types/scalar.rs](crates/chunkprocessing/src/types/scalar.rs).
Use [types::filled](crates/chunkprocessing/src/types/mod.rs) when a kernel
needs a checked, initialized vector. Prefer caller scratch or a reusable
plan for repeated image operations.
Keep operation-specific types such as `Ball` and `Gaussian` with their
algorithms. For connected components, start with `morphology/labeling.rs`.

Start with [filters/mod.rs](crates/chunkprocessing/src/filters/mod.rs),
[resampling/mod.rs](crates/chunkprocessing/src/resampling/mod.rs) and
[morphology/mod.rs](crates/chunkprocessing/src/morphology/mod.rs) for each family's
public operations. The shared boundary modes and index mapping live in
`filters/mod.rs`, which also exports whole-array filters. Gaussian passes
live in [gaussian/separable.rs](crates/chunkprocessing/src/filters/gaussian/separable.rs).
They share [rolling XY storage](crates/chunkprocessing/src/filters/convolution/rolling.rs)
with [factored convolution](crates/chunkprocessing/src/filters/convolution/prepared.rs).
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

For changes to the numerical packages follow the [local package checks](docs/PACKAGING.md).

Explain new dependencies and update the [notices](notices/README.md)
when their sources, features or licenses change. Keep core checks usable
without the TIFF fork or either consumer. Describe what ran and what
remains unverified in your pull request.
