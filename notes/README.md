# Developer notes

Use the [user guides](../docs/README.md) for public calls and the
[operation specifications](../spec/README.md) for numerical and memory
contracts. The reviews and measurements here describe the revisions
they name. Proposals and handovers can include work that is still pending.

## Design and implementation

- [Design proposal](../DESIGN.md), [operation inventory](INVENTORY.md),
  [design review and licensing](REVIEW.md) and [roadmap](ROADMAP.md)
- [Core audit](CORE_AUDIT.md), [typed API audit](TYPE_AUDIT.md)
  and [binding review](BINDING_REVIEW.md)
- [CPU portability and tuning](CPU.md), [performance audit](PERFORMANCE_AUDIT.md),
  [FFT comparison](fft-comparison.md) and [benchmark protocols](../benchmarks/README.md)
- [Issue drafts](GITHUB_ISSUES.md)

## Integration and upstream requests

- [Consumer verification prompts](CONSUMER_PROMPTS.md)
- [StackProcessing handover](STACKPROCESSING_HANDOVER.md) and
  [TIFF integration](TIFF_STACKPROCESSING.md)
- qim3d [Gaussian smoothing](QIM3D_GAUSSIAN.md) and [TIFF integration](TIFF_QIM3D.md)
- geotiff-rust [Deflate investigation](GEOTIFF_RUST_DEFLATE.md)
  and [one-bit TIFF request](GEOTIFF_RUST_PACKED_BITS.md)
- [Packed Boolean chunks in zarrs](ZARRS_PACKED_BITS.md)

The standalone interoperability probes for [TIFF](tiff-reader-probe.zip),
[Zarr](zarr-interop-probe.zip) and [HDF5](hdf5-interop-probe.zip) contain
their own drivers and setup instructions.

## Packaging and releases

- [Building, checking and publishing candidate packages](PACKAGING.md)
- v0.1.0 [release definition](RELEASE.md), [verification baseline](BASELINE.md)
  and [preview announcement](ANNOUNCEMENT.md)

See [Contributing](../CONTRIBUTING.md) for source organization, testing
and maintaining the API reference.
