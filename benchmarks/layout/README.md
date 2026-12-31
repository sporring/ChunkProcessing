# Volumes and borrowed slices

For 2D images and borrowed rows, use the [planar supplement](planar/README.md).
The commands below are for the existing 3D study.

Use the [manuscript runner](study/README.md) from the repository root.
It records the source fingerprint, power readings and native binaries.
Each invocation creates a separate evidence directory and ZIP.

```sh
sh benchmarks/layout/study/m1.sh --replay
sh benchmarks/layout/study/m1.sh --tool rust
```

Replay verifies the recorded AC campaigns and ten v0.1.0 table fragments
without timing new workloads. The Rust campaign measures the current core,
Python and .NET bindings and the FFT. Run [external comparisons](study/external.md)
explicitly and label results reused from another campaign.

For the [direct Rust comparisons in Tables 12 and 13](direct-m1/README.md)
run `sh benchmarks/layout/study/m1.sh --direct-only`. The primary resident
FFT row includes fresh planning on every call.

## Evidence and controls

- [AC primary study](ac/README.md) covers the large sweeps, external matrix,
  storage controls and EMD-5880 reconstruction.
- [AC repeat](ac-repeat/README.md) covers the [resident protocol](protocol.md),
  fixed-address controls, median candidates, bindings and depth sweep.
- [Release drivers](release/README.md) include external comparators, numerical
  verification and summary generation. Use the study runner to select the
  correct build and data directory for a new campaign.

## Traversal across operations

Compare [fixed-address controls](controls.rs) and [descriptor traversal](owners.rs)
with the [layout driver](layout.rs). Hold the underlying pixels and storage
addresses fixed while changing descriptor counts. Check every output against
the same oracle and measure memory separately with [residency.rs](residency.rs).

The [original instructions and data](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/layout/README.md)
cover the first traversal experiments, binding controls, tables and figures.
Use the [historical snapshot](../README.md#retaining-evidence) for
`tables.py`, `controls.py`, `package.py`, `release/bundle.py` or
`ac/compare_power.py` when they require inputs from earlier campaigns.
