# Contributing to ChunkProcessing

Start with the [API guide](docs/API.md), [design](DESIGN.md) and
[release scope](docs/RELEASE.md). The host owns storage, lifetime and
scheduling. Keep kernels synchronous and provide an explicit memory
bound for each operation. Document any necessary allocation or copy.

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
