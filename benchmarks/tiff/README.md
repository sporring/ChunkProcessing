# TIFF codec and allocation probes

Use the [TIFF build prerequisites](../../tiff/README.md), including the
matching geotiff-rust checkout. These examples have their own Cargo workspace.
From the repository root, run

```sh
cargo run --release --locked --manifest-path benchmarks/tiff/Cargo.toml --example heap
cargo build --release --locked --manifest-path benchmarks/tiff/Cargo.toml --example deflate
python3 -B benchmarks/tiff/deflate.py benchmarks/tiff/target/release/examples/deflate
```

The Python driver uses NumPy, tifffile and imagecodecs. On Windows append
`.exe` to the executable name. Repeat the Cargo commands with
`--features libdeflate` and run the Python driver again after rebuilding.
Record each profile separately. The heap probe excludes caller pixel
storage. See the [codec investigation](../../notes/GEOTIFF_RUST_DEFLATE.md)
for the measurement protocol.
