# Portable and libdeflate TIFF builds

**Keep the portable build as the default.** Try the accelerated reader
on compressed scientific stacks. For memory-sensitive workers a reader-only
build leaves the portable writer in place. The combined build speeds up
the fly scan at level 6 but makes the level-6 compressor substantially
larger and loses time on both ramp writes and incompressible reads.

Apple M1, macOS 26.7.4 arm64, Rust 1.100.1 release, geotiff-rust
`39e1615f2f94d68b27ccc6f69615943907a38ee5`. The same Python wrapper
loaded two native libraries built from the same source. The only build
difference was `--features libdeflate`. Both use a cache-disabled reader
and reuse an encoder and its encoded vector across strips of a page.
No full-page scratch was added. A non-native writer still swaps one strip
at a time.

## End-to-end results

Warm median milliseconds for a whole stack, portable / libdeflate. Ratios
are raw bytes divided by complete file bytes. All reads used identical
level-6 streams written independently by tifffile with one worker. Writes
include creation, finalization and publication, without a durability
barrier. The [CSV](backends-m1.csv) includes first and warm-up times,
median of the next three, file sizes and process RSS after the last pass.

| Level 6 input | Strip | Read ms | Write ms | Write ratio |
|---|---:|---:|---:|---:|
| Fly, 150×256×256 UInt8 | 64 KiB | 23.67 / 13.45 | 197.78 / 133.63 | 2.398 / 2.458 |
| Ramp, 16×512×512 UInt16 | 64 KiB | 1.81 / 1.69 | 13.08 / 15.79 | 42.518 / 46.309 |
| Same ramp | 256 KiB | 1.23 / 1.02 | 11.28 / 14.84 | 72.630 / 86.051 |
| Seeded noise, 16×512×512 UInt16 | 256 KiB | 1.47 / 2.29 | 139.63 / 78.86 | 0.999 / 1.000 |

The fly read improved 1.76× and write 1.48×. Its output shrank from
4,100,141 to 3,999,541 bytes. For this scan libdeflate level 1 took
50.92 ms with 2.325× compression. Portable level 2 took 79.45 ms with
2.285× compression. Level numbers do not promise equivalent bitstreams
or tradeoffs. Check representative data before selecting a level. The
noise read took longer despite equivalent output sizes. These small
cached workloads do not establish disk throughput or host pipeline speed.

## Live storage

The [heap probe](heap.rs) uses a borrowed 512×512 UInt16 ramp, eight
64 KiB strips and 64 BigTIFF pages. Exclude caller pixels. Count the
C allocations separately by linking the [context probe](codec_memory.c)
against the same compiled archive. The application uses ordinary allocators.

| Operation | Portable peak added Rust bytes | Native peak added Rust bytes | Additional native context bytes |
|---|---:|---:|---:|
| Read page | 106,974 | 62,312 | 19,728 |
| Write first page, level 6 | 454,848 | 66,700 | 864,903 |

The sum of peaks is a conservative planning estimate for that fixture,
excluding allocator overhead. Allow roughly 910 KiB per active native
level-6 writer here versus 444 KiB portable. One C context allocation
was measured per construction. Level 1 requested 202,759 bytes, levels
2–4 requested 668,295 and levels 5–9 requested 864,903. Add encoded
capacity, byte-swap storage where applicable, the caller's page, and the
writer's IFD/block metadata. Capacity scales with strip size. Contexts
are released after the page. Both readers retained zero additional Rust
bytes after the read. The Python process RSS includes arrays, import costs
and previous allocator activity. It cannot resolve the codec footprint
alone.

## Verification and reproduction

Both builds passed all three Rust integration tests including sparse
BigTIFF, and all 14 Python tests with .NET, libtiff, sparse offsets and
the six qim3d examples enabled. Checks include exact pixels, pooled
destinations, all levels, uneven final strips, invalid checksums, truncation,
trailing data and concatenated streams. Both libraries exported the same
ten private symbols. Reader-only and writer-only builds passed all three
Rust tests as well. Measurements apply to this M1 only.

Use [the source build prerequisites](../../tiff/README.md) plus psutil.
Run at the repository root with default Cargo paths. Substitute platform
library filenames where necessary. The fly volume stays in qim3d.

```sh
export PYTHONPATH="$PWD/bindings/python"
cargo build --manifest-path tiff/Cargo.toml --release --locked --no-default-features --target-dir tiff/target/portable
cargo build --manifest-path tiff/Cargo.toml --release --locked --features libdeflate --target-dir tiff/target/native
python -B benchmarks/tiff/backends.py tiff/target/portable/release/libchunkprocessing_tiff.dylib tiff/target/native/release/libchunkprocessing_tiff.dylib
cargo run --manifest-path tiff/Cargo.toml --release --locked --example heap
cargo run --manifest-path tiff/Cargo.toml --release --locked --features libdeflate --example heap
```

For the C probe set `inc` to the directory containing `libdeflate.h`
inside the pinned `libdeflate-sys-1.27.1/libdeflate` registry source.
Set `archive` to the matching `libdeflate.a` beneath the native Cargo
build directory. Run `cc -O2 -I "$inc" benchmarks/tiff/codec_memory.c "$archive" -o tiff/target/codec_memory`
then `tiff/target/codec_memory`. This measures the default bundled C
implementation. It does not instrument the timed processes.
