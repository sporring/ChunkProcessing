# Deflate investigation for geotiff-rust

**Implemented in fork revision `39e1615`.** See the
[new integration results](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/tiff/DEFLATE.md) and
[build options](../tiff/README.md#selecting-a-deflate-build).
The investigation below records the earlier baseline.

**Request.** Profile the strip decoder and encoder in geotiff-rust
`b848415f6ebded13c277c4b4c5800f55c718eb14`. Start with a bounded
decode-into operation for native strips. Evaluate an optional libdeflate
backend against the portable zlib-rs implementation using the same TIFF
contracts. Keep stock features available and avoid parallelism inside
the codec. No changes were made to the fork here.

## Why this is worth doing

The [page benchmark](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/TIFF.md) found a gap on 64 KiB
Deflate strips, especially the ramp. The [isolated comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/m1-tiff-deflate.csv)
removes file access, TIFF parsing, FFI page calls and output staging.
It uses the fork's actual `filters::decompress` and `compress_with_level`,
a flate2 reset experiment against the same zlib-rs backend, and
imagecodecs' libdeflate 1.26. The latter is called from Python, so its
numbers include Python block calls. The benchmark-only direct dependency
on flate2 uses the same version and backend already in the fork.

Median milliseconds per 4 MiB at 64 KiB per block on Apple M1, one
worker. Each read decodes the **same compressed streams** made by
libdeflate level 6. Each write takes identical raw bytes, no predictor,
level 6. Implementation-specific levels do not guarantee identical
compressed sizes. First and second calls precede three measured runs.

| Input | Fork read | Reuse + direct read | libdeflate read | Fork write | Reused write | libdeflate write |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UInt16 ramp | 13.05 | 12.77 | 8.70 | 49.67 | 49.44 | 23.27 |
| UInt16 random | 0.66 | 0.25 | 0.24 | 58.14 | 57.18 | 35.20 |
| StackProcessing UInt16 input | 0.80 | 0.60 | 0.54 | 4.36 | 4.14 | 4.55 |
| Fly UInt8 input | 9.08 | 8.74 | 6.25 | 78.69 | 78.83 | 60.21 |

Reuse helps some reads. Most of the ramp and fly encoding cost remains
inside the compressor. A level-6 ramp encoded by the fork occupies
3,810,484 bytes versus 3,931,772 with libdeflate. The fork trades
some time for a smaller stream in that case. The real fly data shows
the reverse size ordering. Increasing the block size to 256 KiB did
little for ramp encoding (51.49 ms). The CSV also contains an offline
horizontal difference experiment. On the ramp, level-6 fork output
fell to 34,176 bytes. On fly data it changed from 1,739,343 to 1,737,021.
Transform and inverse costs were excluded. This does not justify a
universal predictor change.

## Full-file tradeoff already available to consumers

[End-to-end data](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/m1-tiff-levels.csv) for the
150 × 256 × 256 UInt8 fly example, one strip per page. Includes physical
file creation, write, finish and installation. Each reader then reads
the same output on warm storage. Both readers verified all bytes after
each timed pass. Native reads ran first. All four settings are lossless.

| Fork level | Write ms | File bytes | Native read ms | tifffile read ms | tifffile write ms at same numbered level |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 59.11 | 5,971,185 | 30.48 | 22.58 | 55.42 |
| 2 | 81.14 | 4,302,396 | 28.87 | 20.77 | 85.63 |
| 3 | 96.81 | 4,193,304 | 28.57 | 20.47 | 103.58 |
| 6 | 199.22 | 4,100,141 | 24.91 | 19.23 | 165.21 |

Level 2 is a useful explicit write option for this dataset. It reduced
write time by 59% with 4.9% larger files. The faster level 1 increased
size by 46% and even expanded the random UInt16 probe beyond its input.
ChunkProcessing retains the existing default. Level tuning alone does
not resolve read performance.

## Suggested work in the fork

1. In `tiff-reader/src/filters.rs` measure `decompress_deflate` and
   `read_bounded_to_end`. The current path creates a decoder per block,
   reads into scratch up to 64 KiB and extends another vector.
   `block_decode.rs` and `strip.rs` then assemble the page. Consider
   a checked zlib-stream decode into the active row span for compatible
   chunky native strips. Reuse compressed input capacity and decode
   state per operation or explicit workspace. Avoid implicit per-thread
   retention. Preserve the existing reader API, cache bypass, zero
   fill, byte-order conversion, GDAL checks and bounded fallbacks.
2. In `tiff-writer/src/compress.rs` profile `compress_deflate_with_level`
   and its per-block ZlibEncoder and output vector. A caller-owned
   reusable encoded destination with a checked capacity bound could
   reduce churn. Measure this separately from changing codecs.
3. Compare optional libdeflate for complete zlib-wrapped streams with
   portable zlib-rs on arm64 and x64. Evaluate license, packaging,
   dependency maintenance, memory per handle, OS support, native
   dispatch, checksum checks and unsupported levels before adoption.
   Keep Rust decoding available. No Python dependency in production.
4. Require full data comparisons, exact stream completion, checksum
   verification, explicit trailing-byte policy, short or oversized
   output rejection, partial final strips, predictors, both endians,
   Classic and BigTIFF. Do not retry failed direct I/O. Report first
   and warm timings, bytes, live allocations and copies. The experiment
   uses exact complete blocks only. Its zero-copy decode destination
   does not exercise TIFF-specific padding or predictor handling.

## Reproduce from ChunkProcessing

Use the [source setup](../tiff/README.md), imagecodecs and tifffile.
The adjacent example files are read-only. No scientific data is stored
in the repository. The Python driver generates temporary block inputs
and independently decompresses every output stream. It includes the
first eight StackProcessing UInt16 slices and first 64 fly pages when
available. Grouping four fly pages into a synthetic 256 KiB block is a
codec experiment only. The full-file benchmark uses actual page geometry.

```sh
cargo test --manifest-path benchmarks/tiff/Cargo.toml --release --locked --example deflate
cargo build --manifest-path benchmarks/tiff/Cargo.toml --release --locked --example deflate
python -B benchmarks/tiff/deflate.py benchmarks/tiff/target/release/examples/deflate
python -B benchmarks/tiff/levels.py
```
