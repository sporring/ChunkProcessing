# TIFF and Zarr storage experiments on Apple M1

**Keep StackProcessing’s existing streaming path.** First investigate the Zarr.NET Blosc interoperability failures and the cost of buffering small local transfers. Rust reads are promising. The tested default Rust Zarr store adds a wait per chunk on writes. That can stall a bounded pipeline as soon as the writer falls behind. None of these experiments changes a client, a library default or file durability.

## What affects streaming

The [controlled run](results/m1-stream.csv) copied 8 MiB of raw UInt16 from disk through one reusable block to a fresh store. Each column gives the warmed median for the whole volume. Only compare within each pair of controls.

| Decoded chunk | Files | .NET 1 MiB buffer ms | .NET buffering off ms | .NET allocated MiB, on / off | Rust sync each file ms | Rust ordinary close ms |
|---|---:|---:|---:|---:|---:|---:|
| 32 KiB | 256 | 165.63 | 54.29 | 513.76 / 0.76 | 1705.55 | 38.19 |
| 256 KiB | 32 | 40.22 | 18.67 | 64.18 / 0.11 | 237.26 | 25.63 |
| 1 MiB | 8 | 8.70 | 9.97 | 0.04 / 0.04 | 85.39 | 7.78 |
| 4 MiB | 2 | 4.91 | 9.28 | 0.02 / 0.02 | 22.83 | 6.47 |

**.NET allocation.** Zarr.NET’s `LocalFileSystemStore.cs` requests 1 MiB per FileStream in the caller-memory read and write overloads. For 256 small raw chunks, 256 reads plus 256 writes can account for 512 MiB of allocation. This is cumulative garbage collector traffic. Peak RSS in the paired 32 KiB test was 51.5 MiB with buffering and 56.3 MiB without. Lower allocation did not imply lower peak RSS. The original store took 200.08 ms with 513.57 MiB allocated in this run.

The two diagnostic stores differ only in FileStream buffer size (1,048,576 vs 1 byte). Both use the same array and codec code. In a [reverse-order repeat](results/m1-stream-reverse.csv), 32 KiB chunks took 359.24 vs 110.71 ms, again about 3× faster with buffering off. Absolute times varied considerably. At 4 MiB the result reversed to 9.42 vs 7.37 ms. No consistent large-slab advantage emerged. With Zstd, an encoded 1 MiB slab can fall below the buffer threshold. The paired managed allocations were 43.18 vs 35.17 MiB per volume. Compression still allocates.

**Rust synchronization.** The pinned `zarrs_filesystem 0.3.15` calls `File::sync_all()` before reporting a successful chunk write. Ordinary close can leave dirty pages in the OS cache. The matched Rust controls use identical file creation, codec and write calls. Only one calls `sync_all()`. At 32 KiB that changed write-only time from 35.54 ms to 1801.73 ms. The regular store took 1605.64 ms. This isolates a major cost of waiting for each file. It establishes neither sustained device bandwidth nor crash consistency of a complete dataset.

**Recommended experiment in StackProcessing.** Test a change limited to the small FileStream transfers in Zarr.NET with real pooled destinations. Preserve short-read checks, cancellation, key validation, file completion and error propagation. Measure actual batch writes, partial edges, compressed lengths and typical thick slabs. Use the same input, codec, worker count, queue capacity and persistence requirement. Compare reader → compute → writer throughput, writer stalls, managed allocation, peak live pool bytes and RSS through completion. Include a slow sink and a volume larger than RAM. Keep the existing route wherever a candidate regresses. The isolated direct stores here are unsuitable as production replacements.

## Storage choices

- **Zarr.NET compatibility in the measured build.** See the [standalone error report](https://github.com/sporring/ChunkProcessing/blob/75ed4717f80c6376bf021c97978085094ee02da0/docs/ZARRNET_BLOSC_REPORT.md) for a tested reproducer. Python rejected .NET Blosc/LZ4 output even with Python metadata. Separately, the OME writer emitted an incompatible shuffle name. All three affected main cases are excluded. The Zstd experiment uses a Python-created array through Zarr.NET's array API. It does not imply a Zstd option in StackProcessing’s OME writer.
- **StackProcessing TIFF.** On 64 planes, Rust took 15.42 ms for raw copy and 203.40 ms for Deflate. BitMiracle took 47.40 and 409.66 ms. Test Rust behind an optional reader or writer only after validating the actual TIFF layouts, tags and managed buffer lifetimes. The C libtiff shim was competitive for raw data.
- **qim3d.** Keep tifffile, which had the fastest Deflate copy here at 138.97 ms. The optional Python zarrs pipeline improved 256 KiB Zarr copy from 51.07 to 26.44 ms raw, 69.72 to 34.46 ms Blosc/LZ4 and 128.08 to 77.72 ms Zstd. Peak RSS stayed around 65–66 MiB. Retain the standard Python path for unsupported versions and layouts. Verify native dispatch in integration tests. These measurements do not cover Dask.
- **Portability.** Only macOS arm64 ran natively. Python 3.12 binary-only dependency resolution succeeded for Windows x64 MSVC and Linux x64 manylinux 2.28 including the optional zarrs wheel. This is a package availability check. Run the [manual workflow](../.github/workflows/storage.yml) and the separate .NET comparison on each OS before adopting a backend. Recheck pins and codec behavior for new versions.

## Reading the results

[Run instructions](storage/README.md) · [Protocol](storage/PROTOCOL.md) · [Main samples](results/m1-storage.csv) · [Controlled samples](results/m1-stream.csv) · [Reverse order](results/m1-stream-reverse.csv)

- Apple M1, macOS 26.7.4 arm64, rustc 1.100.1 release, .NET SDK 10.0.203 Release, Python 3.12.16. Rust zarrs 0.23.15 and tiff 0.11.3. Python zarr 3.4.2, zarrs 0.2.3, numcodecs 0.17.1, tifffile 2026.12.12 and imagecodecs 2026.11.11. C libtiff 4.7.2. BitMiracle.LibTiff.NET 2.4.660 and the [identified Zarr.NET binary](https://github.com/sporring/ChunkProcessing/blob/75ed4717f80c6376bf021c97978085094ee02da0/docs/ZARRNET_BLOSC_REPORT.md#environment-and-scope).
- Separate child per case with one request at a time. Thread limits are set where supported. This does not exclude internal helper threads. Local files, warm caches, deterministic noisy gradient with unique block markers. Zarr v3 UInt16 TCZYX, T=C=1, full chunks. TIFF uses one single-strip file per XY plane. Deflate level 6, Blosc LZ4 level 5 byte shuffle or plain Zstd level 3. Different chunk templates and codec implementations can change compression ratios. See stored bytes in the CSV.
- Times show **first trial / median of the next three**, in milliseconds. Each worker reads first, then writes a marked template, then copies via decoded memory. Copy is timed independently. Include opens, lazy initialization inside the operation, closes and finalization. Exclude process startup, fixture and Zarr metadata creation, and verification. MiB/s counts logical input once. These small, warm runs had other host activity and substantial timing variation. Use them to choose experiments, not as performance gates.
- RSS covers the whole worker including its runtime, reusable destination, one expected block and verification pass. It excludes the parent verifier. Managed allocation uses the change in process-wide GC allocated bytes per trial. A blank allocation column means unmeasured. Caller-owned buffers do not guarantee zero codec scratch or internal copies. At fixed 32 KiB raw chunks and depths 16 → 64, Rust RSS was about 4.9 → 5.0 MiB and Zarr.NET 51.3 → 51.6 MiB. This small test cannot establish beyond-RAM bounds.
- Workers independently check every input block in a separate pass. Standard Python readers check every output byte, expected chunk file and supported layout before accepting a case. The main CSV combines the original sweep with full reruns of BitMiracle and libtiff after disabling virtual strip chopping on reads and the raw/Zstd managed store comparison after adding the small-buffer control. The subsequent controlled sweep pairs both FileStream configurations and both Rust sync policies.
- `python` is the standard Python reader/writer. `zarrs` is the strict Python Rust pipeline. `rust` is the standalone Rust library path. `buffered` bypasses the Zarr store for complete nonempty chunks using the same codec and ordinary file writes. `net` uses the client assemblies. `net-small` is the diagnostic local store with FileStream buffering disabled. `libtiff` includes the Python host and a C call per page.

## Main measurements

The following 64 validated cases include two depths and two Zarr block sizes. Use the [summary script](storage/summarize.py) on the other CSVs for the detailed controls and their first-call timings.

### TIFF 16x256x256 with 1x256x256 blocks

| Codec | Worker | Read ms | Write ms | Copy ms | Copy MiB/s | RSS MiB | Managed MiB/copy |
|---|---|---:|---:|---:|---:|---:|---:|
| deflate | `libtiff` | 12.33 / 7.57 | 96.84 / 51.53 | 57.44 / 56.78 | 35.2 | 42.0 | — |
| deflate | `net` | 82.81 / 29.54 | 131.99 / 113.36 | 146.00 / 141.43 | 14.1 | 56.4 | 20.15 |
| deflate | `python` | 209.22 / 8.15 | 23.63 / 85.74 | 37.80 / 37.08 | 53.9 | 115.5 | — |
| deflate | `rust` | 15.09 / 9.22 | 46.51 / 40.73 | 50.35 / 50.56 | 39.6 | 3.8 | — |
| raw | `libtiff` | 79.06 / 0.96 | 3.80 / 3.36 | 3.04 / 4.86 | 411.9 | 41.8 | — |
| raw | `net` | 44.84 / 3.63 | 17.95 / 10.46 | 47.46 / 13.68 | 146.2 | 55.8 | 10.21 |
| raw | `python` | 222.94 / 2.52 | 4.19 / 4.82 | 7.67 / 7.75 | 258.0 | 115.1 | — |
| raw | `rust` | 35.57 / 0.36 | 1.78 / 2.13 | 2.73 / 3.05 | 656.0 | 3.0 | — |

### TIFF 64x256x256 with 1x256x256 blocks

| Codec | Worker | Read ms | Write ms | Copy ms | Copy MiB/s | RSS MiB | Managed MiB/copy |
|---|---|---:|---:|---:|---:|---:|---:|
| deflate | `libtiff` | 49.80 / 28.25 | 201.52 / 200.88 | 241.73 / 226.39 | 35.3 | 41.7 | — |
| deflate | `net` | 180.41 / 110.40 | 465.70 / 446.84 | 408.54 / 409.66 | 19.5 | 57.4 | 80.61 |
| deflate | `python` | 242.65 / 32.97 | 93.37 / 96.97 | 136.27 / 138.97 | 57.6 | 114.6 | — |
| deflate | `rust` | 49.01 / 39.03 | 162.50 / 161.60 | 199.62 / 203.40 | 39.3 | 3.5 | — |
| raw | `libtiff` | 98.40 / 3.10 | 11.69 / 14.77 | 15.99 / 20.17 | 396.7 | 41.6 | — |
| raw | `net` | 137.62 / 13.72 | 38.39 / 32.68 | 55.00 / 47.40 | 168.8 | 56.0 | 40.83 |
| raw | `python` | 298.83 / 10.61 | 18.83 / 16.00 | 28.14 / 27.94 | 286.3 | 114.6 | — |
| raw | `rust` | 143.54 / 1.60 | 7.22 / 9.93 | 13.27 / 15.42 | 518.8 | 3.0 | — |

### ZARR 16x256x256 with 4x64x64 blocks

| Codec | Worker | Read ms | Write ms | Copy ms | Copy MiB/s | RSS MiB | Managed MiB/copy |
|---|---|---:|---:|---:|---:|---:|---:|
| lz4 | `buffered` | 100.76 / 2.52 | 7.60 / 15.19 | 19.77 / 14.91 | 134.1 | 5.0 | — |
| lz4 | `python` | 163.56 / 33.84 | 87.78 / 84.04 | 121.08 / 119.90 | 16.7 | 64.6 | — |
| lz4 | `rust` | 98.51 / 2.39 | 527.76 / 491.21 | 380.01 / 346.11 | 5.8 | 5.0 | — |
| lz4 | `zarrs` | 157.40 / 15.47 | 25.17 / 33.18 | 48.14 / 50.60 | 39.5 | 66.1 | — |
| raw | `buffered` | 98.21 / 1.27 | 6.94 / 11.24 | 12.23 / 13.18 | 151.8 | 4.8 | — |
| raw | `net` | 156.87 / 9.66 | 26.02 / 29.10 | 48.32 / 49.25 | 40.6 | 51.3 | 128.34 |
| raw | `net-small` | 140.63 / 1.82 | 11.41 / 13.93 | 17.28 / 16.86 | 118.6 | 52.2 | 0.20 |
| raw | `python` | 135.28 / 27.77 | 65.04 / 86.59 | 90.11 / 91.84 | 21.8 | 64.6 | — |
| raw | `rust` | 99.23 / 1.21 | 471.81 / 452.45 | 428.27 / 410.61 | 4.9 | 4.9 | — |
| raw | `zarrs` | 121.05 / 13.94 | 23.90 / 28.98 | 45.47 / 43.67 | 45.8 | 65.8 | — |
| zstd | `buffered` | 110.98 / 3.90 | 16.16 / 20.82 | 25.43 / 27.22 | 73.5 | 5.9 | — |
| zstd | `net` | 194.08 / 23.31 | 95.82 / 71.53 | 85.78 / 85.35 | 23.4 | 62.5 | 73.21 |
| zstd | `net-small` | 191.86 / 13.06 | 75.90 / 51.15 | 65.59 / 68.09 | 29.4 | 62.0 | 9.01 |
| zstd | `python` | 166.39 / 40.25 | 105.10 / 102.68 | 132.57 / 140.23 | 14.3 | 65.3 | — |
| zstd | `rust` | 118.25 / 3.71 | 365.73 / 412.70 | 471.14 / 490.79 | 4.1 | 6.0 | — |
| zstd | `zarrs` | 131.19 / 17.23 | 41.23 / 51.04 | 76.80 / 68.85 | 29.0 | 66.4 | — |

### ZARR 64x256x256 with 4x64x64 blocks

| Codec | Worker | Read ms | Write ms | Copy ms | Copy MiB/s | RSS MiB | Managed MiB/copy |
|---|---|---:|---:|---:|---:|---:|---:|
| lz4 | `buffered` | 444.20 / 11.70 | 29.84 / 36.33 | 48.47 / 39.36 | 203.2 | 5.1 | — |
| lz4 | `python` | 593.54 / 130.91 | 303.48 / 295.54 | 427.58 / 416.10 | 19.2 | 64.8 | — |
| lz4 | `rust` | 407.67 / 10.29 | 1805.07 / 1697.26 | 1440.63 / 1651.65 | 4.8 | 5.2 | — |
| lz4 | `zarrs` | 482.74 / 58.82 | 100.32 / 110.63 | 170.99 / 176.12 | 45.4 | 66.0 | — |
| raw | `buffered` | 402.73 / 5.10 | 26.46 / 28.10 | 39.67 / 37.75 | 211.9 | 4.9 | — |
| raw | `net` | 491.80 / 37.01 | 100.61 / 116.21 | 204.47 / 217.16 | 36.8 | 51.6 | 513.85 |
| raw | `net-small` | 475.28 / 8.32 | 36.38 / 36.98 | 46.03 / 47.95 | 166.8 | 56.4 | 0.76 |
| raw | `python` | 646.36 / 99.13 | 268.22 / 287.53 | 356.03 / 405.75 | 19.7 | 64.7 | — |
| raw | `rust` | 403.99 / 5.79 | 2206.92 / 1682.21 | 1940.60 / 2009.57 | 4.0 | 5.0 | — |
| raw | `zarrs` | 656.50 / 62.26 | 103.43 / 97.57 | 161.43 / 185.60 | 43.1 | 65.7 | — |
| zstd | `buffered` | 461.95 / 15.35 | 57.74 / 64.13 | 92.71 / 79.57 | 100.5 | 6.0 | — |
| zstd | `net` | 628.32 / 48.27 | 271.78 / 241.46 | 298.79 / 301.54 | 26.5 | 62.9 | 292.58 |
| zstd | `net-small` | 869.15 / 59.47 | 231.52 / 235.27 | 379.97 / 277.63 | 28.8 | 62.7 | 36.00 |
| zstd | `python` | 642.79 / 134.53 | 380.66 / 350.70 | 486.97 / 485.12 | 16.5 | 65.4 | — |
| zstd | `rust` | 473.76 / 15.48 | 1646.83 / 1591.39 | 1671.64 / 1687.67 | 4.7 | 6.1 | — |
| zstd | `zarrs` | 618.22 / 61.69 | 145.57 / 159.73 | 239.55 / 239.90 | 33.3 | 66.6 | — |

### ZARR 64x256x256 with 8x128x128 blocks

| Codec | Worker | Read ms | Write ms | Copy ms | Copy MiB/s | RSS MiB | Managed MiB/copy |
|---|---|---:|---:|---:|---:|---:|---:|
| lz4 | `buffered` | 56.34 / 5.69 | 9.07 / 11.22 | 20.68 / 17.56 | 455.7 | 6.3 | — |
| lz4 | `python` | 82.64 / 21.29 | 46.73 / 49.02 | 72.24 / 69.72 | 114.7 | 65.3 | — |
| lz4 | `rust` | 54.67 / 5.88 | 217.41 / 232.61 | 309.35 / 246.21 | 32.5 | 6.4 | — |
| lz4 | `zarrs` | 71.01 / 11.15 | 19.04 / 21.56 | 34.68 / 34.46 | 232.2 | 66.2 | — |
| raw | `buffered` | 53.50 / 1.29 | 5.67 / 9.86 | 14.03 / 11.05 | 724.2 | 5.2 | — |
| raw | `net` | 117.01 / 5.87 | 17.49 / 19.67 | 50.76 / 27.49 | 291.0 | 53.7 | 64.21 |
| raw | `net-small` | 91.02 / 1.38 | 8.16 / 14.71 | 17.92 / 19.69 | 406.2 | 52.0 | 0.11 |
| raw | `python` | 81.32 / 14.88 | 38.14 / 39.04 | 50.57 / 51.07 | 156.7 | 65.2 | — |
| raw | `rust` | 53.00 / 1.36 | 220.14 / 216.29 | 215.75 / 212.81 | 37.6 | 5.5 | — |
| raw | `zarrs` | 65.93 / 7.97 | 15.47 / 18.49 | 26.60 / 26.44 | 302.6 | 66.2 | — |
| zstd | `buffered` | 65.07 / 11.72 | 43.69 / 43.75 | 59.25 / 56.42 | 141.8 | 7.4 | — |
| zstd | `net` | 154.12 / 26.55 | 160.44 / 120.27 | 149.81 / 160.52 | 49.8 | 62.0 | 67.97 |
| zstd | `net-small` | 165.56 / 26.49 | 153.31 / 114.20 | 143.96 / 142.06 | 56.3 | 61.9 | 35.84 |
| zstd | `python` | 93.68 / 28.63 | 99.40 / 97.55 | 129.23 / 128.08 | 62.5 | 65.1 | — |
| zstd | `rust` | 65.93 / 11.65 | 235.90 / 259.75 | 304.13 / 307.90 | 26.0 | 7.5 | — |
| zstd | `zarrs` | 85.95 / 18.21 | 55.69 / 57.73 | 77.76 / 77.72 | 102.9 | 65.8 | — |
