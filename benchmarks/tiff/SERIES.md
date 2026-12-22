# Publishing a TIFF directory once

[StackProcessing driver](series.fsx) · [Raw measurements](series-m1.csv) ·
[F# directory owner](../../reference/stackprocessing/TiffSeries.fs) ·
[File publication investigation](RAW_COPY.md)

For a new series of 64 uncompressed UInt16 files, the host can create a
private sibling directory, write each page with `TiffWriter.CreateDirect`,
then publish the directory once. The existing `new TiffWriter` stages and
publishes each file individually. Both refuse existing files.

## Apple M1, macOS arm64, 22 December 2026

Milliseconds per **complete copy**, with 64 files of each size. Each
pair gives the first measured run and median of ten further runs. The
first file-mode run also pays shared initialization costs. Compare warm
medians. Throughput counts logical image bytes once.

| XY | Series | Per file (ms) | Directory (ms) | Gain | Directory MiB/s | Peak live pooled bytes |
|---|---:|---:|---:|---:|---:|---:|
| 256² | 8 MiB | 151.14 / 44.73 | 33.45 / 22.69 | 1.97× | 353 | 131,072 |
| 512² | 32 MiB | 139.93 / 52.34 | 39.84 / 30.01 | 1.74× | 1,066 | 524,288 |
| 1024² | 128 MiB | 358.44 / 91.48 | 82.81 / 75.37 | 1.21× | 1,698 | 2,097,152 |

Both modes peaked at one live pooled chunk. At 512² the warm median of
cumulative managed allocations rose from 339,368 to 343,032 bytes per
series. Pool counts exclude native metadata, OS cache and two verification
buffers. No extra image buffer is used to publish the directory.

Each run constructs the same StackProcessing source with optimizer off,
runs a custom synchronous `Stage.mapi` on its reader, scheduler and pooled
chunks, writes the active bytes and releases each chunk in `finally`.
The source is the first 64 sorted files from each StackProcessing fixture.
Each run includes creating a fresh directory, reading input, writing and
finishing each page, checking the completed count and, in directory mode,
exclusive rename. Timing excludes full input/output rereads, byte-for-byte
comparison and cleanup. The probe checked all 66 copies and balanced pool
counts. Runs alternate order, with no cache purge or forced durability sync.
The benchmark uses a host-side output stage. The checkout's production
StackIO stages remain unchanged. The earlier BitMiracle measurements used
a separate executable and run schedule.

## Reproduce

From the repository root, use the [TIFF prerequisites](../../tiff/README.md)
and an existing release TiffPathBench assembly set. The host binaries
used here are the same as in the [earlier experiment](RAW_COPY.md#method-and-limitations).
The managed and native ChunkProcessing binaries are rebuilt. Rust 1.100.1,
.NET SDK 10.0.203 and the portable TIFF build were used on local storage.

```sh
set -e
work=$(mktemp -d)
host=../stackProcessing/tmp/fft/bin/TiffPathBench/release
mkdir "$work/host"
cp "$host"/*.dll "$work/host/"
dotnet build bindings/dotnet/ChunkProcessing.csproj -c Release --artifacts-path "$work/net"
cp "$work/net/bin/ChunkProcessing/release/ChunkProcessing.dll" "$work/host/"
cargo build --release --locked -p chunkprocessing-ffi --target-dir "$work/core"
cargo build --release --locked --manifest-path tiff/Cargo.toml --target-dir "$work/tiff"
cp "$work/core/release/libchunkprocessing_ffi.dylib" "$work/host/"
cp "$work/tiff/release/libchunkprocessing_tiff.dylib" "$work/host/"
export STACKPROCESSING_TIFF=chunkprocessing DOTNET_TieredCompilation=0
for side in 256 512 1024; do
    depth=$side
    if [ "$side" = 512 ]; then depth=64; fi
    input="../stackProcessing/tmp/benchmarks/input/UInt16_${side}x${side}x${depth}"
    mkdir "$work/$side"
    for src in "$input"/slice_000[0-5][0-9].tiff "$input"/slice_0006[0-3].tiff; do
        ln -s "$PWD/$src" "$work/$side/"
    done
    dotnet fsi --lib:"$work/host" --exec benchmarks/tiff/series.fsx "$work/$side" > "$work/$side.csv"
done
```

Run [the separate publication tests](../../tiff/tests/series.fsx) for
failure, cancellation, parallel writers and competing publishers.
Recheck filesystem support and timings on each deployment platform.
