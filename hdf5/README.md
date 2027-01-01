# HDF5 dataset regions

For the [optional binary packages](../docs/README.md#optional-storage-packages) use Python
`chunkprocessing-hdf5` or NuGet `ChunkProcessing.Hdf5`. Installed modules
resolve their native library automatically. Source build instructions follow.

An optional standalone Rust workspace with .NET and Python bindings.
The native library uses `rust-hdf5` 0.8.7 without a libhdf5 runtime.
Use one dataset handle for repeated reads or for building a new file.
Pass the logical origin and a packed buffer. The last axis varies fastest.
Region coordinates follow dataset axes and may cross storage chunks.

## Build and verification

Run from the root with a current Rust toolchain. The following macOS
example assumes default Cargo target paths. Use `libchunkprocessing_hdf5.so`
on Linux and `chunkprocessing_hdf5.dll` on Windows. Set paths accordingly
when using a custom `CARGO_TARGET_DIR`.

```sh
cargo build --manifest-path hdf5/Cargo.toml --release --locked
cargo test --manifest-path hdf5/Cargo.toml --release --locked
cargo doc --manifest-path hdf5/Cargo.toml --locked --no-deps
dotnet build bindings/dotnet/ChunkProcessing.csproj -c Release --artifacts-path "$PWD/hdf5/target/net"
managed="$PWD/hdf5/target/net/bin/ChunkProcessing/release"
export PYTHONPATH="$PWD/bindings/python"
export CHUNKPROCESSING_HDF5_LIB="$PWD/hdf5/target/release/libchunkprocessing_hdf5.dylib"
cp "$CHUNKPROCESSING_HDF5_LIB" "$managed/"
python -B hdf5/tests/accept.py "$managed/ChunkProcessing.dll"
```

For the independent checks use Python 3.12 with NumPy 2.5.5, h5py
3.16.0 and hdf5plugin 7.1.0. Omit the DLL argument for Python-only
verification. Production Python requires NumPy and ctypes. The .NET 10
wrapper loads the matching native library through the package runtime assets.
The [manual workflow](../.github/workflows/storage.yml) includes Windows,
Linux and macOS. Version 0.2.0 is available as
[`chunkprocessing-hdf5`](https://pypi.org/project/chunkprocessing-hdf5/)
and [`ChunkProcessing.Hdf5`](https://www.nuget.org/packages/ChunkProcessing.Hdf5/).

## One operation in three languages

Read 8×128×128 UInt16 values starting at (32,0,0) from an existing file
and save the crop. Each example requires a fresh output path.
Reuse the buffer for subsequent reads. Inspect the dataset type and
dimensions before processing an unfamiliar input.

For the Rust snippet, use the [shared dependency and error setup](../docs/API.md#readers-and-writers).

```rust
use chunkprocessing_hdf5::{Options, Reader, Writer, DEFAULT_LIMIT};
let reader = Reader::open("scan.h5", "/entry/data", DEFAULT_LIMIT)?;
let mut region = vec![0u16; 8 * 128 * 128];
let count = [8, 128, 128];
reader.read_into(&[32, 0, 0], &count, &mut region)?;
let options = Options { deflate: 4, shuffle: true, ..Options::default() };
let mut writer = Writer::create::<u16>(
    "crop.h5", "/entry/data", &count, &[4, 128, 128], options,
)?;
writer.write(&[0, 0, 0], &count, &region)?;
writer.finish()?;
```

```python
import numpy as np
from chunkprocessing_hdf5 import Hdf5Reader, Hdf5Writer

region = np.empty((8, 128, 128), dtype=np.uint16)
with Hdf5Reader("scan.h5", "/entry/data") as reader:
    reader.read_into((32, 0, 0), region)
with Hdf5Writer("crop.h5", "/entry/data", region.shape, region.dtype,
                chunks=(4, 128, 128), shuffle=True, deflate=4) as writer:
    writer.write((0, 0, 0), region)
```

```csharp
using var reader = new ChunkProcessing.Hdf5Reader("scan.h5", "/entry/data");
ushort[] region = new ushort[8 * 128 * 128];
ulong[] count = [8, 128, 128];
reader.ReadInto<ushort>([32, 0, 0], count, region);
using var writer = ChunkProcessing.Hdf5Writer.Create<ushort>(
    "crop.h5", "/entry/data", count, [4, 128, 128], new(4, true));
writer.Write<ushort>([0, 0, 0], count, region);
writer.Finish();
```

Create one dataset, contiguous or chunked. For contiguous storage omit
chunks in Python and .NET or pass `&[]` in Rust. Deflate and shuffle
require chunks. Deflate level zero disables compression. Write disjoint or
overlapping regions in any order. Unwritten values are zero. Finishing
closes the staged file and creates a hard link to the new target.
Use a trusted writable local directory with hard-link support. Concurrent
creation cannot replace an existing target. Dropping or disposing an
unfinished writer discards the stage best effort. A Python context manager
finishes on success and aborts on exception. Optional sync covers the
file only. The host owns cleanup after process crashes.

## Scope and working memory

Read standard full-width real integer and floating types in either byte
order, ranks 1–5. Decode supported compressed datasets on demand, including
the tested Bitshuffle-LZ4, Blosc-LZ4 and Zstandard profiles. Use a matching
native typed span, or a NumPy-owned aligned contiguous array or bounded
view. The adapters never coerce or allocate a replacement pixel array.
Retain h5py or another host route for metadata, compound types, virtual
datasets, arbitrary filters, external links, concurrent writers, existing
file mutation and NeXus interpretation.

The 64 MiB decoded chunk limit is configurable per handle. A region can
be larger than one storage chunk. Budget caller buffers and codec scratch
separately. The pinned implementation defines a 1 MiB reader chunk cache,
an 8 MiB writer chunk cache and up to 16 MiB of free blocks per thread.
Evictions, indices, metadata and partial chunks can add memory. Align
writes with storage chunks when practical. Keep one owner per writer.
No internal parallel codec feature is enabled. No process-wide RSS bound
or hostile-file safety guarantee is implied.

[Specification](../spec/operations/hdf5.md) · [Private ABI](include/hdf5.h) ·
[Timings and memory](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/hdf5/README.md) · [F# example](tests/interop.fsx)
