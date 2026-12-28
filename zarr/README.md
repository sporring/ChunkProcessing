# Local Zarr v3 blocks and resident arrays

For the [optional binary packages](../docs/README.md#optional-storage-packages) use Python
`chunkprocessing-zarr` or NuGet `ChunkProcessing.Zarr`. Installed modules
resolve their native library automatically. Source build instructions follow.

This optional workspace adds `chunkprocessing_zarr` to Rust, Python and
.NET. It leaves the numerical library, its build and its ABI independent
of the storage codecs. Use it when the application already knows which
array and storage blocks it needs. Keep lazy Python arrays, Dask graphs,
OME interpretation, scheduling, pooling and dataset creation in the host.

## Build and verify

Use a recent stable Rust compiler, a C/C++ toolchain for the compression
dependencies and .NET 10 for the managed wrapper. The interchange tests
also need NumPy and Python Zarr 3. Run from the repository root.
This example assumes default Cargo output paths and a macOS shell.
Use `libchunkprocessing_zarr.so` on Linux or `chunkprocessing_zarr.dll`
on Windows. Adjust `target` for a custom `CARGO_TARGET_DIR`.

```sh
cargo build --manifest-path zarr/Cargo.toml --release --locked
cargo test --manifest-path zarr/Cargo.toml --release --locked
cargo doc --manifest-path zarr/Cargo.toml --locked --no-deps
dotnet build bindings/dotnet/ChunkProcessing.csproj -c Release --artifacts-path "$PWD/zarr/target/net"
export CHUNKPROCESSING_ZARR_LIB="$PWD/zarr/target/release/libchunkprocessing_zarr.dylib"
export PYTHONPATH="$PWD/bindings/python"
managed="$PWD/zarr/target/net/bin/ChunkProcessing/release"
cp "$CHUNKPROCESSING_ZARR_LIB" "$managed/"
python -B zarr/tests/accept.py "$managed/ChunkProcessing.dll"
```

The manual [storage workflow](../.github/workflows/storage.yml) includes
a separate Zarr job on Windows, Linux and macOS.

Omit the DLL argument for Python-only checks. Python uses NumPy and
ctypes at runtime. Python Zarr creates and independently checks the test
stores. The .NET loader finds the matching native library next to the
assembly. No wheel or NuGet asset is released by these commands.

## One operation in three languages

Copy the first block of a regular UInt16 array at `scan.zarr/0` to an
existing array at `copy.zarr/0` with the same shape, chunks and dtype.
Read-only access is the default in Python and .NET. Reuse the buffer
for subsequent blocks. The handle exposes shape, chunks, native fill, data
type, chunk byte count, direct-path eligibility and original metadata
(parsed JSON in Python).

For the Rust snippet, use the [shared dependency and error setup](../docs/API.md#readers-and-writers).

```rust
use chunkprocessing_zarr::{Access, ZarrArray, DEFAULT_LIMIT};
let a = ZarrArray::open("scan.zarr/0", Access::ReadOnly, DEFAULT_LIMIT)?;
let index = vec![0; a.shape().len()];
let mut block = vec![0; a.chunk_bytes()];
a.read_chunk_into(&index, &mut block)?;
let target = ZarrArray::open("copy.zarr/0", Access::Close, DEFAULT_LIMIT)?;
target.write_chunk(&index, &block)?;
```

```python
import numpy as np
from chunkprocessing_zarr import ZarrArray

with ZarrArray("scan.zarr/0") as a:
    index = (0,) * len(a.shape)
    block = np.empty(a.chunks, dtype=a.dtype)
    a.read_chunk_into(index, block)
with ZarrArray("copy.zarr/0", access="close") as target:
    target.write_chunk(index, block)
```

```csharp
using var a = new ChunkProcessing.ZarrArray("scan.zarr/0");
ulong[] index = new ulong[a.Shape.Length];
byte[] block = new byte[a.ChunkBytes];
a.ReadChunkInto(index, block);
using var target = new ChunkProcessing.ZarrArray("copy.zarr/0", ChunkProcessing.ZarrAccess.Close);
target.WriteChunk(index, block);
```

For a fresh dataset use Python Zarr or the host metadata writer to create
arrays and attributes. All block writes replace a full key including padding. Check dtype, axis order, logical shape and chunk shape
before reusing bytes. Only complete a dataset after all keys succeed.

## Resident arrays in Python and Rust

Build the matching wrapper and native library together. With an existing
input array and independently created output metadata of the same logical
shape and dtype, chunk layouts can differ.

```python
import numpy as np
from chunkprocessing_zarr import ZarrArray

with ZarrArray("scan.zarr/0") as reader:
    pixels = reader.read_into(np.empty(reader.shape, dtype=reader.dtype))
with ZarrArray("copy.zarr/0", access="close") as writer:
    writer.write(pixels, skip_fill=True)
```

In Rust call `reader.read_into(&mut bytes)?` and `writer.write(&bytes, true)?`.
The last argument allows absent keys to remain absent only when every sample
matches the native fill bits. Existing keys are always replaced. The default
Python write stores every key. An I/O error can leave earlier keys written.
Discard a failed read destination and let the host handle incomplete stores.

Whole-array transfers traverse the grid synchronously in Rust. Full packed
blocks borrow the volume directly. Partial or strided blocks share one
`chunk_bytes` buffer per call. Edge writes pad with the metadata fill.
Compressed volume reads also reuse one encoded buffer sized to the
largest file seen so far, up to `2 * chunk_bytes + 1 MiB`. Growth
releases the previous frame first. Raw and missing keys need no new
encoded storage. Each call releases both buffers on return or error.
Budget codec state separately. See the [allocation measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/zarr/REUSE.md).
Check `chunk_bytes` before allocating if a chunk could dwarf a small image.
Use the block API for host-managed workers, cancellation between keys and
out-of-core execution. See [qim3d measurements and guidance](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/zarr/VOLUME.md).

## Memory and durability

* Reads and writes are synchronous. Each block call accepts a full nominal chunk
  in last-axis-fastest native order. On the final block distinguish the
  valid image region from stored padding. An absent key reads as the
  declared fill, including nonzero and complex values.
* Native raw traffic goes directly between the file and the active span.
  Swapped reads reverse individual scalar components in place. Compressed
  reads hold one encoded block and decode directly into the caller buffer.
  The decoder checks output size. Encoders can reserve worst-case encoded
  capacity and one extra conversion block for opposite byte order.
  Keep codec state and the filesystem cache in the job budget.
* zarrs 0.23.15 supplies the metadata, key plan, codecs and validation.
  To avoid a second decoded block the read paths use its existing Zstd and
  C-Blosc dependencies directly. There is no per-key lock cache.
  Each codec runs synchronously with a concurrency target of one.
  zarrs initializes Rayon's global pool when opening the first array.
  The [measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/zarr/README.md) include this overhead.
* `Close` stages a complete sibling file and renames it after closing.
  `SyncAll` (Python `"sync"`) adds a file barrier before rename. Neither
  mode syncs parent directories, reports all delayed close errors or
  provides dataset-level crash recovery. Allow space for both the old
  and staged key. Keep readers and writers coordinated and discard
  incomplete datasets on failure.
* Trusted local arrays only. Use immutable metadata and one owner per
  written key. Start with [the supported profiles and error contract](../spec/operations/zarr.md).
  The wider [interoperability study](../notes/zarr-interop-probe.zip)
  also exercised formats beyond this API.

See the [private ABI](include/zarr.h), [StackProcessing migration notes](../notes/STACKPROCESSING_HANDOVER.md#local-zarr-blocks)
and [pipeline benchmark](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/zarr/README.md).
