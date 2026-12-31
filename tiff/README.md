# TIFF and BigTIFF source build

For the [optional binary packages](../docs/README.md#optional-storage-packages) use Python
`chunkprocessing-tiff` or NuGet `ChunkProcessing.Tiff`. Installed modules
resolve their native library automatically. Source build instructions follow.

This opt-in Cargo workspace builds `chunkprocessing_tiff` as both a Rust
library and a separate dynamic library. The numerical workspace has no
TIFF dependency. The Python and .NET wrappers use exactly the same
[page operations](../spec/operations/tiff.md) and [private ABI](include/tiff.h).
Opening a file indexes its top-level IFD chain. Only an explicit read
decodes pixels.

## Source and build

Use the local `../geotiff-rust` working tree at
`39e1615f2f94d68b27ccc6f69615943907a38ee5`. The version number 0.11.1 alone does not
identify the borrowed reader or the optional codecs. Stop if the revision or source differs
unless deliberately retesting a replacement. Run from the ChunkProcessing root.

```sh
git -C ../geotiff-rust rev-parse HEAD
git -C ../geotiff-rust status --short
cargo tree --locked --manifest-path tiff/Cargo.toml -e features
cargo build --release --locked --manifest-path tiff/Cargo.toml
cargo test --release --locked --manifest-path tiff/Cargo.toml
cargo doc --locked --manifest-path tiff/Cargo.toml --no-deps
```

### Selecting a Deflate build

The portable default uses flate2 and zlib-rs. The optional native
build compiles libdeflate 1.27 with a C compiler and retains the
portable path for ineligible reads. Select at build time. There is
no managed API, file format or runtime dispatch change.

```sh
cargo build --manifest-path tiff/Cargo.toml --release --locked --features libdeflate
cargo test --manifest-path tiff/Cargo.toml --release --locked --features libdeflate
```

For just one direction use `--features tiff-reader/libdeflate` or
`--features tiff-writer/libdeflate`. Preserve the same strip/page caps.
Use distinct target directories to compare the identically named assets.
See [level, size and heap measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/tiff/DEFLATE.md).
Both builds reuse an encoder within each Deflate page. Neither retains
the caller's source. Byte-identical compressed files are not guaranteed.

Check the three local paths for `tiff-reader`, `tiff-core` and
`tiff-writer` in the tree. The separate TIFF benchmark workspace in the Git checkout
contains the Deflate comparison and heap allocation probes.
The local lock fixes registry transitives,
not the contents of path dependencies. Compilation directly calls
`TiffFile::read_image_bytes_into`. There is no allocating registry fallback,
mmap, default Rayon feature or global patch. The manual [storage workflow](../.github/workflows/storage.yml)
checks out the matching fork revision alongside ChunkProcessing and tests
both builds. Ordinary numerical CI remains independent.

| Host | Default release filename under `tiff/target/release` |
| --- | --- |
| macOS | `libchunkprocessing_tiff.dylib` |
| Linux | `libchunkprocessing_tiff.so` |
| Windows | `chunkprocessing_tiff.dll` |

With `CARGO_TARGET_DIR` set use that target directory instead. Load a
trusted matching native build. No TIFF binary is included in PyPI or NuGet.

## One operation in three languages

Copy the first physical page of an existing TIFF to a new uncompressed
file. Use a fresh output path for each example. These examples copy
samples and layout only. Supply description and resolution explicitly
when required.

For the Rust snippet, use the [shared dependency and error setup](../docs/API.md#readers-and-writers).

```rust
use chunkprocessing_tiff::{Limits, Options, Reader, Writer};
use std::path::Path;

let reader = Reader::open(Path::new("scan.tif"), Limits::default())?;
let info = reader.page_info(0)?;
if info.status != 0 {
    return Err("unsupported page or limit exceeded".into());
}
let mut page = vec![0u8; info.layout.byte_len()?];
reader.read_page_into(0, info.layout, &mut page)?;
let mut writer = Writer::create(Path::new("first.tif"), Options::default())?;
writer.write_page(info.layout, &page, "")?;
writer.finish()?;
```

```python
import numpy as np
from chunkprocessing_tiff import TiffReader, TiffWriter

with TiffReader("scan.tif") as reader:
    info = reader.page_info(0)
    if info.status != 0:
        raise ValueError("unsupported page or limit exceeded")
    page = np.empty(info.shape, dtype=info.dtype)
    reader.read_page_into(0, page)
with TiffWriter("first.tif") as writer:
    writer.write_page(page)
```

```csharp
using var reader = new ChunkProcessing.TiffReader("scan.tif");
var info = reader.PageInfo(0);
if (info.Status != 0)
    throw new System.NotSupportedException("Unsupported page or limit exceeded");
byte[] page = new byte[checked((int)info.Bytes)];
reader.ReadPageInto(0, info.Layout, page);
using var writer = new ChunkProcessing.TiffWriter("first.tif");
writer.WritePage(info.Layout, page);
writer.Finish();
```

Reuse the page buffer for subsequent pages with the same layout. Keep
one writer open and finish after the final page. The writer stages a new
file and needs hard-link support to install it without replacing a target.
Finish flushes buffered writes and closes the file, creates the final link
and removes the temporary name. It does not force a durability sync.
This cost applies once per file. See [measurements for a directory of
uncompressed slices](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/tiff/RAW_COPY.md).
A failed page invalidates the writer. Closing an unfinished writer discards
the stage. For whole scalar stacks see the [Python helpers](../notes/TIFF_QIM3D.md).

## Private series output

Keep the constructor above for standalone files. For a **new private
directory** owned by a host job, use Rust `Writer::create_direct(path, options)`,
.NET `TiffWriter.CreateDirect(path, options)` or Python
`TiffWriter(path, direct=True)`. Direct mode creates each new file
exclusively without hard links. Its name is visible before finish.
Only publish the directory after every file is complete. On failure,
including failed creation, cancellation or abort, the host cleans up the
whole private directory after all writers close. Neither mode replaces
files. Pair updated bindings with the matching native library.

See [directory ownership and publication](../notes/TIFF_STACKPROCESSING.md#publish-a-fresh-series-once),
[reference F# implementation](../reference/stackprocessing/TiffSeries.fs)
and [timings](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/tiff/SERIES.md).

## Smoke test and independent verification

Python production calls require NumPy only. For the independent suite
also install tifffile and imagecodecs. The following POSIX commands use
macOS and .NET 10. Substitute the corresponding filename elsewhere.

```sh
export PYTHONPATH="$PWD/bindings/python"
export CHUNKPROCESSING_TIFF_LIB="$PWD/tiff/target/release/libchunkprocessing_tiff.dylib"
dotnet build bindings/dotnet/ChunkProcessing.csproj -c Release --artifacts-path build/tiff-net
assembly="$PWD/build/tiff-net/bin/ChunkProcessing/release"
cp "$CHUNKPROCESSING_TIFF_LIB" "$assembly/"
export CP_TIFF_NET="$assembly/ChunkProcessing.dll"
CP_TIFF_LIBTIFF=1 CP_TIFF_EXAMPLES=../qim3d/qim3d/examples python -B tiff/tests/accept.py -v
```

The F# interchange and series tests are launched by [accept.py](tests/accept.py) inside a fresh
temporary directory. Unset `CP_TIFF_NET`, `CP_TIFF_LIBTIFF` (needs
`tiffcp` on PATH) or `CP_TIFF_EXAMPLES` to explicitly skip that check.
For a filesystem known to support sparse files, also run the following.
The logical lengths exceed 4 GiB. Never copy or archive the sparse files.

```sh
cargo test --release --locked --manifest-path tiff/Cargo.toml -- --include-ignored
CP_TIFF_SPARSE=1 python -B tiff/tests/accept.py -v
```

Verified on macOS arm64, Apple M1, Rust 1.100.1, Python 3.12.16,
NumPy 2.5.5, tifffile 2026.12.12, imagecodecs 2026.11.11, LibTIFF
4.7.2 and .NET 10. The five Rust tests include a forced Classic IFD
overflow and auto BigTIFF with a sparse gap. Both portable and combined
builds passed 15 Python cases including
120 scalar combinations in each direction with tifffile, 12 LibTIFF
transcodes, six real examples, managed interchange in both directions,
cancellation, out-of-order access, guards and the sparse offset case.
See the [installed package results](../notes/PACKAGING.md#verification-record)
for local coverage. Other platforms and network filesystems need independent checks.

## Scope of verification

The current Deflate comparison uses the fork revision in the build
instructions above. The original page adapter measurements used the
following earlier revisions.

| Source | Revision at inspection | Working tree |
| --- | --- | --- |
| ChunkProcessing | `cf0ed66728bdaaa9cfbb18827917c632153835ac` | Clean before this assignment |
| geotiff-rust | `b848415f6ebded13c277c4b4c5800f55c718eb14` | Clean, main ahead one |
| StackProcessing | `735c18dfdd6978f7b4fac2731b76c538ae1f2bb1` | Modified benchmark, results and handover on chunkProcessingBackend |
| qim3d | `f7229f2f9edf2ef10a10603156ce50a060fbf231` | Clean on chunkProcessingBackend |

StackIO.fs uses byte spans and pooled chunks, while the TiffPathBench
fork probe establishes an independent borrowed-read baseline.
qim3d's loading and saving wrappers handle contains filtering, lexical
ordering, virtual stacks and slice naming. The earlier 240-case
`notes/tiff-reader-probe.zip` is separate codec evidence. No reference
library is used as a fallback in either binding.

See [qim3d adoption](../notes/TIFF_QIM3D.md),
[StackProcessing adoption](../notes/TIFF_STACKPROCESSING.md),
[measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/TIFF.md), [Deflate fork request](../notes/GEOTIFF_RUST_DEFLATE.md) and
[notices](../THIRD_PARTY_NOTICES.md#optional-tiff-workspace).
