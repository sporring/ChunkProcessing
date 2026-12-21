# TIFF and BigTIFF source build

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
See [level, size and heap measurements](../benchmarks/tiff/DEFLATE.md).
Both builds reuse an encoder within each Deflate page. Neither retains
the caller's source. Byte-identical compressed files are not guaranteed.

Check the three local paths for `tiff-reader`, `tiff-core` and
`tiff-writer` in the tree. The optional Deflate example directly exercises the existing flate2
dependency through a development-only reference to the same backend.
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

The F# script is launched by [accept.py](tests/accept.py) inside a fresh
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
4.7.2 and .NET 10. The three Rust tests include a forced Classic IFD
overflow and auto BigTIFF with a sparse gap. Both portable and combined
builds passed 14 Python cases including
120 scalar combinations in each direction with tifffile, 12 LibTIFF
transcodes, six real examples, managed interchange in both directions,
cancellation, out-of-order access, guards and the sparse offset case.
Linux, Windows, other architectures, network filesystems and packaged
installations remain unverified.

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

See [qim3d adoption](../docs/TIFF_QIM3D.md),
[StackProcessing adoption](../docs/TIFF_STACKPROCESSING.md),
[measurements](../benchmarks/TIFF.md), [Deflate fork request](../docs/GEOTIFF_RUST_DEFLATE.md) and
[notices](../THIRD_PARTY_NOTICES.md#optional-tiff-workspace).
