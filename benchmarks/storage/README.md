# Optional local storage benchmark

Run from the repository root. Read the [protocol](PROTOCOL.md), [M1 results](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/STORAGE.md) and [Zarr.NET error report](https://github.com/sporring/ChunkProcessing/blob/75ed4717f80c6376bf021c97978085094ee02da0/docs/ZARRNET_BLOSC_REPORT.md). This harness tests storage calls used by the consumers. It does not import either application. The numerical library and its tests are independent of this harness.

## Setup

Use a fresh Python 3.12 environment. The standard readers create fixtures and independently verify every backend. NumPy provides typed test data, imagecodecs supplies TIFF compression, numcodecs supplies Blosc and psutil samples Windows process memory. Install the optional Python zarrs wheel only for the accelerated Python trial.

```sh
python -m pip install --only-binary=:all: -r benchmarks/storage/requirements.txt
python -m pip install --only-binary=:all: -r benchmarks/storage/optional.txt
python -B -m unittest discover -s benchmarks/storage
```

For Rust use a stable toolchain and native C/C++ toolchain for the compression libraries. The self-contained Cargo workspace pins zarrs with filesystem, Blosc and Zstd, and tiff with Deflate. The explicit bytemuck and unsafe_cell_slice dependencies allow a typed caller-owned decode target using zarrs' disjoint view interface. The worker creates exactly one such view per exclusive borrow. The C wrapper requires CMake plus libtiff headers and libraries. It passes a caller-owned NumPy plane to one native call per file. Each worker can be built independently.

### Linux and macOS

Use libtiff-dev on Debian/Ubuntu or Homebrew libtiff on macOS. For the optional managed comparison, point AssemblyDir at an **existing** matching .NET 10 output directory. The project reads the assemblies listed in [Storage.csproj](net/Storage.csproj), including BitMiracle.LibTiff.NET, ZarrNET and its dependencies. Use this isolated local benchmark only. The referenced Zarr.NET project declares GPL-3.0-only. Do not bundle those DLLs with ChunkProcessing.

```sh
out=$(mktemp -d)
cargo build --manifest-path benchmarks/storage/rust/Cargo.toml --release --locked --target-dir "$out/rust"
export CP_RUST="$out/rust/release/cp-storage-bench"
cmake -S benchmarks/storage -B "$out/c" -DCMAKE_BUILD_TYPE=Release
cmake --build "$out/c" --config Release
export CP_LIBTIFF="$out/c/libcp_page.so"
if [ "$(uname)" = Darwin ]; then export CP_LIBTIFF="$out/c/libcp_page.dylib"; fi
assemblies="$PWD/../stackProcessing/benchmarks/StackProcessing.Benchmarks/bin/Release/net10.0"
dotnet build benchmarks/storage/net/Storage.csproj -c Release --artifacts-path "$out/net" -p:AssemblyDir="$assemblies"
export CP_NET="$out/net/bin/Storage/release/Storage.dll"
```

### Windows x64

Use PowerShell 7, MSVC Build Tools and, for the C comparison, vcpkg with VCPKG_ROOT set. Use a short temporary directory. Adjust AssemblyDir for the existing reference binaries.

```powershell
$out = (New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid()))).FullName
cargo build --manifest-path benchmarks/storage/rust/Cargo.toml --release --locked --target-dir "$out/rust"
$env:CP_RUST = "$out/rust/release/cp-storage-bench.exe"
vcpkg install tiff:x64-windows
cmake -S benchmarks/storage -B "$out/c" -A x64 -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
cmake --build "$out/c" --config Release
$env:CP_LIBTIFF = "$out/c/Release/cp_page.dll"
$assemblies = (Resolve-Path ../stackProcessing/benchmarks/StackProcessing.Benchmarks/bin/Release/net10.0).Path
dotnet build benchmarks/storage/net/Storage.csproj -c Release --artifacts-path "$out/net" "-p:AssemblyDir=$assemblies"
$env:CP_NET = "$out/net/bin/Storage/release/Storage.dll"
```

## Run

The default is Rust only with small fixtures. Select only installed workers. The [manual workflow](../../.github/workflows/storage.yml) exercises Rust, Python and libtiff on native runners without access to client binaries. Run .NET checks separately with the matching assemblies. CI timing is unsuitable for performance qualification.

```sh
python -B benchmarks/storage/run.py --out "$out" --trials 1
python -B benchmarks/storage/run.py --out "$out" --profile main --backends python zarrs rust buffered libtiff > "$out/main.csv"
python -B benchmarks/storage/run.py --out "$out" --profile main --format tiff --backends net > "$out/tiff-net.csv"
python -B benchmarks/storage/run.py --out "$out" --profile main --format zarr --codecs raw zstd --backends net-small net > "$out/zarr-net.csv"
python -B benchmarks/storage/run.py --out "$out" --profile stream --codecs raw zstd --backends rust synced buffered net net-large net-small > "$out/stream.csv"
python -B benchmarks/storage/run.py --out "$out" --format zarr --codecs lz4 --backends net --trials 1
```

The last command is a separate interoperability probe. The affected DLL fails validation. Failures are printed on stderr, excluded from CSV and cause a nonzero exit. Use `--reverse` to test order effects. Each backend runs in a fresh process in a temporary subdirectory. A case has a 300-second timeout. Avoid using the output directory for real datasets.

- `python` uses standard Zarr or tifffile. `zarrs` verifies the strict Rust pipeline in Python with no Python fallback. The probe inspects version-specific internal attributes. Recheck them when updating the wheel.
- `rust` uses the ordinary zarrs store or TIFF crate. Zarr-only `buffered` and `synced` share a diagnostic direct writer and differ only by a file sync. Both bypass the general store for fresh full chunks. Neither is a general Zarr writer.
- `net` uses Zarr.NET or BitMiracle. Zarr-only `net-large` and `net-small` replace the local store for the generated fixtures and differ only by FileStream buffer size. Keep both controls out of production. `libtiff` measures the C shim called from Python.
- The CSV records each operation and zero-based trial, elapsed nanoseconds, logical bytes, stored chunk or TIFF file bytes, child peak RSS in bytes and cumulative managed allocation for .NET only. Zarr metadata is excluded from stored sizes. On Unix RSS comes from wait4, on Windows the process peak working set is sampled with psutil. Very short Windows workers may exit before a sample. Treat zero as unavailable.

Use the following commands to repeat the order check and regenerate the first/warmed timing tables. Pass only CSVs with disjoint cases to a single invocation. A one-trial smoke test has no warmed samples.

```sh
python -B benchmarks/storage/run.py --out "$out" --profile stream --backends net-large net-small --codecs raw --reverse > "$out/reverse.csv"
python -B benchmarks/storage/summarize.py "$out/main.csv" "$out/tiff-net.csv" "$out/zarr-net.csv"
python -B benchmarks/storage/summarize.py "$out/stream.csv"
python -B benchmarks/storage/summarize.py "$out/reverse.csv"
```
