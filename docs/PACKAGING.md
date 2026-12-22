# Local numerical packages for 0.1.0

These are **unpublished macOS arm64 candidates**. They contain the same
Rust numerical library with FFT. Python includes the NumPy adapter. NuGet
includes the .NET 10 assembly and XML documentation. The managed storage
types remain in the assembly for compatibility. Neither package includes
TIFF, Zarr or HDF5 binaries.

## Build locally

Use an Apple Silicon Mac with the command line developer tools, Rust,
Python 3.12 and .NET 10 SDK. From the repository root or the extracted
numerical source archive, use a dedicated build environment.

```sh
python3.12 -m venv build/pack-env
build/pack-env/bin/python -m pip install setuptools==84.2.1
build/pack-env/bin/python -B distribution/build.py
feed="$PWD/build/packages/0.1.0"
(cd "$feed" && shasum -a 256 -c SHA256SUMS)
```

The build uses Cargo's lockfile, setuptools for a platform wheel, and
`dotnet pack` with a private staging directory. Normal .NET builds
leave packing disabled. Setuptools is a build tool only. The packaging
step invokes no registry upload. It checks the macOS deployment target,
CPU, dependency paths and native symbols against the header, rewrites
the dylib ID to `@rpath/libchunkprocessing_ffi.dylib` and applies an
ad-hoc signature. The deployment target in the wheel tag describes the
native binary. The interpreter and NumPy can require a newer system.

The feed includes a wheel, a NuGet package, SHA-256 checksums and the
corresponding numerical source ZIP for this working tree. Keep that ZIP
with the binaries. The archive is a buildable snapshot, including local
changes. It is not a pip source distribution. Both binary packages carry
the MPL text and numerical third-party notices.

## Install and test

For Python start with a clean environment and no library overrides.
The following commands use the local wheel. NumPy can also come from a
local wheelhouse.

```sh
python3.12 -m venv build/package-test
py="$PWD/build/package-test/bin/python"
"$py" -m pip install numpy==2.5.5
"$py" -m pip install --no-index "$feed"/chunkprocessing-*.whl
"$py" -I -c 'import chunkprocessing as cp; print(cp.__version__)'
"$py" -I -B distribution/verify.py "$feed"
```

For .NET add the package to an application using the same local feed.

```sh
dotnet add MyApp.csproj package ChunkProcessing --version 0.1.0 --source "$feed"
```

Use a fresh NuGet cache when retesting candidates with the same version.
The verifier uses a temporary feed consumer and cache automatically.
It checks installed Python files against the wheel, compares native bytes
and notices across packages, runs the Python binding suite, restores a
standalone .NET project, tests build and relocated publish output and runs
the F# binding scripts. It also checks missing libraries, a deliberately
wrong ABI and unchanged destination sentinels. The invalid ABI fixture
requires Clang on the verification host. Running the packages themselves
requires no Rust toolchain or C compiler.

## Consumer integration

### StackProcessing

Keep the existing source preparation until the optional native storage
packages are available. For a local trial, supply the restored NuGet
assets to StackProcessing's existing `ChunkProcessingAssembly` and
`ChunkProcessingNative` properties. Relative to the restored package
directory they are `lib/net10.0/ChunkProcessing.dll` and
`runtimes/osx-arm64/native/libchunkprocessing_ffi.dylib`. Alternatively,
place those two files together in a fresh staging directory and point
`ChunkProcessingAssembly` there. Retain the native Zarr library and any
selected TIFF and HDF5 libraries alongside them for the consumer tests.
Keep package and local references mutually exclusive.

### qim3d

Ordinary wheel users import `chunkprocessing` and need no environment
variable. An explicit `CHUNKPROCESSING_LIB` overrides the packaged library
and fails if invalid. The current qim3d branch requires an explicit path
and imports `bindings.python._native`. The wheel keeps the private module
under `chunkprocessing._native`. To test that branch without modifying
it, stage the test-only import bridge and four original shared fixtures
in an isolated directory. The consumer test derives its fixture location
from the adapter's file path.

```sh
trial=$(mktemp -d)
mkdir -p "$trial/bridge" "$trial/tests/fixtures"
cp -R distribution/test/qim3d/bindings "$trial/bridge/"
cp tests/fixtures/array-filters.json tests/fixtures/maximum.json \
   tests/fixtures/threshold-u16.json tests/fixtures/gaussian-singletons.json \
   "$trial/tests/fixtures/"
"$py" -m pip install --no-index --no-deps --target "$trial/site" "$feed"/chunkprocessing-*.whl
export PYTHONPATH="$trial/bridge:$trial/site:$(cd ../qim3d && pwd)"
export CHUNKPROCESSING_LIB="$trial/site/chunkprocessing/libchunkprocessing_ffi.dylib"
```

Run the consumer's focused suites from the scratch directory with its own
test interpreter. The bridge only re-exports the installed module. For
permanent integration qim3d should import the installed adapter directly,
allow its bundled library when no override is set, and make its test
fixture location independent of the installed module. Keep backend
selection and fallback in qim3d.

## Verification record

On 22 December 2026 on an Apple M1, macOS 26.7.4, Python 3.12.16,
NumPy 2.5.5 and .NET SDK 10.0.203, the local checks gave these results.

| Check | Result |
|---|---|
| Installed Python | 104 binding tests passed, including FFT, plus package and failure checks |
| Restored NuGet | Build, relocated publish, maximum, FFT round trip, missing and wrong ABI checks passed |
| F# | 17 binding scripts passed using the packaged assembly and native library |
| StackProcessing `0549865e` | 203 passed with the NuGet binaries and separately built storage libraries |
| Streaming harness | 1,100,000 planes, 229,376 bytes peak rented capacity, 2,200,000 rentals returned |
| qim3d `5bb1a48` | 253 required-native and 388 automatic-dispatch tests passed with the bridge and staged fixtures |

The two qim3d selections overlap. The original run without the four
fixtures failed only the shared-fixture test in each selection.
These are local development-host results. Clean machines without build
tools, public signing, additional platforms, storage packages and
registry distribution remain unverified. No consumer defaults changed.
