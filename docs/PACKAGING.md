# Candidate packages

The [Candidate packages workflow](../.github/workflows/packages.yml)
prepares downloads for testing. It has no PyPI, NuGet.org or GitHub
Release publication step. The first local checks ran on Apple M1.
Check the workflow result for the **exact revision** before assuming
that all four targets passed.

| Component | Python distribution | Import | NuGet package |
|---|---|---|---|
| Numerical and FFT | chunkprocessing | chunkprocessing | ChunkProcessing |
| TIFF and BigTIFF | chunkprocessing-tiff | chunkprocessing_tiff | ChunkProcessing.Tiff |
| Local Zarr v3 | chunkprocessing-zarr | chunkprocessing_zarr | ChunkProcessing.Zarr |
| HDF5 | chunkprocessing-hdf5 | chunkprocessing_hdf5 | ChunkProcessing.Hdf5 |

Each wheel includes its own Rust library and requires Python >=3.12 and
NumPy >=2. Each .NET 10 add-on carries its format library and depends on
the exact numerical package version. Only the base ships the DLL and XML.
The numerical package has no native storage dependency. TIFF uses the
portable Deflate profile. Build the [alternative profile](../tiff/README.md#selecting-a-deflate-build)
from source when needed.

## Download a verified feed

Run **Candidate packages** from Actions or push a relevant source change
to main. In a successful run download **chunkprocessing-<full commit SHA>**
and extract it into a fresh directory. The intermediate wheels and
candidate-feed artifacts are for diagnostics. Only the final download
requires all installation jobs to pass. Retention is set to 30 days.

From a checkout of the expected revision, the following POSIX commands
use an authenticated GitHub CLI. Supply the numeric run ID for a
successful run on that commit. Verify the SHA against your chosen revision
before executing any downloaded binary.

```sh
repo=sporring/ChunkProcessing
sha=$(git rev-parse HEAD)
feed=$(mktemp -d)
gh run download "$RUN_ID" --repo "$repo" --name "chunkprocessing-$sha" --dir "$feed"
GITHUB_SHA="$sha" python3.12 -B distribution/packages.py "$feed"
```

The helper checks REVISION and every SHA256SUMS entry and rejects extra
files. The sums detect corruption and mixing of builds. They are not a
publisher signature. Use a trusted workflow run. The local build writes
`local-working-tree` when GITHUB_SHA is unset.

| Runner | .NET runtime | Wheel platform |
|---|---|---|
| macos-15 | osx-arm64 | macosx_11_0_arm64 |
| macos-15-intel | osx-x64 | macosx_11_0_x86_64 |
| windows-2022 | win-x64 | win_amd64 |
| ubuntu-22.04 | linux-x64 | linux_x86_64 |

The Linux wheel targets the build distribution for local installation.
The tag alone cannot guarantee runtime compatibility on older systems.
There is no manylinux or musl claim. The macOS tag describes the native
deployment target. Python and NumPy can require a newer OS. Signatures
on the macOS libraries are ad hoc. Other CPU architectures are untested.

## Install from a local feed

Remove source paths and CHUNKPROCESSING_* library overrides first.
For a Python 3.12 virtual environment with NumPy installed, choose a
numerical-only installation, independent storage module or combination.

```sh
python -m pip install --no-index --find-links "$feed" "chunkprocessing==0.1.0"
python -m pip install --no-index --find-links "$feed" "chunkprocessing-tiff==0.1.0"
python -m pip install --no-index --find-links "$feed" "chunkprocessing[tiff,zarr,hdf5]==0.1.0"
```

A .NET project can reference just the required packages. NuGet resolves
the native asset through the application dependency manifest. For example,
the following gives the application Zarr and computation.

```sh
dotnet add MyApp.csproj package ChunkProcessing.Zarr --version 0.1.0 --source "$feed"
```

Use a clean Python environment and a fresh NuGet cache when changing builds
of the same version. A read-only local feed may be combined with the
consumer's usual package sources for unrelated dependencies.

## Build locally

Use a native host in the table, Rust, the platform C/C++ toolchain,
Clang, Python 3.12 and .NET 10 SDK. Windows uses MSVC and LLVM. A full
storage build needs the clean [TIFF fork](../tiff/README.md#source-and-build)
next to the repository at `39e1615f2f94d68b27ccc6f69615943907a38ee5`.
No consumer checkout is needed. From the project root run

```sh
python3.12 -m venv build/pack-env
build/pack-env/bin/python -m pip install setuptools==84.2.1
build/pack-env/bin/python -B distribution/build.py --storage
feed="$PWD/build/packages/0.1.0-all"
```

On Windows use Scripts/python.exe under the environment. Without
`--storage` the build needs no TIFF checkout and outputs numerical-only
packages to `build/packages/0.1.0`. A local build covers the current host.
The source ZIP contains the corresponding working sources and build scripts.
Keep it with the packages. It is not a pip source distribution. For the
full build, obtain the same external TIFF fork beside the extracted tree.

CI uses `--wheels` on each runner. The assembly job checks each revision
and checksum, copies the native bytes directly from the 16 wheels into
four multi-runtime NuGet packages and includes the source ZIP. Each wheel
and matching NuGet package shares its native library bytes and notices.
Recompiling separately can produce different binary hashes.

## Test installed packages

Install the four wheels in a clean virtual environment as above. From
the checkout use that environment's Python for the following commands.

```sh
python -m pip install --only-binary=:all: -r distribution/test/requirements.txt
python -m pip check
python -I -B distribution/verify.py "$feed" --storage --combined
```

Omit `--combined` for single-host builds. Omit `--storage` and the
format test requirements for numerical-only builds. Verification needs
the SDK and Clang for the wrong-ABI fixture. Running installed applications
requires neither Rust nor Clang. The verifier checks the installed files,
wrong and missing libraries, caller-owned destinations, F# tests,
transitive package restore, build, relocated publish and independent
format interoperability. The [package contract](../spec/packages.md)
describes the checks.

## StackProcessing

The consumer defaults to source mode. For the complete feed set
`ChunkProcessingMode=NuGet`, `ChunkProcessingStorageMode=NuGet`,
`WithTiff=true` and `WithHdf5=true` throughout restore, build and publish.
Zarr is enabled by default. This mode handles the exact package references
and transitive native deployment. Skip manual file staging. For numerical
NuGet with separately prepared storage use `ChunkProcessingStorageMode=Files`.

Use a fresh NuGet cache and output directories for each candidate, especially
when rebuilding 0.1.0. From StackProcessing, run
`python -B scripts/check-chunkprocessing-nuget.py FEED RID APPLICATION.dll`
against each application and its complete deployment. For the full trial
require four verified packages. Run the tests and format round trips after
relocation. The consumer's `docs/CHUNKPROCESSING_NUGET.md` covers the modes.

## qim3d

Use [Python API revision 1](../spec/python.md#selecting-a-numerical-backend)
in the refreshed wheel. Check `chunkprocessing.API_REVISION` because older
local 0.1.0 candidates lack this interface. Replace private loader and
explicit-handle calls with `backend = chunkprocessing.open_backend(path)`,
then e.g. `backend.maximum_into(src, dst)`. Before computing coordinate
bounds, use `backend.validate_sampling_source(src)`. Keep operation eligibility
and fallback decisions in qim3d. The private adapter remains available for
instrumentation. The current consumer still uses it.

Import the standalone storage modules directly for optional I/O. Test
bundled selection with the override variables unset. Also exercise explicit
paths and invalid overrides. Use a fresh environment and the wheel checksum
from the tested feed.

## Verification record

On 22 December 2026 on an Apple M1, macOS 26.7.4, Python 3.12.16,
NumPy 2.5.5 and .NET SDK 10.0.203 the refreshed single-host feed from
`646c192` plus the Python API revision 1 working changes passed these checks.
The feed records `local-working-tree`. Use its manifest to distinguish
it from earlier 0.1.0 builds.

| Check | Result |
|---|---|
| Python | 109 numerical binding tests plus installation, failure and standalone storage checks. All 35 existing callable signatures and docstrings matched the previous wheel |
| NuGet | Core, each add-on individually and all together restored, built, published and ran after relocation |
| .NET bindings | 17 F# scripts plus format interoperability |
| TIFF | 15 passed including libtiff, six real examples, a sparse file and managed interchange |
| Zarr | 96 profiles and managed checks |
| HDF5 | 64 reads, 30 writes or patches and two sparse logical 1 PiB cases |
| StackProcessing 8935b70c with local package updates | 203 passed with both modes set to NuGet. The consumer verifier matched all four packages and deployed binaries |
| qim3d b41e739 | 261 required-native including 8 wheel tests and 388 automatic-dispatch tests passed without an override |
| qim3d storage and translation | 89 passed with explicit paths to the three installed format libraries |

The two numerical selections overlap. The storage adapter still requires
explicit library paths at this revision. The numerical trial uses qim3d's
existing private adapter. Running the binding suite separately through
the public backend passed the same 109 tests.

StackProcessing separately reported 362 solution tests, a relocated
partial-trim application and a 1,100,000-plane stream with 224 KiB peak
rented capacity and all 2,200,000 rentals returned on its earlier trial.
Those are consumer results for earlier artifacts. Rented capacity measures
pooled buffers only.

The four-RID packaging layout also passed a test with non-executable marker
bytes. Actual Windows, Linux and Intel macOS builds require the workflow.
These local trials do not establish public signing, clean-machine coverage,
cross-platform speed or registry readiness.
