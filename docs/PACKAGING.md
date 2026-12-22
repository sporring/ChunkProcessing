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

Use `ChunkProcessingMode=NuGet` for the package trial. Add exact-version
storage PackageReferences to StackProcessing.Core for enabled formats.
Disable manual native file copies in that mode, including those from lib/.
For a trial without editing the host, point `ChunkProcessingStorageDir`
at an empty directory and inject the references with a scratch MSBuild
targets file via `CustomAfterMicrosoftCommonTargets`. Confirm that all
four native files in the output match the NuGet assets. A successful
test suite alone does not establish that the storage add-ons were loaded.
Keep source and package routes mutually exclusive. Retain the host's default until it
selects a release.

## qim3d

Use the installed numerical adapter and its paired
`chunkprocessing._native` where explicit handles are necessary. Import
the standalone storage modules directly. Omit overrides for bundled
assets. Explicit paths take precedence and invalid overrides fail.
The pre-wheel adapter at 5bb1a48 used a source-tree import bridge. The
updated working tree used for the checks below needed no bridge.
Keep fallback and backend selection in qim3d.

## Verification record

On 22 December 2026 on an Apple M1, macOS 26.7.4, Python 3.12.16,
NumPy 2.5.5 and .NET SDK 10.0.203 the single-host feed passed these checks.

| Check | Result |
|---|---|
| Python | 104 numerical binding tests plus installation, failure and standalone storage checks |
| NuGet | Core, each add-on individually and all together restored, built, published and ran after relocation |
| .NET bindings | 17 F# scripts plus format interoperability |
| TIFF | 15 passed including libtiff, six real examples, a sparse file and managed interchange |
| Zarr | 96 profiles and managed checks |
| HDF5 | 64 reads, 30 writes or patches and two sparse logical 1 PiB cases |
| StackProcessing 51976c8b | 203 passed with the three format references supplied externally and the file-copy directory empty |
| qim3d 5bb1a48 plus in-progress wheel edits | 261 required-native and 388 automatic-dispatch tests passed without an override |
| qim3d storage | 67 passed with explicit paths to the installed format libraries |

The two numerical selections overlap. The storage adapter still requires
explicit library paths at this revision. The
four-RID packaging layout also passed a test with non-executable marker
bytes. Actual Windows, Linux and Intel macOS builds require the workflow.
These local trials do not establish public signing, clean-machine coverage,
cross-platform speed or registry readiness.
