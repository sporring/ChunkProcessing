# Candidate packages

The next release target is **v0.2.0**. The four development wheels use
`0.2.0.dev1`. Cargo, NuGet, the source ZIP and candidate directory use
`0.2.0-dev.1`. The builder derives the Python spelling from Cargo and pins
optional dependencies to the matching package version. Stable version
numbers are identical across registries. Keep local builds isolated
from registry caches. The published release remains `0.1.0`.

The [Candidate packages workflow](../.github/workflows/packages.yml)
prepares downloads for testing. It has no PyPI, NuGet.org or GitHub
Release publication step. The first local checks ran on Apple M1.
Check the workflow result for the **exact revision** before assuming
that all four targets passed. A [separate manual workflow](#manual-publication)
can promote those files after review.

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

All four GitHub Actions workflows are manual. For a release candidate,
open **Actions → Candidate packages → Run workflow** and select `main`.
Run **Rust conformance** separately for the same commit.

From the successful **Candidate packages** run, download **chunkprocessing-<full commit SHA>**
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
| ubuntu-22.04 | linux-x64 | manylinux_2_35_x86_64 |

The Linux wheels target x86-64 with glibc 2.35 or later. This includes
Ubuntu 22.04 and excludes older glibc and musl systems. Each component
starts as a private `linux_x86_64` wheel. [auditwheel](https://github.com/pypa/auditwheel)
checks the ELF dependencies and symbol versions, repairs to the requested
policy and reports the resulting compatibility. The build rejects additional
shared libraries or changes to the native bytes. Investigate such dependencies
and their licensing before accepting them. Never relabel a raw wheel by hand.
The macOS tag describes the native
deployment target. Python and NumPy can require a newer OS. Signatures
on the macOS libraries are ad hoc. Other CPU architectures are untested.

## Install from a local feed

Remove source paths and CHUNKPROCESSING_* library overrides first.
For a Python 3.12 virtual environment with NumPy installed, choose a
numerical-only installation, independent storage module or combination.

```sh
python -m pip install --no-index --find-links "$feed" "chunkprocessing==0.2.0.dev1"
python -m pip install --no-index --find-links "$feed" "chunkprocessing-tiff==0.2.0.dev1"
python -m pip install --no-index --find-links "$feed" "chunkprocessing[tiff,zarr,hdf5]==0.2.0.dev1"
```

A .NET project can reference just the required packages. NuGet resolves
the native asset through the application dependency manifest. For example,
the following gives the application Zarr and computation.

```sh
dotnet add MyApp.csproj package ChunkProcessing.Zarr --version 0.2.0-dev.1 --source "$feed"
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
if [ "$(uname -s)" = Linux ]; then
    build/pack-env/bin/python -m pip install --only-binary=:all: auditwheel==6.8.2 patchelf==0.19.3.0
fi
build/pack-env/bin/python -B distribution/build.py --storage
feed="$PWD/build/packages/0.2.0-dev.1-all"
```

On Windows use Scripts/python.exe under the environment. Without
`--storage` the build needs no TIFF checkout and outputs numerical-only
packages to `build/packages/0.2.0-dev.1`. A local build covers the current host.
The source ZIP contains the corresponding working sources and build scripts.
Keep it with the packages. It is not a pip source distribution. For the
full build, obtain the same external TIFF fork beside the extracted tree.

CI uses `--wheels` on each runner. The assembly job checks each revision
and checksum, copies the native bytes directly from the 16 wheels into
four multi-runtime NuGet packages and includes the source ZIP. Each wheel
and matching NuGet package shares its native library bytes and notices.
Recompiling separately can produce different binary hashes.
The assembly job also runs Twine's strict metadata checks on all 16 wheels.
These tools are build dependencies only.

## Manual publication

The [publication workflow](../.github/workflows/publish.yml) has only
`workflow_dispatch`. A push, tag, release or successful test cannot trigger
it. Each dispatch selects **one** registry. No long-lived upload keys are
needed. There is no automatic GitHub Release.

### Verify without publishing

1. Select the successful **Candidate packages** run for the current main
   commit. Copy its numeric run ID from the URL after `/actions/runs/`.
2. Select **Actions → Manual package publication → Run workflow** on
   `main`. Enter the run ID, select `pypi` or `nuget`, choose the intended
   scope below and **leave `confirm` empty**. Repeat for each planned dispatch.
3. Expect the verify job to list the selected wheels or four NuGet packages and
   report `Publication requested: False`. All publishing jobs must be skipped.
   This path needs read access to the candidate artifact and no registry
   configuration. It does not test registry credentials or reserve names.

The verifier requires a completed successful run of `packages.yml` in
this repository from main at the dispatch SHA. It checks the final artifact,
revision, manifest, complete file set, platform tags and matching native
bytes and notices. If main has advanced, build and test a fresh candidate
for that revision. Old local feeds and intermediate artifacts cannot be
promoted. Publication uses the staged bytes without rebuilding.

### Configure before a live dispatch

Create the four [GitHub environments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments)
below and a fifth named `nuget`. Use the exact same environment names
when configuring the registries.

| PyPI project | GitHub environment |
|---|---|
| `chunkprocessing` | `pypi` |
| `chunkprocessing-tiff` | `pypi-tiff` |
| `chunkprocessing-zarr` | `pypi-zarr` |
| `chunkprocessing-hdf5` | `pypi-hdf5` |

* Limit deployment to main for each environment. Configure required
  reviewers where available and protect changes to the workflow files.
  GitHub does not add reviewers automatically. Without environment protection,
  the typed confirmation is the final human approval.
* Configure [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
  for **each** of the four Python distributions above. Use owner `sporring`,
  repository `ChunkProcessing`, workflow filename `publish.yml` and
  the environment from the table. For new names use
  [pending publishers](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
  PyPI requires a [unique pending configuration](https://github.com/pypi/warehouse/blob/main/warehouse/oidc/models/github.py#L379-L389)
  across owner, repository, workflow and environment. With three pending
  slots, register the core and up to two add-ons now. Keep the remaining
  environment ready. No PyPI username or token is needed.
* Set up [NuGet Trusted Publishing](https://learn.microsoft.com/en-us/nuget/nuget-org/trusted-publishing)
  for the same repository and workflow filename with environment `nuget`.
  Set the GitHub environment variable `NUGET_USER` to the NuGet account's
  profile name. Check ownership or availability of all four package IDs.
* Complete the [release review](RELEASE.md#targets-and-acceptance), including
  consumer checks. Make the matching source ZIP and notices publicly
  available at a durable location. Actions artifacts expire.

### Publish only with release authorization

For the first PyPI release use two **fresh** manual dispatches on the
same main commit with the same candidate run ID. Publish `core` first and
verify that all four core wheels are on PyPI. First use converts its
pending publisher to a regular publisher, freeing a slot. Register the
remaining add-on and check all three storage registrations before
publishing `storage`. This second dispatch excludes the core. Reserve
`all` for later PyPI versions. NuGet always uses `all`.

| Registry | Scope | Upload | Confirmation for 0.1.0 |
|---|---|---|---|
| pypi | core | 4 wheels | `PUBLISH pypi core 0.1.0` |
| pypi | storage | 12 wheels | `PUBLISH pypi storage 0.1.0` |
| nuget | all | 4 packages | `PUBLISH nuget 0.1.0` |

For a complete PyPI release use `PUBLISH pypi VERSION` with the actual
version. A nonempty mismatch fails. Review
the SHA, version, inventory and destination before granting environment
approval. Only publishing jobs can request OIDC tokens. They retrieve the
selected artifact by ID without checking out the repository. Each selected
PyPI project runs one job uploading its own four wheels from the
directory named for its environment. A NuGet dispatch runs one upload job.

Uploads are individual and can partially succeed. Re-running a job cannot
publish again. After any failure inspect the registry and compare uploaded
files with the verified feed before planning recovery. Never overwrite an
existing version or silently skip conflicting files.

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
when reusing a development version. From StackProcessing, run
`python -B scripts/check-chunkprocessing-nuget.py FEED RID APPLICATION.dll`
against each application and its complete deployment. For the full trial
require four verified packages. Run the tests and format round trips after
relocation. The consumer's `docs/CHUNKPROCESSING_NUGET.md` covers the modes.

## qim3d

Require [Python API revision 3 or later](../spec/python.md#selecting-a-numerical-backend)
with `getattr(chunkprocessing, "API_REVISION", 0) >= 3`. ChunkProcessing
checks the numerical library at open time. Replace private loader and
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

### Manual publication preparation

On Apple M1 with the working changes after `497b155`, all four rebuilt
macOS arm64 wheels passed strict Twine checks. The installed package suite
passed, including all three storage formats and NuGet relocation. Eight
packaging tests passed. The four-target layout and registry staging tests
used marker binaries. Linux repair was simulated locally. The real Linux
audit, the full Actions run and registry trust configuration still need
verification. No packages were published.

### Supplemental macOS checks

On 22 December 2026 the Apple M1 host ran x86-64 test executables under
Rosetta using the Rust sources at `497b155`. Rust 1.100.1 cross-compiled
for `x86_64-apple-darwin` with `MACOSX_DEPLOYMENT_TARGET=11.0`. The workspace
passed 210 tests in debug and the same 210 in release. The debug storage
suites passed five TIFF tests (including the separately invoked sparse
large-file test), three Zarr tests and two HDF5 tests. These checks cover
translated Rust executables. Native Intel execution and installation of
the Intel Python and .NET packages remain unverified.

The [preview examples](ANNOUNCEMENT.md) ran separately against the local
arm64 packages with a fresh Python environment and NuGet cache. Both
reported nine bright pixels on each of three planes. The four-target
candidate workflow still requires both hosted macOS jobs at each stage.

### Earlier candidate

Before the manylinux and manual publication changes, on 22 December 2026
on an Apple M1, macOS 26.7.4, Python 3.12.16,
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
