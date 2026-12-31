# Publishing ChunkProcessing 0.2.0

This procedure prepares and publishes the **same verified Git commit** to
GitHub, PyPI and NuGet. All publishing is manual. The current 0.2.0 working
tree is a candidate; the published release is 0.1.0 until the steps below
are completed. This guide does not itself run a workflow or publish anything.

## 1. Prepare the source revision

1. Review the working tree, [release history](../RELEASES.md),
   [detailed changes](../CHANGELOG.md), [release review](RELEASE-0.2.0.md)
   and [package contract](../spec/packages.md). Confirm that the remaining
   platform limitations are acceptable and the numerical interfaces and
   storage packages are ready for release.
2. Commit the intended changes, push them and merge the release branch into
   `main` using your normal GitHub process. Check `git status` and record
   the full `main` commit SHA. Do not advance `main` between the candidate
   run and publication: the publication verifier requires that exact SHA.
3. Locally run `cargo test --workspace --locked` and the binding and storage
   checks appropriate to your machine. Check that the neighbouring TIFF
   checkout has the pinned revision in [PACKAGING.md](PACKAGING.md).

## 2. Build and verify all four platforms

1. On GitHub, open **Actions → Rust conformance → Run workflow**, select
   `main` and run it. Check the Linux, macOS and Windows jobs, including
   their Rust, Python and .NET checks. Record the commit SHA.
2. Open **Actions → Candidate packages → Run workflow**, select `main`
   at that same SHA and run it. Check each build and installation job:

   | Runtime | GitHub runner | Native package |
   |---|---|---|
   | macOS Apple Silicon | `macos-15` | `osx-arm64` |
   | macOS Intel | `macos-15-intel` | `osx-x64` |
   | Linux x86-64 | `ubuntu-22.04` | `linux-x64`, manylinux 2.35 |
   | Windows x64 | `windows-2022` | `win-x64` |

   Each runner builds native libraries and wheels. The assemble job creates
   the multi-runtime NuGet packages; each installation job then verifies the
   checksums and exercises the installed numerical and storage packages.
   The final `verified` job uploads `chunkprocessing-<full SHA>` only after
   all installation jobs pass. A queued or unavailable runner is not a pass.
3. Record the candidate run ID and download that **final** artifact, not
   an intermediate `wheels-*` or `candidate-feed` artifact. Check its
   `REVISION` and `SHA256SUMS`. The feed contains 16 wheels, four NuGet
   packages and a source ZIP. Preserve it: Actions artifacts expire.
4. For additional hardware and performance coverage, use the commands in
   [the CPU probe](../benchmarks/cpu/README.md) on the intended machines.
   The package jobs validate their runners; they do not establish performance
   or cover every processor. Consumer projects can also test this exact
   downloaded feed before publication.

## 3. Check trusted publishing

Confirm that the GitHub environments `pypi`, `pypi-tiff`, `pypi-zarr`,
`pypi-hdf5` and `nuget` exist and permit deployment from `main`. For each
existing PyPI project, check its trusted publisher uses owner `sporring`,
repository `ChunkProcessing`, workflow `publish.yml` and the matching
environment. Check the NuGet trusted-publishing policy covers all four
`ChunkProcessing` package IDs, matches the `nuget` environment, and that
the GitHub environment variable `NUGET_USER` is the NuGet profile name.

The three-slot limit encountered for 0.1.0 applied to **pending publishers
for new PyPI projects**, not to future versions of projects that already
exist. Since all four projects were published for 0.1.0, new pending
publishers should not be necessary. Verify the existing project settings;
if any publisher is missing, add it to that existing project. See PyPI's
[pending-publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
and [existing-project](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
documentation and [NuGet trusted publishing](https://learn.microsoft.com/en-us/nuget/nuget-org/trusted-publishing).

## 4. Dry-run publication

Open **Actions → Manual package publication → Run workflow** on `main`.
Enter the successful candidate run ID, select a registry and scope, and leave
`confirm` empty. Run this for `pypi` and `nuget`. The verifier must report
`Publication requested: False` and all publish jobs must be skipped. This
checks the artifact and selection, but does **not** test registry credentials.

For PyPI, use `core` and `storage` for a staged release or `all` to upload
all four projects in one dispatch. NuGet requires `all`. A staged PyPI
release remains useful for checking the core first; it is no longer required
by the pending-publisher limit. Do not publish a scope twice.

## 5. Publish the exact candidate

When ready, start a **new** manual dispatch for each live publication,
using the same `main` commit and candidate run ID. Review the workflow's
selected files and approve any configured environment protection.

| Registry | Scope | Exact confirmation | Upload |
|---|---|---|---|
| PyPI | `core` | `PUBLISH pypi core 0.2.0` | Four core wheels |
| PyPI | `storage` | `PUBLISH pypi storage 0.2.0` | Twelve storage wheels |
| PyPI, alternative | `all` | `PUBLISH pypi 0.2.0` | All 16 wheels |
| NuGet | `all` | `PUBLISH nuget 0.2.0` | Four NuGet packages |

For the staged route, wait for the core job and verify the four 0.2.0 core
wheels on PyPI before dispatching storage. Do not also run `all`. The PyPI
jobs and the NuGet upload can partially succeed. If a job fails, inspect the
registry and compare its files with the verified candidate before deciding
how to recover. Re-running a workflow job is not a publication retry.

## 6. Create the GitHub release and verify installs

In **Releases → Draft a new release**, choose a new `v0.2.0` tag targeting
the tested commit, title it `v0.2.0`, and use [RELEASES.md](../RELEASES.md)
and [CHANGELOG.md](../CHANGELOG.md) for the notes. Attach the source ZIP,
`REVISION` and `SHA256SUMS` from the verified feed; attach the verified wheels
and NuGet packages too if you want the complete feed available from GitHub.
Publish the release only when ready. A GitHub release does not trigger PyPI
or NuGet publishing in this repository.

Check all four projects on PyPI and NuGet for version 0.2.0, expected files,
metadata and ownership. On clean environments, install the numerical package
and selected storage packages from each registry and run representative
Python and .NET operations. Keep the final feed and verification records.
After both registries are verified, update the README installation commands,
the published-version notices in the documentation, `RELEASES.md` and the
change log to identify 0.2.0 as published. Commit those documentation-only
updates separately; they do not change the already verified package bytes.
