# Local numerical packages for 0.1.0

Build a wheel and NuGet package from one locked release build of
`chunkprocessing-ffi`, with FFT. The first target is macOS arm64.
Use a relocatable install name, ad-hoc sign after editing and check the
architecture, minimum OS, dependencies and exported C names. Use identical
native bytes in both packages. Include MPL-2.0, applicable third-party
notices and a corresponding source archive beside the packages.
No upload, registry authentication, storage binaries or storage dependencies.

## Python

Install `chunkprocessing` with NumPy. Keep the public functions, signatures,
exceptions and ownership guarantees in [the Python contract](python.md).
Ship the module as the package initializer with private `._native`.
Load the adjacent numerical library lazily via its absolute path on first
use. An explicit `CHUNKPROCESSING_LIB` takes precedence even if invalid.
Reject missing, incomplete and ABI-incompatible builds before execution.
The source module still uses the explicit environment path. Never search
the working directory, import a sibling checkout or mutate the environment.
Use a platform wheel tagged py3-none with a Python version floor.
Install no global `_native` or `bindings` module.

## .NET

Use `PackageReference Include="ChunkProcessing" Version="0.1.0"` with
.NET 10. Include the release DLL and XML documentation under lib/net10.0,
and the native library under runtimes/osx-arm64/native. Preserve existing
public types and the assembly identity. Resolve the matching native asset
using the runtime's normal search. An unavailable or wrong ABI must leave
`Native.IsAvailable` false. The package is for local testing on the stated
target only. Do not enable packing on ordinary builds.

## Acceptance

Inspect the archives, compare native bytes, check notices, then install
from local files into fresh environments with the checkout off the import
path. Exercise the same 3 × 5 × 7 impulse example as the README, including
the supplied destination and unchanged source. Check failure before writes,
FFT, framework-dependent build and publish outputs after relocation,
and missing native assets. Compare the installed binaries against the
[consumer baseline](../docs/BASELINE.md) separately, recording any path
overrides or import bridges required by the current clients. Keep their
checkouts read-only. Source tests and installed tests have distinct roles.
