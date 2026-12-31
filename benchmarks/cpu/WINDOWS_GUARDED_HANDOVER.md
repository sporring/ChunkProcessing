# Windows request for guarded axis, Gaussian and Sobel kernels

On the Ryzen 7 4800HS, validate the guarded implementations in commit
`44f5c6d` against their pre-change baseline. The Intel Mac measured
large improvements in Y/Z axis passes, Gaussian filtering, 3D Sobel and
selected typed fixed convolutions. See the [Intel results](INTEL_GUARDED_HANDOVER.md).
The M1 comparison found an approximately 5% slowdown for one 3D Sobel
case, while the other measured cases were close to parity. See the
[M1 record](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/m1-guarded-44f5c6d/README.md).

Start from the latest pulled commit. Record the revision, source changes,
Rust version, CPU features, power settings and commands. Use AC, one
worker and release builds. Treat neighbouring repositories as read-only.
Keep earlier results.

Run the [guarded comparison](intel_guarded/README.md) with a fresh target
directory. The driver was written for macOS and requires a Windows
adaptation. Preserve its baseline revision, matched buffers, balanced
orders, first calls, warm-ups, numerical oracles and allocation checks.
Use MSVC assembly tools for the linked code. Check the shipping,
guarded and dispatch-disabled paths independently.

Prioritize the 512² Y-axis and Gaussian cases, the 9×64×129 3D Sobel,
typed UInt16, Int32 and Float64 convolution and the short-X and Float32
fixed controls. Check tiny and odd widths, split owners, physical
boundaries, integer rounding and exact workspace. Report per-launch
times, paired ratios, full output checks, allocation counts and scratch.
Investigate any repeatable regression before recommending the changes.

Write reproducible scripts, raw observations, build metadata, assembly
evidence and a concise handover under `benchmarks/`. Do not modify the
production kernels unless a specific correction is needed and supported
by the evidence. Do not commit, push or publish unless explicitly asked.
