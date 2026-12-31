# Windows Ryzen request for fixed convolution

Verify the guarded Float32 fixed-convolution change on the Ryzen 7 4800HS.
The Intel Mac measured a 512² Float32 3×3 convolution at 7.03 ms before
the change and 0.27 ms afterward. Before the change the Windows planar
probe measured 5.39 ms. The [Intel study](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-fixed-b6d84e4/README.md)
contains its protocol, assembly and numerical checks.

Start from the latest pulled branch containing commit `e777418`. Record
the exact revision, working-tree state, Rust version, CPU features, power
settings and commands. Use AC power, one worker and a release build.
Treat neighbouring repositories as read-only. Work in ChunkProcessing.

## Measurements

1. Compare the current implementation against the earlier `cbe7f7f`
   baseline using matched, alternating runs. Cover the 512² Float32 3×3
   convolution from the planar probe and representative 3D 3³ and 5³
   kernels. Use identical input buffers, caller-owned destinations and
   workspace. Include warm-ups and multiple fresh processes.
2. Verify complete numerical outputs, including asymmetric kernels and
   physical boundaries. Record allocations and workspace. Inspect the
   generated code to check whether the guarded path uses hardware FMA
   and whether the baseline calls a software routine.
3. Test the dispatch-disabled fallback and confirm that the existing
   short-axis convolution performance is preserved. Keep the numerical
   contract and M1 path unchanged.

The reproduction scripts under [convolution](convolution/) were written
for macOS. Adapt the benchmark driver for Windows where needed, and keep
the adaptations in ChunkProcessing. If time is limited, prioritize the
fixed-convolution checks. Gaussian, Sobel and typed convolution are
separate candidates described in the
[Intel filter findings](INTEL_FILTERS_HANDOVER.md) and
[candidate sweep](INTEL_CANDIDATES_HANDOVER.md).

Save raw results, build metadata, assembly findings and a short handover
under `benchmarks/`. Report medians and ranges, numerical checks,
workspace, allocations and remaining uncertainty. Preserve the existing
results. Do not commit, push or publish unless explicitly requested.
