# Consumer checks for the v0.2.0 development sources

Copy the relevant section into a session rooted in the consumer repository.

## qim3d

Please verify qim3d against the **current working tree** of
`../ChunkProcessing`, including uncommitted changes. Read its
`docs/MIGRATION.md` and `docs/API.md` under “Whole volumes and Z windows”.
Use qim3d's `scripts.run_chunkprocessing` and the procedure in
`docs/CHUNKPROCESSING_WHEEL.md`. Record the source revision, dirty state,
imported module and actual native library path. The development wheel
still says 0.1.0, so version alone cannot identify it.

The latest naming change is Rust-only. Complete images use the short
names and explicit windows use `apply_windowed` or `*_windowed_into`.
Python still uses module functions or the same calls on an open backend.
Keep qim3d on the whole-array path. Preserve public signatures, default
backend, eligibility and fallback rules. No streaming feature is needed.

1. Check for obsolete type-specific calls or private native imports.
   Prefer the public `threshold_into`, `minimum_into`, `maximum_into` and
   `correlate_into` where their contracts match. Keep distinct Gaussian
   and derivative conventions. Verify reflected smoothing with
   `gaussian_zyx_into` where applicable.
2. Check strict thresholding on UInt16 [4, 5, 6] at 5. Expect a NumPy
   Boolean result [False, False, True]. Test empty arrays, thick volumes,
   equality, destination identity, input preservation and overlap rejection.
   Keep explicit packed-mask operations separate from Boolean outputs.
3. Run the existing required-native and automatic suites, including
   filter, morphology, translation, structure tensor and labeling coverage.
   Compare complete outputs and check for added copies. If timing threshold,
   distinguish small arrays from resident volumes and record warm-up.

Report failures, skips, API gaps and any necessary adapter changes.
Keep changes confined to qim3d, preserve unrelated work and leave
neighboring repositories read-only. Do not commit, push or publish.

## StackProcessing

Please verify StackProcessing against the **current working tree** of
`../ChunkProcessing`, including uncommitted changes. Read its
`docs/MIGRATION.md`, `docs/STACKPROCESSING_HANDOVER.md` and the paired
operations in `docs/API.md`. Use source mode with a matching Release
assembly and native library. Record the source revision, dirty state
and actual loaded paths. The public 0.1.0 NuGet package lacks the
development additions.

Rust now uses short names for complete views and `apply_windowed` or
`*_windowed_into` for explicit windows. The .NET methods retain
`Native.*Into`, `Native.*WindowInto` and the dedicated plane calls.
No managed rename is required. Preserve scheduling, pooling, memory
budgeting, halo lifetime and existing numerical choices.

1. Keep `Native.ThresholdInto` for any contiguous active span, including
   thick chunks. Verify inclusive comparison on UInt16 [4, 5, 6] at 5,
   expecting bytes [0, 1, 1]. Check empty spans, guard bytes, oversized
   rentals and the existing explicit packed paths. No per-plane loop is
   needed for a contiguous span.
2. Where several independent owners are already available, compare
   `Native.ThresholdWindowInto`, `MaximumWindowInto` and `ResizeWindowInto`
   against matching whole-image results. Include a singleton, uneven
   thick slabs, nonzero byte offsets, a seam impulse and a short final
   group. Use global Z and active byte lengths. Check reflected
   `GaussianZyxWindowInto` only against matching `GaussianZyxInto`.
   Keep the existing XYZ axis passes where rounding or boundaries differ.
3. Query `Native.WindowWorkspaceBytes` for descriptor workspace. Keep
   numerical scratch separate. Verify missing coverage and overlap fail
   before writes, and check cleanup after errors and early disposal.
   Whole-domain labeling still needs all owners. Retain the existing
   streaming scan, merge and replay schedule.
4. Run existing source and strict-native tests. Report full output
   equivalence, native call counts, peak rented bytes, outstanding rentals
   and managed allocations. For timings use Release with tiered compilation
   disabled, separate warm-up and compare the same worker count.

Identify useful adoption opportunities separately from required fixes.
Keep changes confined to StackProcessing, preserve unrelated work and
leave neighboring repositories read-only. Do not commit, push or publish.
