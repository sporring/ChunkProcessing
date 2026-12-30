# Consumer checks for the v0.2.0 development sources

Copy the relevant section into a session rooted in the consumer repository.

## qim3d

Please verify qim3d against the **current working tree** of
`../ChunkProcessing`, including uncommitted changes. Read its
`spec/bindings.md` and `docs/API.md` under “Whole volumes and Z windows”.
Use qim3d's `scripts.run_chunkprocessing` and the procedure in
`docs/CHUNKPROCESSING_WHEEL.md`. Record the source revision, dirty state,
imported module and actual native library path. The development wheel is
`0.2.0.dev1`. Record a digest of the loaded binary.

Replace the exact revision-1 and `PackedMask` checks with
`getattr(package, "API_REVISION", 0) >= 5`. Call `package.open_backend()`
once to validate the native library. Keep original mode independent,
let auto fall back on unavailable or incompatible builds and surface the
cause in require mode. Exercise a revision-1 package, a stale override,
a missing required export and a compatible backend. Do not retry failed
computations. No private ABI checks or symbol discovery belong in qim3d.
For asymmetric kernels use `convolve_into` for p − d and `correlate_into`
for p + d. Both accumulate in Float32 on 8- and 16-bit integer images.
Check the tie case 5 × 0.1f32, which now gives zero for both.
Revision 5 defaults configurable filters to zero exterior. Translate
the actual qim3d boundary into each call. Specify `boundary="reflect"`
for reflected filters and `boundary="nearest"` for nearest-extended
gradient and Hessian analysis. Check faces and corners explicitly.
Verify that `derivative_into` and `gradient3_into` now give +1 along
a rising unit ramp. The sign of odd centered differences changed with
ABI 3. Rebuild the wrapper and native library together.

From the qim3d root, start with the numerical suites below and repeat
with `QIM3D_BACKEND=auto`. The runner builds into qim3d's own target directory.

```sh
QIM3D_BACKEND=require uv run --locked --no-default-groups --group test python -m scripts.run_chunkprocessing -- -m pytest tests/filters tests/morphology tests/operations tests/processing/test_translation.py tests/processing/test_chunkprocessing_analysis.py tests/processing/test_structure_tensor.py tests/processing/test_local_thickness.py tests/segmentation/test_segmentation.py
```

Keep qim3d's public `mode` parameter. Pass `boundary=` on ChunkProcessing
filter and sampling calls. Translate SciPy's `wrap` filter rule to
`periodic`, including per-axis sequences. Keep `mode=` for resize
interpolation and `directional="wrap"` for Sobel arithmetic.
Check that matching integer smoothing still truncates after each pass and
that changing the boundary mode preserves support and pass order.
Run the FFT-backed translation checks on odd and even shapes. The Rust
transform renaming leaves Python's complex64 layout and normalization unchanged.
Compare against the previous test selections in `docs/CHUNKPROCESSING_WHEEL.md`
and explain changes in coverage. Do not update pins to an uncommitted tree.

Complete images use the short names and explicit windows use `apply_windowed` or `*_windowed_into`.
Python still uses module functions or the same calls on an open backend.
In `qim3d/filters/_chunkprocessing.py`, keep the public `full` argument
and ascending eigenpairs. ChunkProcessing returns descending eigenvalues
and defaults to the largest direction. Preserve the existing allocations
and pass reversed views of the leading eigenpair axis to the plan.

```python
plan = binding.tensor_plan(a.dtype, sigma, rho,
                           vectors="full" if full else "smallest", method=method)
values = np.empty((3, *a.shape), dtype=a.dtype)
vectors = np.empty((3, *values.shape) if full else values.shape, dtype=a.dtype)
value_dst = values[::-1]
vector_dst = vectors[::-1] if full else vectors
val, vec = plan.apply_into(a, value_dst, vector_dst)
if val is not value_dst or vec is not vector_dst:
    raise RuntimeError("ChunkProcessing returned unexpected tensor destinations")
return values, vectors
```

Check both output shapes and verify the direction for a fiber. Do not
reverse XYZ or any spatial axis. Update test doubles to accept `vectors=`.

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
3. Exercise a seven-vote cross median and a 33-vote ball, including a
   singleton axis, borders, the five modes and poisoned destinations.
   Check sparse median and flat and non-flat compound morphology on both
   sides of the 128-entry metadata cutoff. Keep this separate from cubic
   median benchmarks. Look for an extra allocation or a slowdown on the
   seven-vote case. Check the packed paths separately, including tail bits.
4. Run the existing required-native and automatic suites, including
   filter, morphology, translation, structure tensor and labeling coverage.
   Compare complete outputs and check for added copies. If timing threshold,
   distinguish small arrays from resident volumes and record warm-up.

Report failures, skips, API gaps and any necessary adapter changes.
Make only fixes justified by a reproducible integration failure.
Keep changes confined to qim3d, preserve unrelated work and leave
neighboring repositories read-only. Do not commit, push or publish.

## StackProcessing

Please verify StackProcessing against the **current working tree** of
`../ChunkProcessing`, including uncommitted changes. Read its
`spec/bindings.md`, `notes/STACKPROCESSING_HANDOVER.md` and the paired
operations in `docs/API.md`. Use source mode with a matching Release
assembly and native library. Record the source revision, dirty state
and actual loaded paths. The public 0.1.0 NuGet package lacks the
development additions. Record a digest of the native binary. Rebuild both
halves at `0.2.0-dev.1`. Check `Native.ApiRevision >= 5u` and
`Native.IsAvailable`. Verify that a stale native library fails selection
with an informative `Native.UnavailableReason`. Use StackProcessing's source preparation procedure
in `docs/CHUNKPROCESSING_NUGET.md` and keep all outputs in StackProcessing.

```sh
export ChunkProcessingMode=Source DOTNET_TieredCompilation=0
dotnet msbuild scripts/ChunkProcessing.proj -p:WithTiff=true -p:WithHdf5=true
dotnet build StackProcessing.sln -c Release
dotnet test StackProcessing.sln -c Release --no-build
```

The Rust module reorganization leaves the .NET entry points unchanged.
Verify the rebuilt pair through the existing calls for RGB split and join,
XYZ projection and magnitude, prepared histogram replay, and XY plus Z FFT
round trips on independent planes. Check real-imaginary order and inverse
normalization. Keep the existing .NET `FftPlan` calls.

Rust uses short names for complete views and `apply_windowed` or
`*_windowed_into` for explicit windows. The .NET methods retain
`Native.*Into`, `Native.*WindowInto` and the dedicated plane calls.
No managed rename is required. Rebuild against ABI 3. Verify that
`DerivativeInto` and `GradientPlaneInto` give +1 on a rising unit ramp.
For axis convolution use [0.5, 0, −0.5] to match that first derivative.
Audit odd orders 1, 3 and 5 for compensating signs. Preserve scheduling, pooling, memory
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
   Select `Boundary.Reflect` on both calls. The default is now zero.
   Keep the existing XYZ axis passes where rounding or boundaries differ.
3. Query `Native.WindowWorkspaceBytes` for descriptor workspace. Keep
   numerical scratch separate. Verify missing coverage and overlap fail
   before writes, and check cleanup after errors and early disposal.
   Whole-domain labeling still needs all owners. Retain the existing
   streaming scan, merge and replay schedule.
4. Recheck byte and packed erosion, opening and closing against independent
   directional votes. Erosion reflects the offsets and reverses the passes.
   Use `Native.BinaryPlan` or `BinaryPlanXY` in the order returned and
   query each pass's `InputRange`. At radius one the positive Z erosion
   pass needs z−1 and z. Test seam impulses, physical ends and widths
   63/64/65. Keep the 2D and depth-one 3D cases distinct.
5. Check `Native.OtsuThreshold` and `Native.MomentsThreshold` with explicit
   keys [0,2,10] and counts [3,0,3]. Both should give 5. Exercise prepared
   histogram replay across uneven chunks and FFT across disjoint planes.
   Check `Cross3Into` against the Float64 vectorCross3D loop, including
   cancellation. Compare pooled stretch and cast with `StretchInto` for
   [safe fusion pairs](STACKPROCESSING_HANDOVER.md#when-to-fuse-intensitystretch-and-cast).
   Verify UInt32 convolution through the existing window calls separately.
6. Run existing source and strict-native tests. Report full output
   equivalence, native call counts, peak rented bytes, outstanding rentals
   and managed allocations. For timings use Release with tiered compilation
   disabled, separate warm-up and compare the same worker count.

Identify useful adoption opportunities separately from required fixes.
Make only fixes justified by a reproducible integration failure.
Keep changes confined to StackProcessing, preserve unrelated work and
leave neighboring repositories read-only. Do not commit, push or publish.
