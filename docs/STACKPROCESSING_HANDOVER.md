# StackProcessing handover — adopt ChunkProcessing numerical and memory defaults

## Hessian, LoG and DoG

The request at StackProcessing `32760545` has an opt-in Float32
[plane implementation](../spec/operations/keypoints.md#hessian-log-and-dog).
Rebuild both libraries. See [F# calls](../bindings/dotnet/keypoints.fsx)
and [verification and timings](../benchmarks/keypoints/README.md#scale-detectors).

1. Plan each positive scale once with `Native.PlanKeypointGaussian(sigma)`.
   Reuse Gaussian X, Y, Z calls. Choose `PlaneBoundary.Replicate` explicitly
   on X and Y and the new Hessian or Laplacian overload. Zero remains
   the default. Retain real Z neighbors across strides. Pad only physical
   source boundaries. Include r+2 planes on each side for Hessian and LoG,
   or max(r)+1 across the blurs needed for a DoG selection.
2. Feed `HessianPlaneInto` outputs xx, xy, xz, yy, yz, zz directly to
   `HessianResponse3Into` with Blob, Tube or Sheet and sigma. Recycle the
   six component planes after scoring. LoG uses `LaplacianPlaneInto`,
   Abs then Multiply by σ² with two reusable planes. Select both with
   `StrictMaximaPlaneInto` on three scores.
3. For DoG share blurs, subtract lower from higher with `ArithmeticInto`.
   Call `StrictScaleExtremaPlaneInto` with lower, current and upper
   triples of already differenced planes. Use an empty outer span only
   at a true scale endpoint. Supply matching consecutive Z indices.
   Consume the returned prefix and signed center values before reuse.
   StackProcessing owns the scale sequence, rolling buffers, global
   coordinates, output order, worker budget and cancellation.
4. Compare the Float32 path with the existing Float64 LoG and DoG path
   before switching defaults. Record near-tie and threshold changes.
   Confirm identical Float32 selections across grouping and worker
   counts, check pool balance on failure and cancellation and measure
   peak live memory as depth grows. These host checks remain open.

## Harris and Förstner

The request at StackProcessing `8761ca98` is implemented as composable
plane calls. Rebuild the managed and native libraries together. See
[the contract](../spec/operations/keypoints.md), [rolling example](../benchmarks/keypoints/Streaming.cs)
and [measurements](../benchmarks/keypoints/README.md).

Studio now uses k = 0.005. Preserve explicit k. For a positive
semidefinite 3D tensor det ≤ trace³/27, so the former 0.04 precludes
positive scores in exact arithmetic. Under intensity scaling by c,
Harris scales by c⁶ and Förstner by c⁴ away from the trace cutoff.
Calibrate thresholds for the input units.

1. Plan once with `Native.PlanTensorKeypoints(sigma, rho)`. Retain
   `SourceRadius` planes on each side, including one each for the
   derivative and peak neighbor. Use real neighbors across strides.
   Supply shared zero source planes only outside the physical Z extent.
2. Feed active Float32 planes into X, Y, Z Gaussian passes at Initial,
   then `GradientPlaneInto` and `OuterProduct3Into`. Use the explicit
   `PlaneBoundary.Replicate` overloads for X, Y and gradient. Feed the
   six products through Integration in the same pass order. Reuse
   `Native.PlaneWorkspaceBytes` for the widest Z table. The rolling
   example rebases complete Z windows for each call. If the host keeps
   global descriptors, use the padded domain consistently.
3. Call `Native.TensorResponse3Into` in xx, xy, xz, yy, yz, zz order.
   Reuse one ring of three scores. Call `Native.StrictMaximaPlaneInto`
   for each emitted center with the original double threshold. Consume
   just the returned prefix before reusing the index buffer. Preserve
   global Z, XY offsets, point order, scale max(σ,ρ), emit groups,
   source metadata and retain/release balance including cancellation.
   Keep pools, worker count and scheduling in StackProcessing.

The central difference signs reverse together relative to StackPoints.
The products agree algebraically. Float32 FMA and fixed accumulation
order may move scores through a near tie or threshold. Use the independent
[tests](../benchmarks/keypoints/Verify.cs) and compare all components,
scores and ordered points before switching dispatch. Include real end
planes, non-dividing strides, multiple workers, failures and cancellation.
Measure managed traffic and peak retained memory separately on the full
host path. The hot-loop measurement excludes input conversion, point
materialization, orchestration, I/O and workspace rental.

## Extended Float32 clamp

The request at StackProcessing `36d54f54` is implemented here. Rebuild
the managed and native libraries together. The new private symbol is
`cp_v1_clamp_extended_f32`. The [contract](../spec/operations/pointwise-bindings.md#extended-float32-clamp)
and [fixtures](../tests/fixtures/clamp-extended.json) cover both APIs.

In StackProcessing, keep the existing double-to-Float32 bound conversion
and pass active spans to `Native.ClampExtendedInto(src, lo, hi, dst)`
from the ordinary unary scheduling path. The same call covers every
bound pair. The strict `ClampInto` still rejects reversed or nonfinite
bounds. No backend probe or per-sample callback is needed.

Propagate NaN from any operand. Otherwise reversed bounds return hi.
Apply lo then hi, including signed-zero ties. This deliberately replaces
platform-dependent exceptional vector and scalar-tail behavior.
Check native dispatch counts, indexed chunks, split tails and pool
balance on success and failure before retiring the production
`mapFloat32Vector` fallback. Keep test-only callbacks and independent
performance baselines. [Local measurements](../benchmarks/clamp/README.md)
cover the .NET call. End-to-end verification belongs in StackProcessing.

## Earlier migration instructions

Work in **StackProcessing**, on the existing `chunkProcessingBackend` branch. Implement and verify the migration below. The reviewed host revision was `92a533c0`. Check the current branch, revisions and working trees first. Preserve concurrent edits. Treat `../ChunkProcessing` and other siblings as read-only. Do not create a branch, commit, push or publish.

**Use the current ChunkProcessing working tree, including uncommitted and untracked files.** Its base commit `0ec7362` alone lacks the changes. Build the matching release Rust library and .NET wrapper into temporary directories using the local release instructions in StackProcessing’s `docs/CHUNKPROCESSING.md`. Keep sibling build products outside their repositories.

## Objective

Adopt ChunkProcessing's arithmetic as the StackProcessing standard for migrated operations. I accept intentional numerical differences from legacy C++ and historical SciPy builds. Preserve public DSL and API semantics, shapes, metadata, kernel orientation, explicit parameters and ownership. Keep scheduling, I/O, memory budgets, pooling and reference counting in StackProcessing.

Read both repositories' project instructions. Review the host's `docs/CHUNKPROCESSING*.md`, `src/StackProcessing.Core/KernelBackend.fs`, `StackConvolve.fs`, `src/Chunk/ChunkFunctions.fs`, `tests/StackProcessing.Tests/BackendTests.fs` and `benchmarks/ChunkBackend/AxisProbe.fsx`. Resolve stale limits and rounding requirements against these files in `../ChunkProcessing`:

- `spec/numerics.md`, `spec/operations/axis-pass.md`, `spec/operations/convolution-3d.md`
- `spec/operations/gaussian-3d.md`, `spec/operations/median.md`, `spec/operations/stack-planes.md`
- `reference/README.md`, `bindings/dotnet/axis.fsx`, `bindings/dotnet/kernels.fsx`, `tests/fixtures/plane-arithmetic.json`

## Numerical standard

1. Use `Native.ConvolvePlaneInto` and `Native.ConvolveAxisPlaneInto` for UInt8, Int8, UInt16, Int16, Int32 and Float32. Keep supplied, unflipped Float32 taps in ZYX order with X fastest. Start at +0 and perform one Float32 fused multiply-add per contributing tap in order. Clip at physical edges with zero exterior and no renormalization. Fixed and axis calls with equivalent kernels must agree bit for bit. Preserve the distinction between full 3D kernels and separable passes.
2. Convert integer samples directly to Float32 at use. Round ties to even and saturate once per output **after each pass**. Preserve typed intermediates. Int32 values above 2²⁴ in magnitude can lose precision. Include the one-tap witness 16,777,217 → 16,777,216. Full-range Int32 differences from C++ can exceed one level. Do not introduce conversion images or silently substitute Float64.
3. Replace the exact-XY eligibility workaround using `CorrelateInto` with typed plane calls. Dense wide correlation uses Float64 FMA for integer and Float64 images and has a different precision contract. Retain it only for operations explicitly defined that way.
4. Keep StackProcessing Gaussian zero-exterior, separable X → Y → Z with `Native.PlanGaussianAxis`. Validate every argument. Skip only identity axes, including ±0 sigma. Forward the original owner when all axes are disabled. Keep subsequent derivatives active. The reflected Z → Y → X Gaussian uses Float64 FMA and truncating integer stores for other consumers. Keep it separate.
5. Apply fused arithmetic to finite differences and Sobel according to the stencil specification. Preserve derivative signs, component order, Float32 intermediate stores for mixed derivatives and trace order. Do not change unrelated vector, geometry or reduction arithmetic.

## Defaults, memory and dispatch

- Choose stable defaults per operation for high throughput and minimal live memory. If extra speed requires extra storage, prefer the lower-memory default and document the tradeoff. Honor explicit modes. CPU, worker count, available RAM and chunk boundaries must never change mathematical results.
- Use zero exterior for StackProcessing convolution and median. Omit outside convolution terms but count outside median zeros. Median ignores singleton **logical image** axes. A one-plane chunk of a deeper volume still needs real Z neighbors. Radius-one extrema can clip where reflection only duplicates edge samples.
- Use real global coordinates and clipped borrowed planes. Check `Native.AxisInputRange`, `Native.MedianRequirementsFor` and `Native.PlaneWorkspaceBytes`. Replace artificial limits of 11 Z planes, 63 taps and median radius 31 for eligible calls. Check actual sizes. Rent typed median scratch and, above 64 actual planes, aligned descriptor workspace per concurrent call. Return rentals on success, exceptions and cancellation. Avoid padded planes, halo assembly, transposes, extra full-image temporaries and nested parallelism. Preserve `ByteLength`, `Index` and `SourceDepth`.
- Remove C++ rounding probes and mixed-rounding eligibility gates for migrated kernels. Keep matching-build, ABI, buffer safety and capability checks at the appropriate layer. Keep `stack`, `chunk`, `require`, missing-library behavior and the unbound build testable. Never retry after native execution starts. Keep legacy execution explicitly identifiable for comparison. Document any fallback with different arithmetic. Do not remove FFTW, TIFF or unrelated lowlevel functionality.

## Verification and rollout

Update the host specification first, then add failing tests, implement and rerun. Investigate implementation errors before changing tests. Preserve challenging cases and the old compatibility tolerance as a diagnostic. Use independent `MathF.FusedMultiplyAdd` calculations and reviewed fixtures for acceptance.

- Update `AxisProbe.fsx` to check both fixed and axis results independently against fused arithmetic. Report C++ discrepancies separately. On M1 the old tolerance flags ten X6 samples on 31 × 17 × 11, repeated with one and three workers. Both Rust routes matched all 17,391 sixth-order outputs per route against the .NET fused oracle. Retain the historical Y6 and Z6 cases. Do not hard-code platform-specific mismatch counts as pass criteria.
- Check UInt8 and Int8 X centers of 1 for samples [1,7,0,0,0] and taps [−0.5, Float32(1/7),0,0,0]. Check the UInt16 Gaussian centers 35087, 25501 and 31816 using the specified inputs. Cover clipped edges, seams, singleton axes, uneven chunks, long supports, signed saturation, guards, missing coverage, pinned lifetimes and pool balance.
- Run the full original and preferred suites, strict backend tests with dispatch counts, missing-library cases and the build without ChunkProcessing. Keep routine correctness tests independent of recurring external benchmarks. Compare end-to-end TIFF and Zarr pipelines separately at matched worker counts, warm-up, input, output type and scheduling. Report throughput, live and pooled bytes, scratch, copies, peak RSS, slow writers and cancellation.
- Update the host's integration, requirements, results and delegation documents. Recommend which validated routes can become default. Keep the global backend switch and deletion of legacy code as separate rollout decisions until correctness, memory, performance and deployment checks support them. Report remaining blockers and untested platforms. For the subsequent FFT trial see [the XY and Z plan contract](../spec/operations/fft-plans.md) and [host example](API.md#fourier-transforms).
