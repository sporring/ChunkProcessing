# StackProcessing handover — adopt ChunkProcessing numerical and memory defaults

## Numerical compatibility for 0.2.0

Rebuild the managed assembly and native library together. Select the new
contract with `Native.ApiRevision >= 11u` in F#. Test `Native.IsAvailable`
once before dispatch and include `Native.UnavailableReason` in strict-mode
diagnostics. The binding verifies ABI 3, native revision ≥ 11 and every
required numerical symbol at initialization. Rebuild stale source assets
and clear old deployment paths before testing. Keep optional storage
selection separate. No per-kernel version checks are needed in the host.

## Standalone XY images

Follow the [consumer prompts](PLANAR_HANDOVER.md) for the revision 11
acceptance checks. Pass Shape2 only when both the logical image and the
operation are planar. A streamed plane of a 3D stencil keeps Shape3 and
its existing halo. A planar Plane descriptor holds a full-width strip
with the first row in the index slot. The host retains, pins and budgets
each owner. See [the rank contract](../spec/operations/planar.md).

## Physical measurements

Use `Native.Length(segments, spacing)` for the written Line2 or Line3
prefix and `Native.SurfaceArea(triangles, spacing)` for Triangle spans.
Use Point2 or Point3 spacing in Cartesian order. Pass an active byte
or packed UInt64 span, logical Shape3 and Point3 spacing to
`Native.Volume(mask, shape, spacing)`. All three return Float64, with
zero heap scratch and no retained inputs. Count each segment, face or
voxel exactly once. Omit overlap planes and display caps. For packed
streaming, retaining integer `CountPacked` totals until the final scale
avoids extra Float64 rounding across batches.

## Draw directly from detector batches

For each lower cell layer z, keep two initialized output planes at z
and z+1. Pass the written prefix of each triangle or critical-point batch
to each plane, with its own global origin. In F# a typical call is
`Native.DrawInto<byte>(hits, Shape3(1UL,h,w), Point3(0.,0.,float z), 1uy, dst)`.
Use a ReadOnlySpan of records and the exact active Span of pixels.
Keep the record buffer alive through both calls. No position packing,
sort, native heap workspace or extra image is needed.

After all batches of that layer are processed, flush z and reuse its
buffer. Keep z+1 and flush the final retained plane at the end. Include
untouched border planes when writing a complete image. This assumes
untransformed positions in [z,z+1]. Never draw over samples still needed
by a stencil. For arbitrary geometry, `Native.ZOrder` returns the signed
plane range and first-plane order. `Native.SortByZInPlace` is optional.
Use the greatest exclusive end to retire a batch. Long triangles may
span many output planes. Scheduling and pooling stay with StackProcessing.

## Subpixel stationary points and geometric primitives

Use `Native.ExtremaPlaneInto<T>(shape, planes, z, firstCell, dst)` with
four retained XY planes at Z = z−1 through z+2, including their active
byte offsets. Process lower cell planes 1 through depth−3. Each layer
starts at cell zero. Rent at least six 56-byte `CriticalPoint` records,
consume `Written` entries and resume at `NextCell` until null. A complete
volume can use `Native.ExtremaInto<T>(shape, src, firstCell, dst)`.
The XYZ position is global. Filter by `CriticalKind.Maximum`, `Minimum`,
`Saddle` or `Degenerate` after extraction. Keep `StrictMaximaPlaneInto`
and `StrictScaleExtremaPlaneInto` for the discrete threshold contracts.

Read the three descending eigenvalues directly. If all six Hessian entries
are needed, `HessianPlaneAtInto<T>` accepts the same four planes and the
returned position. `Determinant` and `Trace` accept those six doubles.
Intersect typed segment and triangle spans in batches and resume at
`IntersectionBatch.NextPair`. Use `TransformInPlace` on exclusive spans.
See [examples](../bindings/dotnet/keypoints.fsx) and the [numerical rules](../spec/operations/stationary.md).

## Marching tetrahedra and physical area

Use [revision 7](../spec/operations/surface.md). Keep the DSL, tile
scheduling, rentals, unit metadata and OBJ/STL output in StackProcessing.

1. For measurements call
   `Native.MarchingTetrahedraPlaneInto<'T>(shape, lower, upper, origin, iso, firstCell, dst)`.
   Borrow each real adjacent pair once. Supply matching active spans,
   `Shape2(height, width)` and the lower plane's integral global XYZ
   origin. The next plane is aligned at Z+1. Use 8–32 bit integers,
   Single or Double. A single plane has no 3D cells. Share one sample
   across tiles and assign each cell to a single tile.
2. Start at `0UL` with at least twelve reusable triangles (864 bytes).
   Consume only `Written` entries. Resume at `NextCell.Value` while
   `NextCell.HasValue`. Retain both owners until the pair finishes.
   Discard a failed batch and return rentals on every exit.
3. Pass only measured triangles to
   `Native.SurfaceArea(triangles, xUnit, yUnit, zUnit)`. The surface
   ends at the last measured sample centers. Areas can therefore change
   substantially for objects crossing a boundary.
4. For a closed visualization, also emit
   `Native.SurfaceCapsPlaneInto<'T>(shape, lower, upper, origin, iso, face, firstCell, dst)`.
   Use `SurfaceFace.MinX`, `MaxX`, `MinY`, `MaxY` on external sides,
   `MinZ` on the first pair and `MaxZ` on the last. Restart the cursor
   for each face. Four slots suffice. Never cap a tile seam.
   Generate caps while the samples are resident. A mesh alone loses
   which side of a cut belongs to the selected region.
5. The [F# reference comparison](../benchmarks/geometry/compare.py) uses
   `Native.MarchingTetrahedraPaddedPlaneInto` with two origins and
   optional exterior planes. This explicit operation retains the original
   midpoint rule, winding and extra exterior triangles. Keep it separate
   from the new measurement and visualization paths.

## Convolution and correlation

Revision 5 adds the [shared boundary settings](../spec/operations/boundary.md).
Pass `Boundary.Reflect` explicitly to preserve the previous ZYX Gaussian
edges. The default is now zero. Convolution and correlation volume and
window calls accept `Boundary.Constant` with a finite `cval`. Supply real
neighbors across chunk seams. For periodic Z use a full physical domain
or assemble borrowed plane descriptors in periodic order around the target.
XY stencils leave Z continuation to the caller.

Revision 4 uses mathematical convolution for all `Convolve*` calls. At a
centered offset d a tap reads p − d. `CorrelateInto` and `CorrelateWindowInto`
read p + d. Both use the same precision. Check [10,20,30] with [1,2,3]
along each axis. Expect [40,100,120] for convolution and [80,140,80] for
correlation.

Audit the fixed and axis calls in `Chunk/NativeKernels.fs` and the stages
that prepare their coefficients. For a sampling-order stencil, call
correlation or reverse each axis of the kernel **once at preparation**
before passing it to a convolution call. Keep plane descriptors in ascending
Z. For (next − previous)/2, pass [0.5,0,−0.5] to `ConvolveAxisPlaneInto`.
Use the [convolution-order taps](../spec/operations/filters.md#derivatives)
for orders 1–6. ABI 3 corrects the signs of orders 1, 3 and 5 in
`DerivativeInto` and `DerivativeWindowInto` and all components of
`GradientInto`, `GradientWindowInto` and `GradientPlaneInto`. Check a ramp
x + 2y + 3z for (+1,+2,+3) in the interior. Remove compensating negations.
Hessian terms, Laplacian and gradient products preserve their mathematical signs.
Symmetric Gaussian kernels require no change. Verify asymmetric kernels and
clipped faces before switching the consumer. Replace Boolean `false` on
`MedianWindowInto` with `Boundary.Zero` when rebuilding the consumer.

## Physical boundaries

`MedianInto`, `MedianWindowInto`, `GaussianZyxInto` and
`GaussianZyxWindowInto` default to `Boundary.Zero`. They also accept
`Reflect`, `Mirror`, `Nearest`, `Constant` with a supplied value and
`Periodic`. Resident volumes can use it directly. Global windows
must span the axis when a periodic halo crosses an end.

StackProcessing owns periodic Z delivery in streams. For example, for
the first two outputs at depth 100 and Z radius one, retain planes
`[99, 0, 1, 2]`. Give the existing `Plane` descriptors local Z indices
0 through 3, keeping each storage reference, byte offset and active length.
Pass depth 4, output Z 1 and a two-plane destination to `MedianWindowInto`
or `GaussianZyxWindowInto`. Choose the filter boundary for XY. Neither
output needs to wrap in local Z. Restore global indices on output and
release owners after their last use. For a one-way source, defer the
first batch or arrange a separate read of the far edge. See the
[streaming contract](../spec/operations/boundary.md#periodic-boundaries-in-a-stream)
and [F# checks](../bindings/dotnet/scalar.fsx).

## Resident and independently owned Z inputs

Use [the development interface](../docs/API.md) with its matching native
library. [Paired methods](../docs/API.md#paired-operations) accept either a dense
span or a borrowed Z interval. Existing plane calls remain useful when
only one output plane is ready. Do not copy adjacent rentals into a
combined input buffer or run separate complete-volume filters per rental.

For a general Z interval, hand off one `Plane` per contiguous full-XY
slab. Set Z to its global start, ByteOffset to the first active byte in
the owner and ByteLength to the active bytes across all its planes. The
first and last slabs may include extra valid samples. Size the output
span to exactly the requested number of complete XY planes. A singleton
input descriptor can represent a proper subregion.

```fsharp
open System
open ChunkProcessing

let input = Shape3(4UL, 1UL, 1UL)
let target = Shape3(7UL, 1UL, 1UL)
let owners = [| Plane(1UL, [|99uy; 10uy; 20uy; 99uy|], 1, 2) |]
let dst = Array.zeroCreate<byte> 3
Native.ResizeWindowInto<byte>(input, owners, target, 2UL, dst.AsSpan())
assert (dst = [|10uy; 15uy; 20uy|]) // true
```

- Rent `Native.WindowWorkspaceBytes(owners.Length)` aligned bytes when
  nonzero. Pass that loan as the last argument. It includes checked Rust
  views and the managed descriptors and pins beyond their inline limits.
  Numerical scratch is additional. All borrows end before return. Retain
  each owner through its last consumer, including error paths.
- `Native.ConvolveInto<T,K>` and `ConvolveWindowInto<T,K>` use the
  fixed-plane arithmetic. Choose `K = float32` except for Float64 source.
  `CorrelateInto` and `CorrelateWindowInto` use the same sums with the opposite offset sign.
- `Native.ConnectedComponentsInto` and `ConnectedComponentsWindowInto`
  require **complete coverage**, N UInt32 output entries and
  `Native.LabelParentLength(shape)` UInt32 parents. The returned count
  excludes background. Keep the existing five scan and replay primitives
  for bounded-memory streams with delayed global equivalences.
- Tensor operations accept two explicit scales and radii. Query
  `Native.StructureTensorWorkspaceLength` for the requested interval.
  Budget the short-lived Float64 coefficient arrays separately according
  to the [memory contract](../spec/bindings.md#net-numerical-memory-accounting).

The [managed tests](../bindings/dotnet/labels.fsx) include late bridges,
subranges of thick owners, invalid overlaps, repeated loans and cleanup.

## Development build CPU and memory integration

Keep using the ordinary Cargo release and the same .NET methods. On x86-64
three- and five-tap Float32 X passes use AVX and FMA when detected. No
host CPU flag or change in halo retention is needed. The M1 uses the
normal compiler target. Compare with the [CPU probe](../benchmarks/cpu/README.md)
before attributing an end-to-end difference to the new path.

Read the [memory table](../bindings/dotnet/ChunkProcessing.Memory.csv)
once at planning time, from the assembly loaded by the application.

```fsharp
use stream = typeof<ChunkProcessing.Native>.Assembly.GetManifestResourceStream("ChunkProcessing.Memory.csv")
if isNull stream then failwith "No memory table for this assembly"
use reader = new System.IO.StreamReader(stream)
let header = reader.ReadLine()
```

Follow the [schema and examples](../spec/bindings.md#net-numerical-memory-accounting).
Use checked arithmetic. Charge input, output, parent spans and rented scratch
once in the host. Add the table's incremental peak for each simultaneous
call and retain plan payloads across their uses. For median, count the
typed scratch rental and any external plane table once. The additional
library heap payload is zero. Keep a separate allowance for worker stacks,
pinning and runtime overhead. FFT planning is explicitly unknown. Use
a separate reservation or measure it before admitting the job. Storage
adapters and older packages need their own estimates.

The v0.2.0 candidate uses the `box_taps` unit for `Native.BoxInto`. Sum
`2 * radius + 1` for every YX or ZYX axis, including zero-radius axes, and
multiply by eight bytes. The sample scratch is a separate caller-owned loan.
Do not treat `box_taps` as Gaussian `zyx_taps`: the latter skips zero-scale
axes. An unrecognized unit or a missing row must remain unknown, not zero.

## Noise generators

The existing indexed calls in `src/Chunk/NativeKernels.fs` keep their
signatures and deterministic position mapping. The new overloads simplify
ordinary stochastic operations. In each enumeration, create one
`ChunkProcessing.RandomGenerator()` per worker, outside the per-chunk loop.
For a fixed seed use `ChunkProcessing.RandomGenerator(42UL)`.

```fsharp
let rng = ChunkProcessing.RandomGenerator()
let apply (src: System.ReadOnlySpan<uint16>) (dst: System.Span<uint16>) =
    ChunkProcessing.Native.AddPoissonInto(src, 3.0, rng, dst)
```

Use the same argument position for normal and salt-and-pepper noise. Keep
each generator exclusive. The managed object has no disposal requirement
and holds no native resources. Construction is a one-time managed cost.
Each application has zero additional heap payload. Distinct workers should
use automatic initialization or distinct seeds. Seeding every worker with
the same number repeats the same stream.

Reuse the generator when advancing the window. Apply noise to each new
sample once and retain the generated halo through its final use. The
generator cannot identify repeated voxels. If a job requires identical
realizations across schedules or recomputation of earlier regions, keep
the indexed route. See the [sequence contract](../spec/operations/equalization-noise.md#caller-owned-random-generator).

## Histogram threshold estimation

Use the matching development assembly and native library. In StackProcessing
`6e30887f`, `otsuThresholdFromInput` in `StackProcessing.fs` reflects over
the map, converts keys and sorts occupied pairs. Where the reducer already
has dense counts, query them directly after merging the partial histograms.

```fsharp
let estimateInt16 (counts: uint64[]) =
    let h = ChunkProcessing.HistogramView.Integer(-32768L, System.ReadOnlySpan(counts, 0, 65536))
    ChunkProcessing.Native.OtsuThreshold(h)
```

Use 0 for unsigned origins and −128 for Int8. Pass only active counts.
Call `Native.MomentsThreshold(h)` for the moment threshold and `Native.Quantile(h, q)`
for one quantile. The .NET descriptor is stack-only. Each call checks the
live spans, including the total. Keep them stable until return. No additional
heap, key table, native handle or scratch loan is required for dense bins.

Use `HistogramView.Uniform(first, step, counts)` only if the generated
coordinates match the existing representatives. Use `Explicit(keys, counts)`
for ordered Float64 coordinates with gaps or irregular spacing. Keep the
existing map route if conversion would lose key precision. A map that has
already discarded empty bins cannot be used as consecutive counts.

Check the first winning midpoint, single-value histograms, zero mass and
the lower median for even totals. The median rank is exact above 2⁵³.
Float64 moment and Otsu scores can still lose precision for large offsets.
See the [contract](../spec/operations/statistics.md#borrowed-histogram-estimators).
Keep prepared dense replay, sparse interpolation and local medians unchanged.

## Six-connected slab labels

StackProcessing `6da38c0c` can keep the order of operations in
`StackConnectedComponents.fs`. Use matching development builds of
[Native](../bindings/dotnet/Labels.cs) and the native library. Start
with the existing UInt8 to UInt32 path. The Python volume API is unchanged.

1. In `labelConnectedComponentsSliceSauf3DArrayUf`, call
   `TryLabelPlaneInto` on active spans. Replace nextLabel with the
   **number already issued**, starting at zero. Pass an empty previous
   span for the first plane of each piece. Otherwise pass the preceding
   provisional plane. Keep one parent rental per concurrent scan.
   `LabelParentLength(Shape3(pieceDepth,h,w))` gives the worst-case
   number of entries including zero. For a smaller rental, on false grow
   to at least count + 1, copy only the used + 1 prefix, then retry with
   the **original** used count. On true set used to count. The existing
   prefix must fit on every call. Return rentals on exceptions and cancellation.
2. In `labelConnectedComponentChunkWindow`, call
   `CompactLabels(parents.AsSpan(0,used+1))` once. The result is the
   object count. The consumed prefix is now the lookup for
   `RemapLabels(plane,lookup,0)` on every plane in this piece.
3. In `SlabStitcher.Append`, preserve the sum of earlier object counts
   as each piece's base offset. Use checked addition and a separate
   zero-initialized parent table. Preserve earlier entries and clear
   only new slots. Call `MergeLabelFaces(last,previousOffset,first,offset,
   activeParents)` on corresponding compact XY faces. The active prefix
   ends at offset + currentCount inclusive. Include empty pieces. Keep
   enumeration order when workers complete out of order.
4. Use the same compaction and remapping calls at worker joins and after
   the final slab. Replay with each original offset. Keep the existing
   spool, lifetime handling and cancellation policy. Release provisional
   tables only after the last dependent call. Never reuse a compacted map
   for additional unions.

All four calls have UInt64 overloads. A single managed parent span is
still bounded by Int32.MaxValue elements. The global table can grow
with the sum of local counts even for a bounded slab window. Budget it
separately. Do not mix the F# rank-based forest with Rust's parent format.
Compare final UInt32 IDs exactly, including the late bridge and partial
last slab. The provisional IDs can differ. See the [contract](../spec/operations/slab-labels.md),
[executable F# checks](../bindings/dotnet/labels.fsx) and
[measured binding calls](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/stack-regressions/README.md#production-binding).

## Corrected zonohedral erosion

Rebuild the managed and native code together. Keep using `BinaryPlan`
or `BinaryPlanXY` and each pass’s `InputRange` in the order returned.
Dilation is unchanged. Erosion reflects the offsets and reverses the
line order. At radius one the first 3D erosion pass now reads z−1 and z,
clipped at the first plane. Recompute any cached halo sizes or ring budgets
from the actual passes. Existing byte and packed methods have the same
signatures. The exact Euclidean alternative currently has a Rust API only.

Regenerate expected masks for erosion and dependent stages, including
top hats and contours. Check that opening and closing a centered 5³ block
at radius one twice gives exactly the original block on a 17³ background.
Zero exterior at each pass still affects the physical frame. The
[shared cases](../tests/fixtures/binary-morphology.json) give the corrected
rows for both bindings.

## Borrowing thick chunks and selecting XY morphology

Development sources for StackProcessing `0863e418` with local edits.
Rebuild and deploy the matching managed and native libraries together.
Keep the existing three-argument constructor for zero offsets.

* For global plane z inside a retained slab starting at firstZ, use
  `Plane(z, storage, offset, planeBytes)`. Compute the offset with checked
  arithmetic as the active slab start plus (z − firstZ) × planeBytes.
  Check the interval against the active slab length, especially on the last
  chunk. The wrapper only knows the physical array capacity. Use
  8 × height × ceil(width/64) bytes for packed masks. For other types
  use height × width × sample bytes. Keep offsets aligned.
* Fill the existing descriptor span in increasing global Z, mixing owners
  as needed. The wrapper pins each descriptor for the synchronous call
  and passes its adjusted pointer to Rust. The caller retains the owner
  through its last use. Disjoint output spans may use the same backing
  array. Keep descriptor workspace clear of all active intervals.
* For an explicitly planar filter use
  `Native.BinaryPlanXY(BinaryFilter.Open, radius)`. Each pass returns
  `(z, 1)` from `InputRange(depth, z)`. Use the original depth and global Z
  with `ApplyInto` or `ApplyPackedInto`. Radius zero forwards the input.
  Keep `Native.BinaryPlan` for XYZ, including depth-one volumes. Never
  infer the numerical axes from how many planes the host delivered.

The [XY definition](../spec/operations/binary-morphology.md#explicit-xy-projection-development-sources)
projects the signed 3D approximation, including diagonals. It matches
a slice repeated indefinitely through Z. Review the even-length anchors
before mapping a DSL operation that promises a centered Euclidean disk.
No Python API or host scheduling change is required. The [managed checks](../bindings/dotnet/planes.fsx)
cover mixed owners, packed and byte planes, offset validation and the
depth-one distinction. Repeat them in the consumer with real pooled slabs.

The [named Rust matrix](../docs/API.md#named-symmetric-matrices-in-rust) preserves
the existing .NET component order XX, XY, XZ, YY, YZ, ZZ. Continue
lending the six component spans separately. The adapter maps them
once per call. No change to F# tensor ownership or scheduling is needed.

## Packed morphology trial

The StackProcessing trial on 713b95f3 with local edits reports 2.97×
for opening radius 3 and 3.23× for closing radius 5 with one worker
on 32 × 1024². Three-worker dilation radius 1 was 0.96×. The
[whole pipeline experiment](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/packed/README.md#whole-binary-pipeline)
also supports retaining packed planes between filters. The new
[.NET calls](../docs/API.md#packed-binary-images) require a matching source build.
Replace the benchmark bridge and its four-owner table. The published
0.1.0 assembly predates this API.

1. For a UInt16 source call `Native.ThresholdPackedInto(src, level, width, words)`
   directly (inclusive). For a canonical mask use `Native.PackMaskInto`.
   Use active spans only. Reject noncanonical grayscale bytes at admission.
2. Keep the existing `Native.BinaryPlan` and `pass.InputRange` schedule.
   For each global Z call `pass.ApplyPackedInto(depth,height,width,z,planes,output)`.
   Keep the pixel width in metadata and set each Plane.ByteLength to
   height × 8 × ceil(width/64). Use a Span<ulong> covering exactly those
   active bytes. All planned radii 0–32 are supported, including the
   14-owner Z pass. An empty plan forwards the source.
3. For paired branches use `Native.LogicPackedInto(Logic.Difference,...)`
   to subtract without decoding. Use `Native.CountPacked(words,width)`
   to count foreground, or `Native.UnpackMaskInto` at a byte boundary.
   Preserve physical voxel scaling and reduction order in the host.
4. Retest against the byte backend including validation, scheduling,
   partial words, actual rentals and disposal. Keep the byte path
   available for short chains. For a resident comparison use
   `Native.PackedZonohedralInto` with separate packed workspace.

Treat binary as a logical pixel type with explicit byte or packed
storage. Preserve the existing UInt8 and NumPy bool interfaces. Carry
logical pixel width separately from row pitch. Use independent UInt64
planes, low X in low bits, zero padding and 8 × ceil(width/64) bytes
per row. Reuse BinaryPlan and clipped Z support. Prefer blocked threshold,
packed passes and a UInt64 foreground count for the next private trial.
Keep scheduling, pooling and physical voxel units in the host. Benchmark
comparisons and word logic separately, including zero tail bits after NOT.
Avoid automatic conversion of arbitrary UInt8 intensity images.

The [managed identity control](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/packed/README.md#managed-fork-isolation)
reproduces outstanding rentals without any Rust dependency. Test early
stop, cancellation and producer failure separately from the numerical
trial. Both producers must stop, pending requests must complete or cancel,
and every queued or in-flight reference must be released exactly once
unless ownership has already transferred to the consumer.

## 0.1 package integration

The [package guide](PACKAGING.md#stackprocessing) describes the optional
NuGet route. Keep the existing source workflow for development. Use
`ChunkProcessingMode=NuGet` with `ChunkProcessingStorageMode=NuGet`
for a full package trial. Enable TIFF and HDF5 with `WithTiff=true` and
`WithHdf5=true`. Zarr is selected by default. StackProcessing.Core now
references the enabled packages. No external targets or manual native file
copies are needed. Use storage mode `Files` for prepared storage instead.

On Apple M1 the refreshed 0.1.0 feed passed all 203 StackProcessing tests
at 8935b70c with the consumer's in-progress package changes. Its verifier
matched the dependency graph and deployed assets for all four packages.
The Python API additions require no changes to managed callers.
Use the [verified feed](PACKAGING.md#download-a-verified-feed) from one
commit and a fresh NuGet cache for further trials. Check application
publish and trimming separately before changing defaults.

## Mixed stretch and two-field cross products for 0.2.0

Rebuild the managed and native libraries together. The following are
concrete overloads on `Native`. S and D identify independent types.
Use active spans only, including concatenated planes when contiguous.

```csharp
void StretchInto(ReadOnlySpan<S> src, double inLo, double inHi,
                 double outLo, double outHi, Span<D> dst)
void Cross3Into(ReadOnlySpan<T> ax, ReadOnlySpan<T> ay, ReadOnlySpan<T> az,
                ReadOnlySpan<T> bx, ReadOnlySpan<T> by, ReadOnlySpan<T> bz,
                Span<T> cx, Span<T> cy, Span<T> cz)
```

All spans in one call must have equal element counts. Read-only components
can share storage. Destinations must be disjoint from all other spans,
including across types. Invalid lengths, overlap and invalid ranges fail
before any write. Both operations are synchronous, single-worker,
allocation-free in steady state, with zero caller scratch and zero native
heap bytes. Keep ownership, rental, pinning and scheduling in the host.
Pass borrowed components directly without packing.

### When to fuse intensityStretch and cast

Use any of the 64 pairs of signed and unsigned 8/16/32-bit integers and
Float32/64. Pass nonempty spans and original double bounds. Use Float64
working precision for either side Int32, UInt32 or Float64 and Float32
otherwise. This preserves 16777217 in a UInt32 identity stretch, a change
from 0.1.0. The input bounds must increase with finite width after narrowing.
All endpoints and the scale must be finite in working precision. Inverted
and constant outputs are valid. Infinities map to the respective endpoints.
NaN stays NaN for floating output and becomes zero for integer output.
Use one final nearest-even saturating integer store.

For a **saturating nearest-even** cast, start with Float32 → UInt8,
Float32 → UInt16 and UInt16 → UInt8. All three are safe even with reversed
output ranges. Only remove a single-use intermediate when it has no other
observable effect. Verify the cast policy first. Truncating or wrapping
conversions require separate analysis.

* Same-type calls, Float64 source to any supported destination and Float32
  to any 8/16-bit integer preserve the result for valid inputs.
* For integer pairs at unchanged precision, fuse if D's range fits in S
  or both rounded output endpoints fit in S. Otherwise clipping in S can
  change results. UInt8 → UInt16 with mapped value 500 gives 255 in two
  stages and 500 directly.
* For integer to floating output, preserve the two calls unless the
  intermediate is lossless, including signed zero. A mapped 0.5 can turn
  into zero. If the working precision changes, also prove equivalence of
  bounds and intermediate arithmetic. Float32 → Int32 at a mapped endpoint
  of 0.50000001 gives zero in two stages and one directly.

See the [fusion criteria](../spec/operations/typed-spans.md#fusion-conditions)
and [regressions](../crates/chunkprocessing/tests/fields.rs). Test
gradientMagnitude, laplacian, pcaGradientDirection and structureTensor
with the same inputs and active lengths before changing dispatch.

### Replacing vectorCross3D

Use T = Float64 for the existing F# stage or Float32 for matching fields.
Pass A then B in XYZ order. Empty fields succeed. Each component of A × B
uses two separately rounded products followed by subtraction in T, matching
the Float64 span loop at StackProcessing 52315878. No FMA contraction.
Cancellation can lose residuals and intermediate products may overflow.
Check NaNs by classification. Keep the existing chunk and component layout.

### M1 evidence

[Three launches through .NET](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fields/README.md) at 256²–2048²
measured 2.38–2.50× for Float32 → UInt8, 2.61–2.84× for Float32 → UInt16
and 1.43–1.53× for UInt16 → UInt8 against pooled composition over the full
destination range. At 2048² a Float32 source avoids a 16 MiB intermediate.
Cross measured 1.10–1.64× for Float64 and 1.91–2.85× for Float32 against
the corresponding scalar F# span loops. These are kernel timings. Measure
the complete pipeline and verify rental counts in StackProcessing.

## Float32 median on borrowed planes

Rebuild the release native library with the matching managed assembly.
Keep calling `Native.MedianPlaneInto` with the same clipped, ordered
plane descriptors, exact output span and `MedianRequirementsFor` scratch.
For 3³, 5³ and 7³, rent 27, 125 and 343 Float32 elements respectively.
The native stack also holds a fixed ring of the same byte size and at most
49 borrowed row descriptors. Each output row starts independently. Keep
the current worker count, pinning and halo retention policies.

The [sliding algorithm](../spec/operations/median.md#float32-sliding-selection)
preserves total order bit for bit. No host checks or numerical tolerances
are needed. The [single-worker measurements](../benchmarks/median/FLOAT.md)
justify retesting the LMIP TIFF pipelines, particularly 5³. Match physical
borders and thread counts for kernel comparisons and report I/O separately.
The original C++/ITK pipeline numbers alone cannot establish the new ranking.

## Integer median on borrowed planes

Rebuild the matching native and .NET libraries. The 3³ UInt8 and UInt16
network is automatic with the existing minimum scratch. The 5³ and 7³
histograms use a larger active span. The StackProcessing working tree
observed on 22 December 2026 (local edits over `ebe272f4`) already calls
the preferred query for both types in `src/Chunk/NativeKernels.fs`.
The example below shows how a host can also choose minimum storage
when its budget is tight. `allowHistogram` is a host decision.

```fsharp
let struct (first, count, minimum) = Native.MedianRequirementsFor(shape, z, r)
let n =
    if allowHistogram && typeof<'T> = typeof<byte> then
        Native.MedianPreferredScratchLength<byte>(shape, r)
    elif allowHistogram && typeof<'T> = typeof<uint16> then
        Native.MedianPreferredScratchLength<uint16>(shape, r)
    else minimum
```

The preferred count depends only on logical shape, radius and type. It can
be planned once. Retain the current clipped interval, range check, independent
pinned planes, descriptor workspace, `pool.Rent n`, typed `AsSpan(0,n)`,
`Native.MedianPlaneInto` and return in `finally`. No cross-plane histogram
or job synchronization is needed. The host can run any output order.

| True 3D | Minimum samples | Preferred UInt8 samples | Preferred UInt16 samples |
|---|---:|---:|---:|
| 3³ | 27 | 27 | 27 |
| 5³ | 125 | 16,384 | 32,768 |
| 7³ | 343 | 16,384 | 65,536 |

Budget actual rental capacity per concurrent worker. UInt16 preferred
scratch takes 64 or 128 KiB for 5³ or 7³. UInt8 takes 16 KiB for both.
**The active span is the opt-in.** Submitting a full oversized rental can
now modify scratch past the minimum, up to the preferred length. Slice to
the minimum for low-memory selection or to preserve that tail. Zero
exterior, singleton handling and ranks are unchanged. Other integer types and
radii keep the minimum and selection.

The [F# probe](../bindings/dotnet/median.fsx) and [M1 measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/median/PRODUCTION.md)
cover the binding. Repeat LMIP with fixed worker count and matching borders,
including a full-range UInt16 scan. Record actual pool capacities, peak RSS
and TIFF-to-TIFF times separately from the isolated kernel results.

## TIFF directory publication

For a fresh, job-owned series use the [host publication protocol](TIFF_STACKPROCESSING.md#publish-a-fresh-series-once)
and `TiffWriter.CreateDirect` in the private directory. Keep standalone
file staging as the default. See the [StackProcessing measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/tiff/SERIES.md).

## TIFF Deflate selection

Keep the existing page and span API. For compressed reads evaluate
`--features tiff-reader/libdeflate` on the TIFF build, or `--features libdeflate`
for both directions. Keep portable as the default. See the [TIFF handover](TIFF_STACKPROCESSING.md#selecting-the-new-deflate-backend)
for the pin, eligibility, per-worker memory and level choices.

## HDF5 regions

Use the [optional HDF5 library](../hdf5/README.md) for named numeric
datasets. Keep NeXus paths and axes, scheduling, pool lifetime and fallback
in StackProcessing. Start with one read-only handle per worker and one
exclusive writer for a new file. Pass origins and valid counts in file
order and a matching typed span of the exact active length. Reuse uint64
arrays for coordinates. See the [F# interoperability test](../hdf5/tests/interop.fsx).

```fsharp
let transfer (reader: ChunkProcessing.Hdf5Reader) (writer: ChunkProcessing.Hdf5Writer)
             (origin: uint64[]) (count: uint64[]) (rental: uint16[]) (active: int) =
    reader.ReadInto<uint16>(origin, count, rental.AsSpan(0, active))
    writer.Write<uint16>(origin, count, ReadOnlySpan<uint16>(rental, 0, active))
```

Call `Finish()` only after all writes succeed. Dispose to abort on
cancellation. Favor whole storage chunks. In the 64 MiB gzip test, aligned
writes peaked at 64 MiB RSS versus 75 MiB for seven-plane writes crossing
four-plane chunks. The chunk admission limit excludes caches and host
buffers. [Measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/hdf5/README.md) include h5py
comparisons. Keep existing routes for external links, virtual data, existing
file edits and metadata-rich workflows.

## Local Zarr blocks

Keep the .NET block API and schedule independent keys in StackProcessing.
The [qim3d experiment](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/zarr/VOLUME.md) found that concurrent
compression explained most of the Zstd time difference on one M1. Four was
an experimental setting. Choose concurrency from the pipeline budget,
including live inputs, destinations, codec state and queued work across
**all** stages. Use one handle per active worker, one writer per key and
bounded queues. Stop admission on cancellation, drain in-flight calls,
then release their buffers. Avoid an additional pool inside the storage
binding. The new Rust and Python resident-array calls also run serially.
The existing zarrs dependency can initialize idle Rayon threads on first
open. Include that process overhead when measuring worker budgets.

Keep Zarr.NET for hierarchy creation, metadata and unsupported profiles.
For existing compatible v3 arrays, try the [optional Zarr handle](../zarr/README.md)
on compressed reads first. Use a fully qualified name when importing ZarrNET.

```fsharp
use reader = new ChunkProcessing.ZarrArray(inputArrayDirectory)
use writer = new ChunkProcessing.ZarrArray(outputArrayDirectory, ChunkProcessing.ZarrAccess.Close)
let transfer (index: uint64[]) (rental: byte[]) =
    let active = rental.AsSpan(0, reader.ChunkBytes)
    reader.ReadChunkInto(index, active)
    writer.WriteChunk(index, active)
```

Open the actual array directory, typically ending in `/0`. Validate axes,
dtype, shape and storage block geometry before dispatch. Reuse uint64
indices in storage order, including T and C. Pass only the active bytes,
including physical edge padding. Clip to logical dimensions when delivering
image data. Initialize padding before creating a new output block. Keep
each rental alive through its last call and release it on every exit.
Select Close or SyncAll explicitly and stage whole datasets in the host.
A failed transfer invalidates the job. Keep scheduling, cancellation,
output cleanup and publication outside the binding. Use the existing
backend for unsupported metadata before any transfer. See [measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/zarr/README.md)
before changing defaults.

## Int64 and UInt64 pixels

Rebuild the wrapper and native library together. The [F# probe](../bindings/dotnet/integer64.fsx)
exercises the new overloads. Use `int64` and `uint64` active spans directly.

* Pass an integer level to `Native.ThresholdInto` for inclusive masks.
  The current Double parameter in `NativeKernels.thresholdInto` loses
  distinctions above 2⁵³. Preserve typed levels at the host entry point
  when those distinctions matter. `CompareInto` accepts all six relations.
* Use `MinimumPlaneInto` and `MaximumPlaneInto` with the clipped Z triple.
  Use `MedianRequirementsFor` and `MedianPlaneInto` for zero-exterior
  median. Rent scratch in samples of the original type. Keep descriptor
  lengths in active bytes. No additional image buffers are needed.
* For sparse models in `ChunkReplay.fs`, pass sorted integer keys and
  UInt64 counts to the ordered replay path. Prepare prefix and ranks with
  `PrepareEqualization`, then call `EqualizeKeysInto` for each nonempty
  active span. Keep keys, counts and prefix immutable. Reset ranks for
  each enumeration. Missing samples interpolate between representatives
  without advancing ranks. Exact rational arithmetic and final nearest-even
  rounding can change historical Double results. Retain the host's binned
  path, streaming label joins and existing arithmetic fallbacks.

See [coverage and limitations](../spec/operations/integer64.md) and
[kernel measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/INTEGER64.md). Verify end-to-end
timings with the host's own key distributions before switching defaults.

## Batched matrices and dense replay

Reviewed the working tree at StackProcessing `2786511c`, including
CHUNKPROCESSING_REMAINING.md, STACKPROCESSING_CORE_AUDIT.md and
CHUNKPROCESSING_REQUIREMENTS.md. Rebuild the managed wrapper and native
library together. The [F# binding tests](../bindings/dotnet/batched.fsx)
show the calls. The [one-worker comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/batched/README.md)
excludes scheduling, rentals and I/O.

### Replace the three StackChunk.fs numerical loops

Keep the existing six-component validation, output rentals, metadata,
worker limits and exception cleanup. Pass equal active `Chunk.span<float32>`
lengths in upper triangular order. Use the existing three or twelve output
rentals and one synchronous call per active span.

```fsharp
Native.SymmetricEigenvalues3Into(xx, xy, xz, yy, yz, zz, e0, e1, e2)
Native.SymmetricEigenvector3Into(xx, xy, xz, yy, yz, zz, int eigenIndex, x, y, z)
Native.SymmetricEigensystem3Into(xx, xy, xz, yy, yz, zz, e0, e1, e2,
    x0, y0, z0, x1, y1, z1, x2, y2, z2)
```

These are alternatives. Choose the smallest result the next stage needs.
The [numerical contract](../spec/operations/batched-eigen.md) uses descending
algebraic order, including negative values. Check the DSL index in 0u..2u
before conversion. Float64 arithmetic, Float32 storage, no caller scratch,
no additional images. Inputs occupy 24 bytes per voxel and outputs 12 or
48. Existing concatenated storage works directly. Keep separate rentals
separate. No mutable aliases. The host can share immutable zero components.

For nonfinite inputs all requested outputs of the affected sample are NaN.
Finite eigenvalues outside Float32 range can round to infinity. The largest
absolute stored vector component is positive with X, Y, Z tie priority.
Expect different bases for repeated roots. Compare projectors and residuals,
including rotated tiny matrices that previously fell below the host's
absolute tolerance. Test both a signed Hessian and a rank-one structure
tensor. Preserve the specialized detector response calls where eigenvectors
are unnecessary.

### Replace shortDense16 in ChunkReplay.fs

For explicit dense UInt8, Int8, UInt16 and Int16 models, use
`Native.PrepareEqualization(counts, prefix, rank)` once per model.
Keep the resulting prefix immutable. Give each independent enumeration
its own zeroed rank state. In the existing ordered mapper use
`Native.EqualizePreparedDenseInto(src, prefix, rank, dst)` for every
active span, including empty spans. Remove the 8,192-sample dispatch
and shortDense16 after validating this route in the pipeline. Retain the
fully checked `EqualizeDenseInto` for untrusted or modified models.
Keep the existing sparse-key and binned routes, including exact-key maps
produced by imageHistogramDense.

For B bins, retain B+1 UInt64 prefix entries and B UInt64 ranks.
That is 1,048,584 bytes total for 16-bit and 4,104 bytes for 8-bit.
Counts can be released after preparation. Slices advance the same state
in logical order. Never share mutable ranks between workers. Do not retry
after invalid accessed state. Discard the destination and ranks, restore
the prepared model and restart the enumeration. See [issue #3](https://github.com/sporring/ChunkProcessing/issues/3)
and [replay details](../spec/operations/equalization-noise.md#prepared-dense-replay-issue-3).

Before removing the F# routes, verify repeated enumeration after cancellation,
last partial slices, sampled rank wrap, signed endpoints, oversized rentals,
balanced releases and both deployed and missing-library behavior. Compare
end-to-end throughput on real host workloads, particularly singleton spans.

## FFT integration

StackProcessing at `08fa6071` uses ChunkProcessing for both XY and Z.
Its `ChunkFft.Workspace` already queries the active plan before renting
scratch. Rebuild or update the native asset to pick up the specialization.
Keep existing calls and match the plan to the **stored spectrum**.

| StackProcessing route | XY plan | Complex samples per row | Z columns per plane |
|---|---|---:|---:|
| Full `fft` and `invFft` | `FftPlan.ComplexXY(H, W)` | W | H × W |
| Packed `fftRealXY` and its inverse | `FftPlan.RealXY(H, W)` | K = floor(W/2) + 1 | H × K |

1. Keep the original spatial width and packing metadata. For full `fft`
   with real input, put the samples and zero imaginary parts directly
   into the final complex plane. Each complex value is two adjacent
   Float32 values, real first. For packed output use `ForwardInto` on
   the real input and final packed plane.
2. Reuse `FftPlan.ComplexZ(D)` over the complete logical depth. For
   independent planes use consecutive local Z indices, active byte
   lengths and a descriptor buffer sized by `Native.PlaneWorkspaceBytes`.
   Give each worker its own scratch. For out-of-core work the host can
   supply a dense tile of complete columns across storage chunk boundaries.
   A shorter plan is correct only for a separate, shorter transform.
3. Run inverse Z before inverse XY. The plans include normalization.
   Reserve in-place and consuming calls for exclusive buffers. Keep
   the scratch, pooled planes and plan alive through each call. Dispose
   plans after the last worker finishes.

Use the same managed calls and interleaved Float32 pairs. Re-query
`ForwardScratchLength`, `InverseScratchLength` and `ConsumeScratchLength`
from the matched native plan. At depth 512 the M1 Z plan needs 64 KiB
of numerical scratch, plus the separate descriptor workspace for planes.
At depth 256 it needs 32 KiB. Keep Z tiles and independent planes in their
existing storage. The host still controls retention and parallelism.
The [M1 batch tuning](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/m1/groups.md) reuses the Z
scratch already requested. Keep the actual active column count, including
odd sizes such as 2047. No padding or repacking is required.

On macOS arm64 the default build uses the internal NEON implementation
for 256- and 512-point Y and Z passes. Other lengths use RustFFT.
Expect small floating-point differences between FFT implementations.
See the [measured M1 results](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/m1/integrated.md) and
[acceptance criteria](../spec/operations/fft-plans.md#layout-and-mathematics).

See the [API examples](../docs/API.md#fourier-transforms), [workspace contract](../spec/operations/fft-plans.md),
[NumPy exchange with pooled chunks](../reference/README.md#fft-layout-exchange)
and [kernel benchmarks](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/README.md). Verify the host's
complete spectra, short final windows, shared inputs, pool balance and
peak memory with real I/O before switching defaults.

## Hessian, LoG and DoG

The request at StackProcessing `32760545` has an opt-in Float32
[plane implementation](../spec/operations/keypoints.md#hessian-log-and-dog).
Rebuild both libraries. See [F# calls](../bindings/dotnet/keypoints.fsx)
and [verification and timings](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/keypoints/README.md#scale-detectors).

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
and [measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/keypoints/README.md).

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

A common sign change of all three gradient components leaves their
products unchanged algebraically. Float32 FMA and fixed accumulation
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
performance baselines. [Local measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/clamp/README.md)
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

1. Use `Native.ConvolvePlaneInto` and `Native.ConvolveAxisPlaneInto` for UInt8, Int8, UInt16, Int16, Int32 and Float32. Store mathematical kernels in ZYX order with X fastest. The library indexes taps in reverse order. Start at +0 and perform one fused multiply-add per contributing tap in order. For Int32 use Float64 accumulation with exactly widened Float32 weights. Use Float32 accumulation for the other five types. Clip at physical edges with zero exterior and no renormalization. Fixed and axis calls with equivalent kernels must agree bit for bit. Preserve the distinction between full 3D kernels and separable passes.
2. Round ties to even and saturate once per output **after each pass**. Preserve typed intermediates. Update Int32 expectations when upgrading from 0.1.0. A unit tap now preserves 16,777,217. Three unit taps on [16,777,217, 1, −16,777,216] give 2 at the center. Check both fixed and axis calls with `bindings/dotnet/kernels.fsx`. Keep the existing overloads, clipped planes and workspace query. The [M1 measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/GENERIC_CONVOLUTION.md) quantify the Int32 precision cost. In the [full-range comparison](../reference/README.md#integer-plane-profiles), 40,224 of 43,896 fixed and 184,364 of 218,436 axis results differed from the local C++ build. Every differing Int32 result matched the scalar Float64 FMA check. Test downstream thresholds against the new standard before adoption.
3. Choose correlation for sampling-order stencils. For one-plane convolution, reverse those coefficients when preparing the kernel. Precision is independent of orientation.
4. Keep StackProcessing Gaussian zero-exterior, separable X → Y → Z with `Native.PlanGaussianAxis`. Validate every argument. Skip only identity axes, including ±0 sigma. Forward the original owner when all axes are disabled. Keep subsequent derivatives active. The reflected Z → Y → X Gaussian uses Float64 FMA and truncating integer stores for other consumers. Keep it separate.
5. Apply fused arithmetic to finite differences and Sobel according to the stencil specification. Use the positive ramp convention. Preserve component order, Float32 intermediate stores for mixed derivatives and trace order. Do not change unrelated vector, geometry or reduction arithmetic.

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
- Update the host's integration, requirements, results and delegation documents. Recommend which validated routes can become default. Keep the global backend switch and deletion of legacy code as separate rollout decisions until correctness, memory, performance and deployment checks support them. Report remaining blockers and untested platforms. For the subsequent FFT trial see [the XY and Z plan contract](../spec/operations/fft-plans.md) and [host example](../docs/API.md#fourier-transforms).
