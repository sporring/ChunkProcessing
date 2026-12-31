# Ball morphology

## Rust interface

Construct a filled integer Euclidean ball with `Ball::new(radius)?` for
0..=32. The default is exact. Use `ball.approximate()` to select the
directional algorithm with the Jensen parameters. It returns a copy and
preserves the radius and XY selection. Query scratch and passes on the
same selection used for computation.
Neither changes algorithm with CPU, storage or budget. Call `.xy()` for an
explicit disk or projected approximation on each slice. The default is 3D,
including when depth is one.

```rust
let ball = Ball::new(3)?.approximate();
ball.open(src, dst)?;
```

The same geometry works across types. Dense `View<T,3>` to `ViewMut<T,3>`
takes the same `GreySample` types, total ordering, differences and shortcuts
as Rectangle (minimum, maximum, erode, dilate, open, close and both top hats).
Use `apply(src, op, dst)` for a dynamic operation or
`apply_with_workspace(src, op, work, dst)` for a pooled buffer. Maximum uses the
unreflected offsets of minimum. Dilation reflects them. No median.
All passes have constant zero exterior. A single pass needs no scratch.
Multiple resident passes alternate the destination with one caller-provided
volume of T. Radius zero copies (top hats subtract the identity).

For masks, `ball.apply_packed_with_workspace(src, filter, work, dst)`
takes packed `BinaryView<3>` and `BinaryViewMut<3>` with matching pixel shapes.
The ball describes the footprint independently of the volume. `packed_workspace_len(filter, shape)`
counts words for a logical `Shape<3>`. The same zero or one volume rule applies. For bounded streaming
iterate `ball.passes(filter)` in order. Each pair gives a BinaryOp and a
BallPass. Use `pass.input_range(op, depth, z)` to borrow consecutive planes,
then `pass.apply(src, op, z, dst)` for either canonical 0/1 bytes or
packed bits with [matching storage](binary-images.md). The low-level
`ball.decompose()` gives the forward sequence of elements. Reverse the sequence
for erosion. Radius zero gives an empty sequence. No pass allocates.

For compound binary filters, `ball.branches(op: BinaryDifference)` returns
`(left, right, ball)`. Apply each specified filter to the original mask
using the returned ball. A missing filter means use the original mask.
Combine the masks with `Logic::Difference` (left AND NOT right).
White top hat subtracts the opening from the original, black top hat
subtracts the original from the closing, and gradient subtracts the erosion
from the dilation. Contour subtracts a radius-one erosion from the original,
preserving the chosen axes and algorithm.

For resident input, borrow the full volume once per pass and index planes
directly without constructing a descriptor table per output. Share the
packed plane computation with streamed calls. Each streamed call validates
only the required padding and support before mutation. The resident call
validates external padding once before its first write.

## Numerical contract

Exact offsets satisfy dx² + dy² + dz² ≤ r². Use dz = 0 for XY.
At radius one a central impulse yields seven samples in 3D, five in XY.
Each exact stage uses one pass and at most 2r+1 borrowed planes. Evaluate
integer offsets without a materialized footprint. No floating cutoff.

For zonohedral dilation use the signed XYZ directions in table order (axes,
face diagonals, body diagonals), skipping lengths below two. Sample p + t d
for −floor((L−1)/2) ≤ t ≤ floor(L/2). Erosion visits the lines in reverse
order and samples p − t d. Reverse the Z support too. Open is erosion then
dilation, close is dilation then erosion. Clip to the original domain and
read exterior zero at every pass, including erosion. This boundary condition
can remove foreground in a closing at the frame. Do not promise infinite-domain
identities there.

The approximate radius-one dilation of a central 3³ impulse covers x,z in
{0,1} and y in {1,2}. Erosion of a full 3³ leaves x,z in {1,2} and y in
{0,1}. Even lengths can give a half-grid anchor. The former same-sign
composition moved a centered 5³ block by (−1,+1,−1) in XYZ on every opening.
The corrected opening and closing must leave that interior block in place,
including repeated application. Compare packed and byte paths at word seams,
physical boundaries and uneven partitions. Compare exact results with
independent squared-distance enumeration and the approximation with
independent directional votes. The [packed form](binary-images.md) uses
zero high padding. No buffer is retained after return.

## Region and memory contract

Use `line.dilate(src, z, dst)` or `line.erode(src, z, dst)` for a known
binary operation. A dynamic pass uses the same kernel and storage.
Rust `BallPass::apply(&self, src: BinaryPlaneWindow, op: BinaryOp, z: usize, dst: BinaryViewMut<2>) -> Result<(), ImageError>` accepts a [retained interval](../windows.md#full-xy-plane-windows). Query `line.input_range(op, depth, z)` for the minimum required input.

Given an output plane z, take the minimum and maximum of the two endpoint offsets along Z. Add them to z, clip to the image and select that ordered range of full XY planes. A radius-one Z dilation needs z and z+1. Its erosion needs z−1 and z. A negative Z direction can need a preceding plane instead. Never substitute zero at a chunk seam. Reject zero extents, overflow, invalid z, missing planes or wrong lengths before writing. The caller supplies canonical mask bytes and disjoint output. Validate structure without rescanning mask values on every pass.

For consecutive outputs the host can retain overlapping planes and release them at last use. Each pass requires at most L input planes per line and one destination for a single output, with one input for purely XY directions. The kernel uses no heap scratch. Budget the union of live owners across **all** passes, including required intermediate planes, queues, workers and shared references. A full volume per pass is suitable only for tiny conformance tests. Do not copy the center and halo into a temporary image.

## Evidence

Use [shared cases](../../tests/fixtures/binary-morphology.json) for Rust and .NET. The [F# checker](../../reference/stackprocessing/morphology.fsx) can check a matching StackProcessing build separately. Each row is an integer with bit x representing column x, in increasing Z then Y order. Dilation starts from a central impulse. Erosion starts from all foreground with an optional zero at `hole_zyx`. Compare every row of each result. Exercise independent borrowed planes, validation before mutation, directional halos and radius bounds. Keep StackProcessing as an explicit reference refresh, outside routine Rust tests.

The [Rust tests](../../crates/chunkprocessing/tests/binary_morphology.rs) also isolate a radius-two Z pass. Its four offsets [−1,0,1,2] make an impulse at z = 3 visible at outputs 1 through 4. Use the same borrowed plane interface for a dense allocation, every two-way split and three uneven chunks. For the radius-one forward dilation pass a lone plane suffices at the last Z position. The same window at an interior position fails without touching the destination.

The reference attributes its parameters to Gorpho/pygorpho and Jensen et al., *Zonohedral Approximation of Spherical Structuring Element for Volumetric Morphology* (SCIA 2019). See [third-party notices](../../THIRD_PARTY_NOTICES.md).

## Composition and .NET contract

`ball.passes(filter)` emits Dilate, Erode, Open (erosion then dilation) or Close (reverse). Radius zero is identity for all four. No allocation. The host can run each stage as soon as its last required input arrives.

`Native.BinaryPlan(BinaryFilter.Open, 3u)` returns a reusable array of BinaryPass. For each pass, `pass.InputRange(depth,z)` returns (first,count) clipped to physical ends. Supply that exact span to `pass.ApplyInto(depth,height,width,z,planes,output)` using the existing Plane and Span<byte> conventions. Empty plan forwards the source. Never combine passes into a single larger halo at physical edges.

For erosion the managed caller reverses the line indices and swaps before/after. The native line call reflects the offsets. Pair wrapper and binary from the same build. The private C header defines cp_v1_binary_plan(radius,plan,len) with exactly 27 bytes (line count, then up to thirteen pairs of lower and upper Z reach, unused pairs zero). cp_v1_binary_line takes radius, zero-based line index, erosion flag (0 dilation, 1 erosion), depth, height, width, output Z, cp_plane_u8 pointer and count, output pointer and length. At most 14 independent planes. Validate radius, index, dimensions, flag, coverage, active lengths, alignment and aliasing before writing. Standard v1 status and lifetime rules apply. Host must keep canonical masks, cancel between calls and release delayed planes even on failure. For consecutive outputs a ring of min(depth,1+lower+upper) input planes per pass suffices. Allocate no image in the adapter.

## Explicit XY projection (development sources)

Use Rust `Ball::new(radius)?.approximate().xy().passes(filter)` or .NET
`Native.BinaryPlanXY(filter, radius)` to run a slice independently. Use
the same pass methods and global Z as for the 3D plan. Every pass needs
exactly that plane, even inside a deeper dataset. Only an explicit
plan choice selects XY. The ordinary 3D plan retains zero exterior in Z
even at depth one.

Define XY by repeating the slice indefinitely through Z, then taking
the central output. With identical planes, each intermediate remains
constant through Z. Equivalently project each XYZ line to (dx,dy,0),
omitting only pure Z lines. Keep duplicate directions, signed order,
lengths, even anchors, radius limits and per-pass zero XY exterior.
This is the projection of the existing approximation, not an exact
Euclidean disk. At radius one dilation uses +X then −Y and erosion uses +Y then −X. An
all-one 3 × 3 plane erodes to ones in columns 1–2 of rows 0–1,
whereas the 3D erosion at depth one leaves no foreground. Radius
three has six XY passes per operation, radius five has twelve.
No extra pixel workspace, retained owner or synthesized halo.

The private `cp_v1_binary_plan_xy(radius, plan, 13)` returns a count
then up to twelve opaque byte indices for either existing line entry
point, with unused bytes zero. Indices 128 through 139 select projected
passes when present. Original 3D indices and signatures are unchanged.
Validate the requested pass against its radius before mutation.
Test all radii against a repeated-plane reference for both encodings.

## Source organization

A ball, rectangle or arbitrary footprint specifies the neighbors used by
a filter. Keep these structuring elements and their numerical passes in
`src/morphology`, including byte and packed ball operations. The
storage views in `types/binary.rs` are shared with other binary operations.
Import `Ball` and `Rectangle` from `chunkprocessing::morphology`. The module also exposes
`Boundary` for the same boundary rules used by Gaussian and Sobel filters.
