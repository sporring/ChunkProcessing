# Binary erosion and dilation

**Initial contract.** Match StackProcessing's separable zonohedral approximation of a 3D ball. Keep pass composition, chunk retention and scheduling in the host. The Rust prototype supplies the ordered line plan and a synchronous operation on one output plane per pass.

## Client behavior

The reference is [StackBinaryMorphology.fs](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackBinaryMorphology.fs#L38) via binaryDilate and binaryErode. Input and output are canonical UInt8 masks (0 or 1) with identical spatial dimensions. Preserve X-fastest layout. Radius zero is identity with no passes. Radii 1–32 select the reference coefficients. Reject larger radii before execution.

qim3d 1.7.0 morphology.dilate and erode are grayscale operations with user footprints and SciPy options. Keep them on their existing route. Neither a dense spherical footprint nor a centered 3 × 3 × 3 maximum has this contract.

## Numerical contract

Read the three lengths for the radius. Apply the reference directions in order, first three axes, then six face diagonals, then four body diagonals. Skip lengths below two. For both operations sample at `p + t d` for direction d in XYZ order. For length L, t runs from `−floor((L−1)/2)` through `floor(L/2)` inclusive. Combine bytes with OR for dilation and AND for erosion. Use exterior zero at **each** pass. Restrict each intermediate to the original domain. Keep sign, order and even-length anchor unchanged.

Radius one uses lengths (2,0,0) in directions +X, −Y and +Z. A central impulse on a 3³ grid dilates to x in {0,1}, y in {1,2}, z in {0,1}. Eroding an all-one 3³ grid leaves that same set. Radius three uses (3,0,2) and seven passes. Radius five uses (3,2,2) and all thirteen.

The [packed form](binary-images.md) uses these same passes with a logical
width independent of the row pitch. It also exposes a resident ZYX plan.

## Region and memory contract

Rust `BinaryLine::apply_into(&self, op: BinaryOp, src: PlaneWindow<u8>, z: usize, dst: &mut [u8]) -> Result<(), MorphologyError>` accepts a [retained interval](../windows.md#full-xy-plane-windows). Query `line.input_range(depth, z)` for the minimum required input.

Given an output plane z, take the minimum and maximum of the two endpoint offsets along Z. Add them to z, clip to the image and select that ordered range of full XY planes. A radius-one Z pass needs z and z+1. A negative Z direction can need a preceding plane instead. Never substitute zero at a chunk seam. Reject zero extents, overflow, invalid z, missing planes or wrong lengths before writing. The caller supplies canonical mask bytes and disjoint output. Validate structure without rescanning mask values on every pass.

For consecutive outputs the host can retain overlapping planes and release them at last use. Each pass requires at most L input planes and one destination for a single output, with one input for purely XY directions. The kernel uses no heap scratch. Budget the union of live owners across **all** passes, including required intermediate planes, queues, workers and shared references. A full volume per pass is suitable only for tiny conformance tests. Do not copy the center and halo into a temporary image.

## Evidence

Use [shared cases](../../tests/fixtures/binary-morphology.json) and the [F# checker](../../reference/stackprocessing/morphology.fsx). Each row is an integer with bit x representing column x, in increasing Z then Y order. Dilation starts from a central impulse. Erosion starts from all foreground with an optional zero at `hole_zyx`. Compare every row of each result. Exercise independent borrowed planes, validation before mutation, directional halos and radius bounds. Keep StackProcessing as an explicit reference refresh, outside routine Rust tests.

The [Rust tests](../../crates/chunkprocessing/tests/binary_morphology.rs) also isolate a radius-two Z pass. Its four offsets [−1,0,1,2] make an impulse at z = 3 visible at outputs 1 through 4. Use the same borrowed plane interface for a dense allocation, every two-way split and three uneven chunks. For the radius-one forward pass a lone plane suffices at the last Z position. The same window at an interior position fails without touching the destination.

The reference attributes its parameters to Gorpho/pygorpho and Jensen et al., *Zonohedral Approximation of Spherical Structuring Element for Volumetric Morphology* (SCIA 2019). See [third-party notices](../../THIRD_PARTY_NOTICES.md).

## Composition and .NET contract

`binary_plan(op: BinaryFilter, radius: u32) -> Result<impl Iterator<Item=(BinaryOp,BinaryLine)>, MorphologyError>` emits Dilate, Erode, Open (erosion then dilation) or Close (reverse). Radius zero is identity for all four. No allocation. The host can run each stage as soon as its last required input arrives.

`Native.BinaryPlan(BinaryFilter.Open, 3u)` returns a reusable array of BinaryPass. For each pass, `pass.InputRange(depth,z)` returns (first,count) clipped to physical ends. Supply that exact span to `pass.ApplyInto(depth,height,width,z,planes,output)` using the existing Plane and Span<byte> conventions. Empty plan forwards the source. Never combine passes into a single larger halo at physical edges.

The private C header defines cp_v1_binary_plan(radius,plan,len) with exactly 27 bytes (line count, then up to thirteen pairs of lower and upper Z reach, unused pairs zero). cp_v1_binary_line takes radius, zero-based line index, erosion flag (0 dilation, 1 erosion), depth, height, width, output Z, cp_plane_u8 pointer and count, output pointer and length. At most 14 independent planes. Validate radius, index, dimensions, flag, coverage, active lengths, alignment and aliasing before writing. Standard v1 status and lifetime rules apply. Host must keep canonical masks, cancel between calls and release delayed planes even on failure. For consecutive outputs a ring of min(depth,1+lower+upper) input planes per pass suffices. Allocate no image in the adapter.

## Explicit XY projection (development sources)

Use Rust `binary_plan_xy(filter, radius)` or .NET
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
Euclidean disk. At radius one the two passes are +X then −Y. An
all-one 3 × 3 plane erodes to ones in columns 0–1 of rows 1–2,
whereas the 3D erosion at depth one leaves no foreground. Radius
three has six XY passes per operation, radius five has twelve.
No extra pixel workspace, retained owner or synthesized halo.

The private `cp_v1_binary_plan_xy(radius, plan, 13)` returns a count
then up to twelve opaque byte indices for either existing line entry
point, with unused bytes zero. Indices 128 through 139 select projected
passes when present. Original 3D indices and signatures are unchanged.
Validate the requested pass against its radius before mutation.
Test all radii against a repeated-plane reference for both encodings.
