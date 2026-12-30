# Drawing points, curves and surface meshes

Numerical API revision 9, ABI 3. Draw directly onto an existing plane or
volume. The caller chooses the initial contents and the replacement value.

## Coverage

Sample indices are pixel or voxel centers in unit spacing. Use global XY
or XYZ coordinates. Each sample covers the closed interval [i−½, i+½]
on each axis. Set every sample whose cell intersects a point, a closed
segment or a closed triangular face, including its interior. Include
contacts at endpoints, corners, edges and shared faces. In a 2×2 image
the segment from (0,0) to (1,1) therefore marks all four pixels.
A zero-length segment draws a point. A collapsed triangle draws its
remaining segment or point. A curve is the union of its explicit segments.
A mesh draws only its triangles. No implicit links, closing, solid fill,
antialiasing, blending or clearing. Overlapping hits store the same value.

Use finite Float64 coordinates with magnitude at most 2^52. Require
exclusive destination ends at most 2^52 so half-integer faces are
representable. Work in Float64 with inclusive comparisons and no
distance tolerance. Interpolate slab crossings in global coordinates.
Very close to a face, rounding an interpolated crossing onto that face
can include the adjacent cell. For fixed coordinates the result must
be independent of vertex order, partition and batching.

## Calls

* Rust imports `geometry::Draw`. Call `geometry.draw_into(value, dst)?`
  with a `ViewMut<T, 2>` or `ViewMut<T, 3>` and any Copy pixel value.
  Accept Point2 and Point3 with Float64 coordinates, Line and Curve
  of either, Triangle and SurfaceMesh of Float64, grid Point2 and Point3 of usize,
  CriticalPoint positions and borrowed primitive slices. For a tile,
  position the destination with `.at([z, y, x])?` or `.at([y, x])?`.
  A streamed XY plane in a volume has depth one and a global Z origin.
* Python `draw_into(primitives, value, out, *, origin=None)` returns
  the same writable C-contiguous YX or ZYX array. Supply contiguous
  native Float64 geometry of shape (D,), (N,D), (N,2,D) or (N,3,3)
  for a single point, points, segments or XYZ triangles. Use an optional
  integer XY or XYZ origin. Convert one scalar to the output dtype.
* .NET `Native.DrawInto<T>(primitives, shape, value, dst)` also accepts
  a Point2 or Point3 with integral nonnegative coordinates immediately after shape. Use ReadOnlySpan
  of Point2 or Line2 with Shape2, Point3, Line3 or Triangle with Shape3,
  and Span of T. Both bindings support signed and unsigned 8/16/32/64-bit
  integers and Float32/64. Python also supports Boolean masks.
* Private `cp_v1_draw` receives dimension, vertices per primitive,
  Float64 data, primitive count, depth, height, width, XYZ origin,
  sample bytes, a matching value pointer, destination and element count.
  Use depth one and Z zero for XY. Require exact active lengths.

## Ownership and acceptance

Validate the destination and all coordinates before mutation. Reject
unsupported ranks, shapes, types, lengths, layouts, overlap, nonfinite
coordinates and out-of-range origins. Empty lists and entirely exterior
geometry succeed without writing. Preserve all other values, row/plane
padding and unused Rust capacity. The caller supplies initialized storage
and retains every borrow through the synchronous call. Use constant
stack scratch and no heap allocations or image copies in the kernel.
No input halo, resident scene or sorting is required. The caller can
restrict each batch to potentially overlapping primitives.

Check integer and half-integer examples, one-ulp neighbors, tilted
triangles, thin lines, repeated points, both orientations, strided tiles,
singleton planes, guards and invalid late vertices. Compare to independent
cell intersection tests and check zero allocations.

## Z streaming and optional ordering

Drawing accepts arbitrary order. A layer extracted between Z and Z+1
in sample coordinates touches only those two planes. Submit each written
prefix directly to both depth-one targets, without sorting, collecting
the entire result or converting positions. After processing every batch
for this layer the caller may finalize Z if subsequent layers have lower
Z at least Z+1. Use the same rule for untransformed stationary points.
Clipping and transformations that move a point outside the source layer
require reconsidering this schedule. A layer's XY scan does not guarantee
ordering by the first touched Z plane.

For other batches, Rust's `geometry::ZOrder` provides `z_order()` and
`sort_by_z_in_place()` on primitive slices, XYZ curves and meshes. Both
return `ZSpan` with signed `first_plane`, exclusive `end_plane` and
`is_sorted`. An empty batch yields [0,0) and true. Include negative
planes in these geometric bounds. A batch that starts early can still
reach a later slab. Compute the largest end over all primitives.
The stable identity of tied records is irrelevant to overwriting one
value. Leave already sorted input alone. Otherwise reorder complete
primitives in place by first touched plane, with unstable ties, after
validating every coordinate. Never reorder vertices within a primitive.
The caller owns merging, retention and any associated metadata.

Python `z_order(primitives)` and `sort_by_z_in_place(primitives)`
return (first_plane, end_plane, is_sorted). .NET `Native.ZOrder` and
`Native.SortByZInPlace` return ZSpan. Both bindings additionally accept
the written prefix of their native stationary point array for drawing
and Z operations. Preserve the eigenvalues and kind with each position.
The private `cp_v1_z_order` takes the XYZ vertex count per record, buffer,
length, sort flag and three disjoint Int64 result slots. In both exports
zero vertices designates a critical point record. Require kind 0 to 4.
