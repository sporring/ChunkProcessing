# Isosurface extraction and area

The behavioral reference is StackProcessing `08fa6071`, `StackMesh.fs`
(lines 31–219, MPL-2.0). Its DSL name is `marchingCubes`. It subdivides
each cell into six tetrahedra. This is a different triangulation from
the classic marching cubes lookup table. This contract does not cover
qim3d's preprocessing, vertex welding or external mesh formats.

## Open surfaces and optional visualization caps

Revision 7 adds two independent operations. Both use the interior samples
of the same finite field. Neither introduces an exterior sample. A surface
terminates at the centers of the outermost samples. See also
[zero sets](zero-geometry.md). For example a 2×2×2 field with left value
−1 and right value 3 at level zero yields a unit square at X=0.25. Its
caps enclose the positive portion with additional area 4.

* `src.marching_tetrahedra(iso)` returns the measured triangles.
  `marching_tetrahedra_plane_into([lower,upper], origin, iso, first_cell, dst)`
  borrows two consecutive aligned planes. Use the zero-surface batching
  contract for every finite level. Interpolate from the inside endpoint
  without a midpoint cutoff. Halve values before subtraction on overflow.
  Orient the faces outward from the region ≥ iso. Drop collapsed triangles.
* `src.surface_caps(iso)` returns just the extra triangles for
  display. Clip the two oriented triangles of each boundary square against
  value ≥ iso and triangulate the remaining polygon. Use the same diagonals
  and edge interpolation as the interior. All-inside data therefore yields
  a box, all-outside data yields nothing. Volumes with a singleton dimension
  have no 3D cells or caps. These operations do not repair arbitrary meshes.
  Tangencies, plateaus exactly on the level and nonmanifold fields can
  yield coincident faces. No manifold guarantee applies in those cases.
* `surface_caps_plane_into([lower,upper], origin, iso, face, first_cell, dst)`
  visits one physical boundary strip. For each adjacent Z pair use
  `SurfaceFace::{MinX,MaxX,MinY,MaxY}` in that order. Add MinZ on the
  first pair and MaxZ on the last. For tiles use only global boundaries.
  Count cells along Y on X faces, X on Y faces and in YX scan order on Z
  faces. Restart at zero for each face. Allow at least four triangles.
  Never include these triangles in measured area by default.
* .NET `Native.MarchingTetrahedraPlaneInto<T>(shape,lower,upper,origin,iso,firstCell,dst)`
  and `Native.SurfaceCapsPlaneInto<T>(shape,lower,upper,origin,iso,face,firstCell,dst)`
  use the same active spans, integral lower origin and nullable continuation.
  Use numerical revision 7 with ABI 3. Preserve the revision 6 native entry
  separately for explicit padded comparisons.
* Test directed edge cancellation on all 256 binary cubes. Check empty
  regions, oblique cuts, resumed batches, orientation and independent areas.

## Explicit padded reference operation

- `types::Triangle<T> { a: Point3<T>, b: Point3<T>, c: Point3<T> }`
  stores three ordered XYZ vertices. The same type is exported at the root.
- `src.marching_tetrahedra_padded(iso: f64) -> Result<Vec<Triangle<f64>>>`.
  Supply a contiguous, origin-zero ZYX volume. Visit all consecutive plane
  pairs in order, including a virtual zero plane before and after the image.
  Allocate only the growing result. A 1×1×1 sample at 1 with iso 0.5
  produces a closed surface of 24 triangles.
- `geometry::marching_tetrahedra_padded_plane_into(planes: [Option<View<T,2>>;2],
  origins: [Point3<f64>;2], iso: f64, first_cell: usize, dst: &mut [Triangle<f64>])
  -> Result<MeshBatch>`. Each supplied plane is contiguous at local origin
  zero, with the same YX shape. Use None for one physical exterior plane.
  Supply both global origins, including the exterior one. Origins are
  integral XYZ indices. Validate the entire one-sample-padded coordinate
  range within ±2^52. Unlike the F# reference, reject unequal extents
  instead of cropping and borrow both planes directly.
- Start at cell zero. Each cell belongs to a single plane pair. Within
  the pair scan padded cells in YX order from (-1,-1) through (W−1,H−1)
  in XY. Require first_cell < (H+1)(W+1). The minimum batch capacity
  is 12 triangles, the maximum emitted by one cell. Write whole cells
  to the prefix `dst[..batch.written]`. Resume with `batch.next_cell`
  and the same inputs until None. No implicit state, heap allocation,
  padding image or cross-call borrow. Validate shape, layout, parameters,
  cursor and capacity before writing. Discard a failed batch on data errors.
- [`triangles.surface_area(spacing)`](measures.md) with `geometry::SurfaceArea` in scope
  sums half the Euclidean norms of the edge cross products using positive
  finite XYZ spacing. Subtract positions before scaling the edges to
  reduce sensitivity to translation. Require finite vertices and representable
  arithmetic. Empty input gives zero. The caller combines batch areas.

## Padded numerical contract

Accept the eight Scalar pixel types. Convert each corner to Float64 in
registers. Reject nonfinite samples or isovalues. Outside XY use zero.
Number the lower face (0,0), (1,0), (1,1), (0,1) and the upper face
likewise. Visit 0516, 0126, 0236, 0376, 0746, 0456 in that order.
Inside is value ≥ iso. Keep input order within each side. Interpolate
a crossing from p to q with t = clamp((iso−p.value)/(q.value−p.value),0,1).
Use the midpoint for differences below 1e−12 in magnitude. Halve the
three values before division if subtracting finite endpoints overflows.
Evaluate each coordinate as p+t(q−p) without contraction.

For one inside vertex, emit its crossings with the three outside vertices.
For one outside, start there and swap the last two crossings. For two
inside, name the crossing from inside i to outside j as ij. Emit
(00,10,11) then (00,11,01). Keep ties, repeated vertices, degenerate
triangles and the reference winding. Skip uniform cells. Require equal
triangle order and coordinates across batch capacities and volume versus
plane calls. Check area against independent axis-aligned examples and a
translated oblique triangle to relative tolerance 1e−12.

## Padded StackProcessing comparison

ABI 3, native and .NET numerical revision 6. Python keeps its existing
revision 5 contract. `Native.MarchingTetrahedraPaddedPlaneInto<T>(shape, lower,
upper, lowerOrigin, upperOrigin, iso, firstCell, dst)` borrows active
typed spans. Empty means the corresponding exterior plane. Return
`MeshBatch(Written, NextCell)`, with a nullable UInt64 cursor.
`Native.SurfaceArea(triangles, xUnit, yUnit, zUnit)` uses the written
prefix. All triangle storage is caller-owned (72 bytes per triangle).
Keep input spans and origins live during each synchronous call. Writable
ranges must be disjoint from all other active ranges. No managed
image, per-triangle interop, retained pointer or heap workspace.
