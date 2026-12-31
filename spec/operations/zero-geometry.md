# Zero sets, intersections and affine geometry

Rust, v0.2.0 development. These operations have independent mathematical
fixtures. See [surface.md](surface.md) for arbitrary levels and separate display caps.

## Samples and outputs

Use `types::Point2<T> { x, y }` and `Point3<T> { x, y, z }` in Cartesian
coordinates. Integer positions are sample centers. `Line<P> { a, b }` is
a closed finite segment. `Curve<P> { segments: Vec<Line<P>> }` can hold
disconnected pieces. `SurfaceMesh<T> { triangles: Vec<Triangle<T>> }`
stores explicit faces. No vertex welding, ordering along contours or
connectivity inference is implicit. This makes batches concatenable
without a global vertex map.

Use finite Scalar samples in contiguous local origin-zero YX or ZYX
views. Convert to Float64 before linear interpolation. Scan only cells
with all corners present, in array order. A singleton axis gives no cells.
Zero belongs to the nonnegative side. Emit only crossings between
negative and nonnegative values. Ignore isolated contacts that collapse
a segment or face. Plateaus have no internal crossings. Coincident
fragments can occur where an entire edge or face is zero. Use the same
nonnegative-to-negative edge order everywhere, with fraction
a/(a+abs(b)), scaling if the sum overflows. Do not apply a midpoint
cutoff to weak signals.

* `src.zero_lines() -> Result<Curve<Point2<f64>>>`.
  Split each XY square along its top-left to bottom-right diagonal.
  Visit the top-right then bottom-left triangle. This piecewise linear
  field agrees with the tetrahedral face split even at alternating signs.
* `zero_lines_rows_into([&[T];2], origin: Point2<f64>, dst: &mut [Line<Point2<f64>>]) -> Result<usize>`.
  Borrow two consecutive equal nonempty rows. Supply room for two
  segments per cell. For horizontal tiling share one column.
* `src.zero_surface() -> Result<SurfaceMesh<f64>>` uses the same
  six tetrahedra and winding as the padded routine.
* `zero_surface_plane_into([View<T,2>;2], origin: Point3<f64>, first_cell: usize, dst: &mut [Triangle<f64>]) -> Result<MeshBatch>`.
  Borrow equal consecutive planes. Start at zero and resume at next_cell
  in the (H−1)×(W−1) grid. Supply at least twelve faces. For no cells use
  cursor zero. Each row or plane pair starts at the given global lower
  sample position. Use integral origins with the region inside ±2^52.
  The caller owns overlap and visits each cell once.

Whole calls allocate only the result. Streaming writes the reported
prefix with constant stack storage. Reject layout, shape, cursor, origin
or capacity errors before writing. Discard a batch on nonfinite data
in a visited cell. Full and streamed outputs agree exactly.

## Intersections and transforms

* `geometry::intersect_lines(a,b)` returns a unique XY crossing of
  nonparallel segments. `intersect_line_triangle(line,face)` returns
  a transverse XYZ hit inside the closed triangle. Include endpoints.
* `intersect_triangles(a,b)` returns a positive-length XYZ segment for
  two nonparallel faces. Point contacts have no length. Zero-length
  segments, zero-area faces, collinear and coplanar cases yield None.
* `intersect_curves(&[Line], &[Line])`, `intersect_line_surface(line, &[Triangle])`
  and `intersect_surfaces(&[Triangle], &[Triangle])` yield lazy iterators
  over the corresponding hits, one per intersecting primitive pair in
  left-major order. Shared-edge hits may repeat. Stream slices directly.
  Worst case time is the product of the slice lengths, extra space O(1).
* Import `linear_algebra::Transform` for `.transform_in_place(rows)` on
  points, lines, triangles, curves, meshes and slices of these. Apply
  2×3 or 3×4 Cartesian affine rows with translation last to each vertex
  once. XYZ geometry also accepts a `Matrix3<f64>` directly, with zero
  translation. Retain list order and winding indices, including for reflections.
  No heap storage. Use a copy of a primitive to preserve the original.

Use Float64 geometry in representable image coordinates. Parallelism
and inclusion use floating-point predicates without a user-independent
distance tolerance. Near singularities and extreme ranges are outside
robust-predicate guarantees. Verify simple dyadic examples exactly,
oblique coordinates within 1e−12 at unit scale, and check storage guards
and allocation counts. For example, samples −1 and 3 along X on both
rows give two segments meeting at (0.25, 0.25).
