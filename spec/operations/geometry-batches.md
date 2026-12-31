# Caller-owned geometry results

Rust geometry functions returning a list, curve or mesh allocate their
result. Add `_into` and supply a cursor and destination to bound the output.
Pairwise intersections also offer single-pair predicates and lazy iterators.

Start at zero, process exactly `dst[..batch.written]` and pass the returned
cursor with the same borrowed inputs and parameters until it is absent.
A continuation promises unexamined input. The final batch may be empty.
Each call is synchronous, uses constant stack space and allocates nothing.
A nonzero cursor must identify a candidate in the scan. Validate capacity,
shape and cursor before writes. An error encountered while evaluating
samples invalidates the current batch. Leave the unused suffix unchanged
on success. Concatenation must exactly reproduce the original order and
coordinates for every legal capacity. Never split a cell across batches.

| Rust geometry call | Candidate order | Minimum destination |
| --- | --- | --- |
| `src.extrema_into(first_cell, dst)` | [Supported subpixel cells](stationary.md) | 6 CriticalPoint records |
| `src.fast_extrema_into(kind, threshold, first_cell, dst)` | [Interior samples](keypoints.md#spatial-selection) | 1 Point3 of usize |
| `current.scale_extrema_into(lower, upper, contrast, first_cell, dst)` | Same at current scale | 1 Point3 of usize |
| `src.zero_lines_into(first_cell, dst)` | Measured XY squares | 2 Line records with Float64 XY endpoints |
| `src.zero_surface_into(first_cell, dst)` | Measured cubes | 12 Float64 triangles |
| `src.marching_tetrahedra_into(iso, first_cell, dst)` | Measured cubes | 12 Float64 triangles |
| `src.marching_tetrahedra_padded_into(iso, first_cell, dst)` | Cubes including virtual zero border | 12 Float64 triangles |
| `src.surface_caps_into(iso, first_cell, dst)` | Boundary squares in plane-pair order | 4 Float64 triangles |

Return `ExtremaBatch` for points, `MeshBatch` for curves and surfaces.
Their `next_cell` counts candidates from zero, X fastest, then Y, then Z.
For caps scan MinX, MaxX, MinY, MaxY per pair followed by MinZ on the first
and MaxZ on the last pair. Keep the existing plane and row APIs for streaming.
Use the same [contour](zero-geometry.md) and [surface](surface.md) numerics.

For Float64 primitive lists pass `(a, b, first_pair, dst)` to
`intersect_lines_into` (XY segments), `intersect_line_surface_into`
(XYZ segments and triangles) or `intersect_surfaces_into` (triangles).
Reserve at least one XY point, XYZ point or XYZ segment respectively.
Return `IntersectionBatch { written, next_pair }` with the right input
varying fastest, as in Python and .NET. Preserve duplicate hits.
For example two segments in each list give four candidate pairs.
With one output slot and a hit at pair 1, continue at pair 2.

For a fixed six-element destination, `View::hessian_at_into` and
`PlaneWindow::hessian_plane_at_into` accept the same inputs as the matrix-returning
functions followed by `&mut [f64; 6]` in XX, XY, XZ, YY, YZ, ZZ order.
Keep the existing binding signatures and numerical record layout.
