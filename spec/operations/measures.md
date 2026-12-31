# Physical lengths, areas and binary volumes

Use finite, strictly positive Float64 sample spacing in Cartesian XY or
XYZ order. Each component is the physical distance between adjacent sample
centers, in a common unit. Supply ones for index-space measurements.
Spacing is mandatory, including for empty lists. Image shapes remain ZYX.

## Rust

| Receiver | Call | Measure |
| --- | --- | --- |
| `Line<Point2<f64>>`, `Curve<Point2<f64>>` | `.length([dx,dy])` | Euclidean XY length |
| `Line<Point3<f64>>`, `Curve<Point3<f64>>` | `.length([dx,dy,dz])` | Euclidean XYZ length |
| `Triangle<f64>`, `SurfaceMesh<f64>` | `.surface_area([dx,dy,dz])` | Unsigned area of the supplied faces |
| `BinaryView<3>` | `.volume([dx,dy,dz])` | Foreground voxel count times voxel volume |

Return `Result<f64, ImageError>`. Import `geometry::Length` or
`geometry::SurfaceArea` for the same methods on borrowed slices. Use the
written prefix of a streaming batch. Owned geometry borrows its records.
The previous Rust free function for triangle area becomes a method.

Subtract endpoints before scaling each component. Use Float64 hypot
for lengths and half the norm of the cross product of scaled edges for
triangle areas. Retain the existing face arithmetic and summation order.
Sum the explicit primitives in input order. Include duplicates. No implicit
connections or caps. Reversing a line or triangle preserves the unsigned
measure within Float64 precision. Empty batches and collapsed primitives
contribute zero. Reject nonfinite vertices, invalid spacing and nonfinite
results as Kernel errors. Require representable intermediate differences,
scaled edges and cross products. Summing streamed batches can change the
last bits. Use absolute or relative tolerance 1e-12 on small ordinary cases.

Volume uses the existing exact UInt64 foreground count. Nonzero bytes
are foreground. Packed rows require zero high padding. Each selected
sample contributes one entire voxel, including on the image boundary.
A zero count returns zero even at extreme finite spacings. The Float64
conversion can round counts above 2^53. For an exact streamed count, add
integer counts before applying spacing. No geometry reconstruction or
fractional coverage is inferred from a mask.

## Bindings

Numerical API revision 10, ABI 3. Python `length(lines, spacing)` accepts
contiguous Float64 (2,D) or (N,2,D), D = 2 or 3. `surface_area(triangles,
spacing)` accepts (3,3) or (N,3,3). `volume(mask, spacing)` accepts a
contiguous ZYX Boolean or UInt8 array or a rank-three PackedMask.
.NET uses `Native.Length` on Line2, Line3 or matching ReadOnlySpan,
`Native.SurfaceArea` on Triangle or ReadOnlySpan of Triangle and
`Native.Volume` on a byte or packed UInt64 ReadOnlySpan with Shape3.
Supply Point2 or Point3 spacing last. Preserve the existing .NET
three-scalar SurfaceArea call. Native exports are cp_v1_length,
cp_v1_surface_area and cp_v1_binary_volume. Each call synchronously
borrows active buffers, requires no heap scratch, and returns one scalar.
Reject mismatched dimensions, invalid lengths or output overlap before
writing the result.

## Hand checks

The XY displacement (3,2) at spacing (1,2) has length 5. The XYZ
displacement (1,2,2) at (2,1.5,3) has length 7. A unit XY right triangle
at (2,3,5) has area 3. Three foreground voxels at (2,3,5) have volume 90.
