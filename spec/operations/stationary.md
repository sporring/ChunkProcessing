# Subpixel extrema and stationary points

Rust and numerical binding revision 8, ABI 3. This detector operates
directly on a scalar response or intensity image. No threshold, smoothing,
surface generation or discrete peak test precedes the solve.

## Definition

Accept the eight Scalar dtypes (signed and unsigned 8–32 bits, Float32
and Float64). Work in Float64 with unit sample spacing. Int64 and UInt64
could lose adjacent differences. All accessed samples and intermediate
derivatives must be finite. Use the centered `derivatives::Partial` stencil
(positive minus negative neighbor)/2 and the three-point second difference.
Evaluate mixed derivatives by centered first differences in each axis.
These have the same coefficients as the direct gradient and Hessian paths,
with no intermediate Float32 stores.

Search cells with a full one-sample stencil at all eight corners. Each
axis of length n has n−3 eligible cells if n≥4, starting at 1. Smaller
images give empty lists. Require axis lengths at most 2^52 for global Float64 coordinates. No exterior data. Visit in ZYX scan order and
split each cube as in [surface.md](surface.md). Reject cells or tetrahedra
when a gradient component cannot cross zero. In each remaining tetrahedron
interpolate the three partials affinely and solve for their simultaneous
zero using a row-scaled, pivoted 3×3 solve. This interpolation is piecewise
linear and can find several roots in a cell. It defines a different field
from independent trilinear interpolation. Skip singular systems including
constant fields and unresolved lines of zeros. Skip normalized pivots at
or below 128 Float64 epsilons. Accept barycentric coordinates within
256 epsilons of the closed simplex, snap face ties, and check the scaled
residual to 2048 epsilons. Collapse coincident tetrahedron hits within
2048 epsilons in one cell. A cell owns its lower faces and excludes its
upper faces except at the last supported sample. Process each Z layer once.

Resample the six centered Hessian entries from the source at the root
using the same tetrahedral interpolation. This Hessian is a separate
curvature estimate, independent of the generally nonsymmetric affine
gradient Jacobian. Diagonalize with the scaled symmetric Jacobi solver.
Report `CriticalPoint { position: Point3<f64>, eigenvalues: [f64;3], kind: CriticalKind }`
in XYZ, descending eigenvalues. All negative means Maximum (1), all
positive Minimum (2), mixed signs Saddle (3). A value within 128 epsilons
times the largest absolute eigenvalue of zero gives Degenerate (4).
Unknown (0) is reserved for an unspecified search polarity. It is never
an output. A zero eigenvalue takes precedence even with mixed signs.
This classification is local to the sampled field. It does not certify
a continuous physical extremum or exclude noise.

## Interfaces

* `src.extrema()` returns a Vec of critical points. Example
  `(x−1.25)²+2(y−1.5)²+3(z−1.75)²` on 4³ gives one minimum at
  (1.25,1.5,1.75) with eigenvalues (6,4,2).
* `src.extrema_into(first_cell, dst)` uses the full contiguous origin-zero
  view with a global cell cursor. `src.extrema_plane_into(z, first_cell, dst)`
  uses a PlaneWindow at lower cell Z, with planes z−1 through z+2 and a
  layer-local cursor. Start at zero, consume the written prefix and resume
  at next_cell until absent. Supply room for six hits minimum. Only whole
  cells are emitted. No heap storage apart from the optional result list.
  Discard failed batches on data errors. Check shape, coverage, cursor,
  storage and aliases before writes.
* `src.hessian_at(point)` and `src.hessian_plane_at(point)`
  return one symmetric XYZ matrix from the original field. Same interior
  domain, upper endpoint ownership and four-plane support as extraction.
* `matrix.determinant()` and `matrix.trace()` evaluate one
  real 3×3 matrix or SymmetricMatrix3 in Float64. Use representable
  products and sums. No conditioning threshold or implicit inversion.
* `fast_extrema` and `fast_extrema_plane_into` retain the threshold and
  26-neighbor rules. Discrete `scale_extrema` remains a separate spatial
  and scale comparison. No scale interpolation is implied.

## Bindings and evidence

Python `extrema_into(src, out, first_cell=0)` returns (written, next_cell).
Python `window.extrema_into(z, out, first_cell=0)` and `window.hessian_at(point)`
borrow the same four planes, including across slab seams.
Use `critical_point_dtype()` for records (position XYZ, eigenvalues, kind).
.NET `Native.ExtremaInto<T>` and `ExtremaPlaneInto<T>` return written
count and nullable cursor. Both bindings support Hessian sampling,
determinant and trace. The native record stores six doubles and a UInt64.
Batch intersections use left-major primitive-pair cursors. The result
prefix contains float64 XY points for 2D segments, XYZ points for segment
against triangle and XYZ segments for two triangle lists. Empty input
is allowed. Use distinct outputs. Affine maps overwrite contiguous XY
or XYZ vertices in place with a disjoint 2×3 or 3×4 row table. Lines,
curves and faces use the same vertex layout. See [intersection and
transformation rules](zero-geometry.md). All calls are synchronous.

Check separable and mixed quadratic fields, repeated and mixed-sign
eigenvalues, tiny scaling, ties at lattice and seam points, rank deficiency,
invalid support and nonfinite inputs. Require positions, Hessians and
eigenvalues within 1e−12 on well-conditioned unit examples. Require exact
agreement across traversal partitions and unchanged guards. No heap
allocations in the streaming kernels.
