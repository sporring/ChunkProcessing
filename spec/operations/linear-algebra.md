# Cartesian vectors, matrices and principal components

Use XYZ component order regardless of image indexing. In Rust, a
`Vector3([x, y, z])` wraps three components and `Matrix3([[...], [...], [...]])`
wraps three rows. Both have the layout of their arrays. A component can be a
number or a borrowed buffer. Never repack images. Each component of a field
has the same active length, checked before writing. The vector methods accept empty fields. The standalone
outer product requires at least one sample. The operations are synchronous and use constant local storage except
for PCA. Python and .NET keep their existing signatures.

* On a Float32 vector field use `v.magnitude_into(dst)`,
  `v.squared_magnitude_into(dst)`, `v.project_into(basis, dst)`,
  `v.dot_into(reference, dst)`, `v.cross_into(reference, dst)` or
  `v.angle_into(reference, dst)`. A basis is a Matrix3 of Float32 rows,
  a reference is one finite Vector3, and vector destinations are Vector3
  groups of writable slices. Keep the existing arithmetic and near-zero
  rules. Use `a.cross_fields_into(b, dst)` for two varying fields. Keep
  [outer_product3_into](cpu-extension.md) as a free vector-to-matrix operation.
* `types::Affine2` and `types::Affine3` hold a Float64 `linear` matrix and
  `translation` in XY or XYZ order. Use `matrix.with_translation(offset)`,
  `Affine2::from_rows([[a,b,tx],[c,d,ty]])` or the three-row XYZ equivalent.
  `into_rows()` reverses the conversion. For general and symmetric Float64
  matrices, `matrix.transform(point)` returns A×p. `map.transform(point)` returns
  A×p + t. `map.inverse()?` returns A⁻¹ and −A⁻¹t, rejecting singular,
  nonfinite or unrepresentable inverses. Preserve the existing order of
  products and additions in 3D. `Transform::transform_in_place` and the
  Cartesian affine resamplers accept an affine map, augmented rows or
  a general or symmetric matrix (zero translation). The separate
  array-coordinate `Mapping::Affine` takes ZYX rows for Python sampling.
* Both affine types construct Cartesian maps in Float64. For dimension N,
  `translate(offset)` adds N offsets and `scale(factors)` multiplies each
  coordinate independently. Use finite components. Zero scale collapses
  an axis and the resulting map has no inverse. `shear(slopes)?` returns
  I + slopes, with finite N×N coefficients, zero diagonal, output rows and
  input columns. All terms use the original coordinates simultaneously.
  Combined shears can be singular. `mirror(normal)?` reflects in the line
  or plane perpendicular to the normal, using I − 2nnᵀ for unit n.
  `Affine2::rotate(radians)?` rotates positive X towards Y for positive
  angles. `Affine3::rotate(axis, radians)?` uses the right-hand rule.
  Normalize finite nonzero directions after scaling by their largest
  absolute component. Reject zero directions, invalid slopes and nonfinite
  angles with `ImageError::Kernel`. Quarter turns at ±π/2 and half turns at
  ±π around coordinate axes must preserve integer grids exactly.
  All linear constructors act about the origin. `a.then(b)` applies a first
  and b second. For maps (A,t) and (B,u) this gives (BA, Bt + u).
  Translate explicitly to change the origin. Composition rounds Float64
  coefficients once at construction and can differ from applying two maps
  separately.
  Assume representable intermediate products and sums. No heap storage.
  Check inverse round trips and orthogonality within 1e−14 on unit inputs.
  `Mapping::from(map)` converts XYZ to ZYX once, preserving Z for a planar
  map. The caller supplies the output-to-input direction.
* For Matrix2, Matrix3 and their symmetric counterparts, `m.trace()` and `m.determinant()`
  return Float64 scalars. For borrowed fields, `m.trace_into(dst)` and
  `m.determinant_into(dst)` write one Float64 per sample with the same
  diagonal sum and cofactor arithmetic. Validate even unused field lengths.
  IEEE exceptional values follow the operations on the entries used.
* `s.eigen()` on one finite symmetric Float64 matrix returns descending
  eigenvalues and a Matrix2 or Matrix3 of corresponding unit rows by value. Batched
  Float32 fields use [the batched eigensolver](batched-eigen.md).
* `linear_algebra::pca_into(components, (values, rows))` computes population
  PCA for C ≥ 2 aligned, nonempty component slices in one call. Supply C
  Float64 values and C² row-major entries. Use the same input order,
  accumulation, solver and error rules as one Pca update and solve, reusing
  the C² products as solver storage. Temporary payload is C+C² doubles.
  Check lengths before writing. Discard solver output on failure.

Check a nonsymmetric transform with translation, scalar versus batch results
including short fields, descending eigenpairs and equivalence to streamed
PCA for exactly representable inputs. For channels [0,2] and [4,4], the
variances are [1,0] and the first principal direction is along channel one.
