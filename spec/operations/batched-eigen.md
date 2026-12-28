# Batched real symmetric 3×3 eigenproblems

Target the three StackChunk.fs stages at StackProcessing 2786511c, lines
1064–1397. Each sample is one matrix, independent of coordinates, layout
of adjacent planes and execution order. No PSD assumption. No smoothing.

## Interfaces

Let R be a read-only Float32 span and W an exclusive writable Float32 span.
All components have the same active length, possibly zero. Shared inputs
are allowed. Reject length, alignment, output alias or index errors before
writing. All memory stays caller-owned and live for the synchronous call.
No retained pointer, native execution allocation, worker or external scratch.
Use bounded per-matrix locals, independent of the number of matrices.

- Rust uses [named components](cpu-extension.md#named-symmetric-matrices).
  `structure_tensor::symmetric_eigenvalues3_into(a: SymmetricMatrix3<R>, out: [W;3])`,
  `symmetric_eigenvector3_into(a: SymmetricMatrix3<R>, index: usize, out: [W;3])` and
  `symmetric_eigensystem3_into(a: SymmetricMatrix3<R>, out: [W;12])` return
  `Result<(), ImageError>`.
- Private C `cp_v1_symmetric_eigenvalues3_f32`, `cp_v1_symmetric_eigenvector3_f32`
  and `cp_v1_symmetric_eigensystem3_f32` take a table of six input pointers,
  a table of 3, 3 or 12 output pointers, UInt64 common active sample count
  and, only for the vector call, a final Int32 index. The binding checks
  equal lengths before dispatch. The caller guarantees table sizes and
  allocation bounds. Validate writable ranges against inputs and one another.
- .NET `Native.SymmetricEigenvalues3Into(xx,xy,xz,yy,yz,zz,e0,e1,e2)`,
  `SymmetricEigenvector3Into(xx,xy,xz,yy,yz,zz,eigenIndex,x,y,z)`,
  `SymmetricEigensystem3Into(xx,xy,xz,yy,yz,zz,e0,e1,e2,x0,y0,z0,x1,y1,z1,x2,y2,z2)`.
- Python `symmetric_eigenvalues3_into(a,out)`, `symmetric_eigenvector3_into(a,index,out)`,
  `symmetric_eigensystem3_into(a,out)` return out. Each argument of planes is
  a tuple/list of independent dense ZYX Float32 arrays or a C-order 4D
  array with leading component axis. Keep the same component order as Rust.
  A ZYX Hessian in ZZ,ZY,ZX,YY,YX,XX order requires reversing the six
  component references. Reuse the structure tensor output directly.

## Numerical policy

The symmetric upper triangle is XX, XY, XZ, YY, YZ, ZZ. Sort by descending
algebraic value before conversion. Vectors are unit XYZ rows in that order.
Index 0 is the largest eigenvalue, 2 the smallest. Write values first, then
the three vectors. For diag(−4,2,1) expect 2,1,−4 and Y,Z,X.
For any nonfinite input component, write NaN to every requested output of
that sample and continue. Compute in Float64. Round once to Float32 at
output, including signed infinity on overflow. Keep finite vectors even
if the associated value overflows. Do not promise relative accuracy of
a tiny eigenvalue next to a much larger one.

Use a diagonal shortcut with stable XYZ ties. For separated roots evaluate
the centered characteristic cubic. Subtract ZZ from the diagonal before
centering so that differences close to identity survive. For centered B
use p²=trace(B²)/6 and r=det(B)/(2p³). For |r| below 1−10⁻⁷ solve
4t³−3t=|r| on [√3/2,1] with three Newton steps from the endpoint chord.
Recover the other roots from the quadratic factor. Restore the shift
only for the returned values. Get a requested vector from the strongest
diagonal of the adjugate of A−λI. Near a multiple root use the scaled
cyclic Jacobi solver with fixed XY, XZ, YZ rotations, starting at identity.
Use that solver's deterministic basis within repeated eigenspaces. For
exactly isotropic matrices return XYZ. Canonicalize sign on the stored
vector by making its largest absolute component positive, preferring X,
then Y, then Z on ties. No right-handedness guarantee. Use the same
arithmetic across span splits and calls. The values-only path skips vector rotations
even in the Jacobi fallback. Selected vectors never need extra output planes.

StackProcessing currently uses a scale floor of one, thresholds on cross
products and a constructed orthogonal complement. Here tiny rotated matrices
retain their directions. Do not require agreement on the choice of a basis
for a multiple root or on arbitrary signs. The existing scalar Rust solver
and the dense structure tensor keep their original conventions.

## Acceptance

Use independent Float64 LAPACK via NumPy and exact small matrices. For
finite representable outputs let S = max(abs(A[i,j])). Eigenvalue error,
maximum absolute residual component of Av−λv and maximum entrywise error
of reconstruction must each be ≤ 3e−6 S + 4 smallest Float32 subnormals.
Maximum absolute orthogonality error ≤ 2e−6. Compare individual vectors
up to sign with L2 ≤ 3e−5 for gaps above 1e−5 S. For clusters connected
by smaller gaps compare the sum of outer products with maximum entrywise
error ≤ 3e−5. Test zero, repeated and near repeats, rank deficiency, signed
spectra, scaling extremes, random tensors, split execution, guard regions,
invalid and aliased spans. Require the selected row to match full results.
Measure historical F# errors separately. Never use them to widen the bounds.
