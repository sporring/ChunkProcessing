# Dense derivative and rectangle kernels

[Array revision 2](array-round-two.md) extends the original subset below with mixed-output filters, widened Sobel, per-axis extrema, integer splines and YX measurements.

Target the filter handover in qim3d af59c52 with local edits. Dense gradients and
the [direct centered differences](filters.md#derivatives) both use positive slopes
on increasing ramps. Their component orders differ.
Apply the [whole-array borrow rules](array-filters.md) including disjoint
outputs and flat, disjoint, writable, same-type work. Reject unsupported
shapes, short workspace, aliasing and invalid arguments before writes.
No dependency on SciPy in the binding.

## Derivatives in voxel units

Rust groups `Operator`, `Kind`, `Method` and the matrix filter
`StructureTensor` in `derivatives`. Use `linear_algebra` for `Pca`,
`SymmetricMatrix3::eigen` and [batched symmetric eigensystems](batched-eigen.md).

```python
cp.gradient_into(src, sigma, out, method="centered4", boundary="zero", cval=0, work=None)
cp.hessian_into(src, sigma, out, boundary="zero", cval=0, work=None)
plan = cp.tensor_plan(src.dtype, sigma, rho, vectors="largest", method="centered4")
plan.apply_into(src, values, vectors, np.empty(plan.workspace(src.shape), src.dtype))
```

All inputs are nonempty rank-three Float32 or Float64, finite with
representable intermediate results. Supply matching components as separate
arrays or leading component dimensions. Return out or (values, vectors).
Use scalar nonnegative finite scales with radius floor(4s + 0.5).
Use the selected [extension](boundary.md) for gradients and Hessians. The fixed tensor convention uses nearest. Exact zero skips smoothing. Require positive sigma
for sampled derivatives. Gaussian smoothing is Z,Y,X with Float64 fused
arithmetic and typed stores per pass. Keep each method explicit and preserve public Gaussian order semantics.

- Gradient method is a required keyword. The new `centered4` method
  (Rust `Method::Centered4`) smooths once and writes Z,Y,X derivatives.
  For smoothed values S, evaluate
  `(8*(S[+1]-S[-1]) - (S[+2]-S[-2])) / 12` in Float64, then store in T.
  Support radius Rσ + 2. Extend the **source** for every Gaussian
  tap, even when the requested smoothing center lies one or two samples
  outside the image. Never clamp the smoothing center itself. This is
  equivalent to extending the input by two samples on each side before
  Gaussian smoothing, differentiating and cropping. Compute
  exterior values directly, without allocating a padded image. At sigma
  zero the stencil samples the extended source.
- The previous `centered` method smooths
  once into a rolling three-plane window and differentiates by
  (next − previous)/2 with the selected extension of the smoothed image. Write Z,Y,X. Support radius Rσ + 1.
  The gaussian method replaces one smoothing axis per component with
  the odd sampled derivative, positive-offset weight d G(d)/σ²,
  support Rσ. Positive ramps give positive derivatives.
- Hessian uses shared smoothing followed by centered second differences
  (next − 2 center + previous) and centered mixed differences with the
  inner difference rounded to T. Write ZZ, ZY, ZX, YY, YX, XX. This is
  a new Python convention. Same support as the three-point centered gradient. Hessian accepts only this existing scheme.
- Tensor now defaults to `centered4`. For the previous sampled derivative
  request `method="gaussian"`. This pre-release Python default changes
  neither qim3d dispatch nor existing explicit method codes. Tensor uses
  the selected gradient on the physical image and integrates the six typed
  outer products at rho. Accumulate Z contributions in ascending source
  order in the final destinations, round to T at each addition, then
  smooth Y,X. Retire a plane as soon as its last contributing gradient
  arrives. Only a band of at most 2Rρ+1 pending planes is live in output.
  Support grows by Rρ. No extra six-volume allocation. Diagonalize with
  the existing Float64 symmetric Jacobi solver. Write three eigenvalues
  in descending algebraic order (3,Z,Y,X). In Rust the first three output
  slices always contain these values. The remaining outputs depend on the
  requested direction. Orient nonzero-component
  vectors to positive component product. Degenerate eigenspaces and zero
  components use the solver's basis. The reference can produce NaNs for
  these. Compare projectors only for separated eigenvalues. Keep this
  experimental, with noise, fallback and dispatch decisions in qim3d.

| Rust result | Python keyword `vectors` | Vector outputs in order |
|---|---|---|
| `Kind::Largest` | `"largest"` (default) | XYZ for index 0, greatest variation |
| `Kind::Middle` | `"middle"` | XYZ for index 1 |
| `Kind::Smallest` | `"smallest"` | XYZ for index 2, least variation |
| `Kind::Full` | `"full"` | Three XYZ triples for indices 0, 1, 2 |

Use six component buffers for one direction and twelve for all directions.
Python vector arrays have shape (3,Z,Y,X) or (3,3,Z,Y,X) respectively.
Each selected triple must equal the corresponding full triple for identical
inputs. All four modes use the same scratch. Reject an unknown selector,
incorrect component count, overlap or short scratch before mutation.
Test a diagonal tensor with three separated eigenvalues, flat and rank-one
images, and both precisions against an independent symmetric solver.
For repeated roots check the eigenspace or residual, not an individual axis.

To match qim3d's ascending contract, pass `values[::-1]` and, for full output
only, `vectors[::-1]` as destinations. Reverse the field references only.
Each individual ZYX field must still be contiguous. Return the original
arrays. For a single fiber direction choose `vectors="smallest"`.

For `centered4` use `7*H*W + 12*(H+W)` typed elements for gradients,
`10*H*W + 12*(H+W)` for tensors. Five smoothed planes include the Z
halo. Three sets of four exterior rows and columns retain only the face
samples needed for the two-plane delay. Two buffers serve separable
passes. No exterior gradient products are integrated at rho. Extend
the physical products by nearest as for the other methods.

Use five XY planes of typed work for three-point gradient or Hessian (three
smoothed planes and two pass buffers), two for sampled gradient, three
additional planes for tensor gradients. Reuse the pass buffers during
integration. Coefficient storage is O(Rσ + Rρ). Omit work to allocate it.
Rust uses a dense `View<T,3>` source and its `Shape<3>` for planning.
Prepare `Operator::new(kind, method, sigma, rho)` and call `apply(src, components)`.
For pooled storage use `required_workspace(shape)` and
`apply_with_workspace(src, work, components)`. Private
`cp_v1_analysis_volume_{f32,f64}` takes the standard shape and source,
kind byte (0 gradient, 1 Hessian, 4 largest, 5 middle, 6 smallest, 7 full),
method byte (centered, gaussian, centered4), double sigma and rho, pointer table, count, elements per
component and scratch span. Method codes start at zero. Reject the old
ascending tensor codes 2 and 3 to prevent a silent change of order in
mixed development builds. Compare ordinary finite
derivatives and tensor eigenvalues to independent calculations at 2e-5
absolute plus relative for Float32 and 1e-10 for Float64. Test method
differences separately from rounding.

## Dense rectangles

Keep grey_plan unchanged. For sizes and all-true footprints with any
side above three, store only three sizes and anchors. Use separable
X,Y,Z sliding extrema with prefix and suffix blocks. Reverse each
dilation anchor, apply the selected mode independently at each pass and
preserve typed subtraction. Reuse output between passes. Two line buffers
of at most three times the longest axis each, even if support exceeds the
axis. Larger periodic supports cover a whole period. Constant and nearest
need at most one axis length on each side. Preserve the existing small
and sparse paths. Exact results on the previously supported domain.
Rust `Rectangle { size, anchor, mode, cval }` uses the
[shared footprint methods](array-filters.md#rust-and-private-abi).
Reject Median even on a singleton rectangle. Private
`cp_v1_rectangle_volume_SUFFIX` follows neighborhood with offset span
replaced by six Int32 values (three sizes, three anchors in ZYX).

## Integer Sobel

Use `sobel_magnitude_into(src, out, directional="wide")` for integer edge
strength. Preserve the sign of each directional response and sum its squares
exactly before taking the square root. Follow the [widened arithmetic
rules](array-round-two.md#filters). A single UInt32 row `[10, 0]` in a 2D
image gives `[40, 40]` with the same magnitudes for the reversed row.

The default `directional="wrap"` wraps each directional pass, square and
addition to the signed or unsigned input width. Apply sqrt to this final
value, writing NaN for negative sums. Require exact results and NaN positions.
Both modes promote signed and unsigned 8-, 16- and 32-bit samples to Float16,
Float32 and Float64 respectively. Store binary16 bits directly. Neither mode
allocates a conversion image or scratch. Reject any other policy with
`ValueError` before writing the destination.

## Rust source organization

Group the structure tensor field filters, the dense differential operator,
its five-point `Centered4` stencil, Sobel and the volume, window and plane finite differences
under [derivatives](../../crates/chunkprocessing/src/derivatives).
Import `Operator`, `OperatorSample`, `Kind`, `Method` and the stencil functions directly from `derivatives`. Each family retains its component
ordering, physical boundaries and scratch requirements. The Gaussian
coefficient and smoothing kernels remain shared with the Gaussian filters.
