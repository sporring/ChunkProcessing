# Harris and Förstner on Float32 planes

StackProcessing `8761ca98`, local requirements and `StackPoints.fs` are the
reference for detector intent. This contract defines the arithmetic. See
[registration](registration.md) for host responsibilities. No Python change.

## Structure tensor and support

`Native.PlanTensorKeypoints(double sigma, double rho)` returns a
`TensorKeypointPlan` with `GaussianPass Initial, Integration` and
`int SourceRadius`. Require positive finite scales, checked widths and
support. Plan once using `PlanGaussianAxis` with explicit odd widths
`2*ceil(3*scale)+1`. Its two Float32 coefficient arrays are the only
managed plan storage. Reuse across workers.

For an output Z interval [a,b), retain source [a-P,b+P) with
P = s+r+2, s and r the initial and integration radii. Intersect with the
physical volume and supply zeros for missing **source** planes. An
immutable zero plane may be shared. Shrink the valid interval at each step.

1. Blur X, Y, Z in that order at sigma. Trim s per end in Z.
2. Use `GradientPlaneInto` on three smoothed planes. Trim one. Each
   derivative is half the positive-side sample minus half the negative-side
   sample using the existing fused rule. Simultaneously reversing all signs
   leaves the six products unchanged for ordinary finite data.
3. `OuterProduct3Into` writes xx, xy, xz, yy, yz, zz. Blur each field
   X, Y, Z at rho. Trim r. Score these six integrated fields directly.
4. Keep three scores per XY location for strict maxima. Trim one. Emit
   only [a,b), including physical end planes. The caller maps offsets to
   global XYZ, preserves order and grouping and supplies scale max(σ,ρ).

Use full XY planes and `PlaneBoundary.Replicate` for both XY blurs and
gradient for StackProcessing. Clamp each out-of-range XY coordinate to its
nearest edge at that pass, including singleton axes and support wider than
the image. Explicit `Zero` skips exterior taps and uses zero exterior
derivatives. Existing entry points retain zero. Neither mode changes Z.
Supply all Z neighbors through the existing axis and stencil tables.
Do not reset intermediates at real ends or at splits. XY tiles require
real halo data and cropping before emission. Internal tile edges are
never physical edges.

```csharp
var plan = Native.PlanTensorKeypoints(3, 1.5); // s=9, r=5, P=16
Native.ConvolveAxisPlaneInto(shape2, input, Axis.X, plan.Initial.Taps, PlaneBoundary.Replicate, scratch);
Native.GradientPlaneInto(shape3, z, smoothed, PlaneBoundary.Replicate, gx, gy, gz);
Native.TensorResponse3Into(xx, xy, xz, yy, yz, zz, TensorResponse.Harris, 0.005f, score);
int count = Native.StrictMaximaPlaneInto(shape2, previous, score, next, 0.1, offsets);
```

The XY overload takes Shape2, ReadOnlySpan<float>, Axis (X or Y),
ReadOnlySpan<float> (finite odd taps), PlaneBoundary, Span<float> and optional float cval.
Use the [shared rules](boundary.md) for XY and supply the Z halo in the caller.
The gradient overload adds PlaneBoundary before the three destinations.
Rust `convolve_xy_plane_into(src, axis, taps, boundary, dst)`
and `derivatives::gradient_plane_with_boundary_into(src, z, boundary, dst)`
use the same boundary choices. The XY call takes matching contiguous origin-zero `View<f32,2>` and `ViewMut<f32,2>`. The gradient borrows a [plane window](../windows.md#full-xy-plane-windows). Apply [axis](axis-pass.md)
tap order with Float32 FMA. No padded image.

## Response

`Native.TensorResponse3Into` consumes six ReadOnlySpan<float> in the
order above, TensorResponse (Harris=0 or Forstner=1), float k, Span<float>.
Rust `keypoints::tensor_response3_into(SymmetricMatrix3<&[f32]>, TensorResponse, &mut [f32])`
uses Harris(k) or Forstner. Any equal active lengths including zero.
For components a,b,c,d,e,f compute in Float32

```
t = (a+d)+f
u = d*f-e*e
v = b*f-e*c
w = b*e-d*c
det = fma(c,w,fma(-b,v,a*u))
Harris = fma(-((k*t)*t),t,det)
Forstner = if t <= 1e-12f then +0 else det/t
```

Round both products of each minor before subtraction so identical
products cancel. Only indicated FMAs fuse. IEEE arithmetic, no clamping
of negative determinants. Förstner ignores k, including NaN. NaN trace
fails the cutoff test and propagates. No eigenvectors or temporary fields.

For a positive semidefinite tensor, det ≤ trace³/27 by the arithmetic
and geometric mean inequality. A positive Harris threshold therefore
requires k < 1/27 in exact arithmetic. Accept the caller's k unchanged.
Studio now defaults to 0.005. Its earlier value 0.04 exceeds this bound.

Independent checks for finite normalized tensors with ordinary
representable intermediates use Float64 expansion. Let M be the largest
absolute component, E = 32 times Float32 epsilon. Absolute budgets are
E(6M³ + |k| |trace|³) for Harris and E·6M³/trace for positive semidefinite
Förstner tensors above cutoff. Check cutoff on the rounded trace exactly.
For normalized inputs (|sample| ≤ 1) and small test radii ≤ 5 compare
each integrated component to direct Float64 Gaussian sums within 2e-5
absolute and scores within 1e-4 for well-conditioned examples with
|k| ≤ 1. Exact offsets use the actual rounded score planes. Require bitwise
identical finite components and scores across partitions on the same build.

## Spatial selection

`Native.StrictMaximaPlaneInto(Shape2, previous, center, next, double threshold,
Span<int> indices)` takes three ReadOnlySpan<float> and returns int count.
Rust `keypoints::strict_maxima_plane_into([&[f32];3], Shape<2>, f64, &mut [i32])`
returns a checked usize count. Positive extents, exact area per plane,
largest flat offset ≤ Int32.MaxValue and capacity ≥ max(h−2,0)·max(w−2,0).
An extent below three gives zero points. Require double(center) ≥ threshold
and reject any of the 26 neighbors ≥ center. Thus NaN center or threshold
never qualifies, NaN neighbors do not veto and tied infinities fail.
Emit increasing y*w+x, skipping the XY border. Only the returned prefix
is written. This primitive does no scale selection.

All kernels are synchronous, single worker. Repeated inputs are allowed.
Validate shapes, enums, alignment, lengths and output separation from
all other active ranges before writes. Use only caller storage and fixed
local scratch. No per-call heap allocation. A rolling composition needs
2s+1 XY-blurred planes, three smoothed planes, three gradients, six
reusable products, 6(2r+1) XY-blurred products, three scores and one XY
scratch plus indices, small Z descriptor tables and any large-axis
workspace. Source retention, zero plane, pool slack and final points
are additional caller costs. All bounds are independent of dataset depth.

## Hessian, LoG and DoG

StackProcessing 32760545 detector request. Explicit Float32 plane
profile, subject to host adoption. Historical LoG and DoG use Float64.
The caller selects positive scales. `Native.PlanKeypointGaussian(double
sigma)` uses radius r = ceil(3σ). For LoG and Hessian provide r+2 source
planes each side. For DoG provide max(r) + 1 across contributing blurs.
Pad source Z only, preserve real halos. Use the gradient-style
`PlaneBoundary` overload before destinations on HessianPlaneInto and
LaplacianPlaneInto. Existing overloads stay Zero. For Replicate clamp X
and Y independently for every tap including corners, leave Z unchanged.
Use existing stencil order and six-component layout.

* LoG uses LaplacianPlaneInto followed by UnaryInto(Abs) and
  ArithmeticInto(Multiply, ..., (float)(sigma*sigma), ...).
  Reuse the Laplacian plane for the final score. Select with strict maxima.
* `Native.HessianResponse3Into(xx,xy,xz,yy,yz,zz,HessianResponse kind,
  double sigma, Span<float> dst)` uses equal active ReadOnlySpan<float>
  inputs including empty. Reject invalid scales, nonrepresentable σ⁶ and
  overlap. Rust `keypoints::hessian_response3_into(src: SymmetricMatrix3<&[f32]>, kind, sigma, dst)`.
  Compute invariants in Float64. Blob=|det| without eigenanalysis.
  For descending absolute eigenvalues a,b,c, Tube=b·c/(a+1e−12),
  Sheet=a·c/(b+1e−12). Use a symmetric solver without eigenvectors.
  Multiply each by σ⁶ then store Float32. Require finite components and
  representable results. Check normalized analytic cases within 2e−5
  absolute plus 2e−5 relative after scaling by σ⁶.
* DoG uses ArithmeticInto(Subtract, higherBlur, lowerBlur, difference).
  `int Native.StrictScaleExtremaPlaneInto(Shape2 shape, ReadOnlySpan<Plane>
  lower, ReadOnlySpan<Plane> current, ReadOnlySpan<Plane> upper,
  double contrast, Span<int> indices)` takes already differenced Float32
  triples, consecutive matching Z, active ByteLength exactly 4·H·W.
  Empty lower means first scale, empty upper means last, never both.
  Only the caller knows which endpoints are real. Reject partial triples.
  Rust `keypoints::strict_scale_extrema_plane_into(lower, current,
  upper, shape, contrast, indices)` uses a shared YX `Shape<2>` and optional outer triples of borrowed slices.
  Require finite nonnegative contrast. Use |double(center)| ≥ contrast,
  strict maximum OR strict minimum against all 80 neighbors (53 at ends),
  independently of sign. A NaN cannot qualify or veto. Reject ties, skip
  XY borders, use the spatial selector capacity, ordering and tail rules.
  No global scale index, pyramid, ring, state or per-call allocation.
  The caller reads signed scores and supplies scale, ordering and lifetime.

For normalized blurs, radii ≤ 9, use absolute 2e−5 against direct Float64
sums, 4e−5 for their difference, 3e−4·σ² for LoG. Check arithmetic on
stored Float32 inputs exactly. Near ties may change selections against a
Float64 profile. Never use a tolerance in selection. Require identical
results across partitions, call order and workers with the same profile.
