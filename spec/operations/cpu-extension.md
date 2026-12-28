# CPU operation interfaces

These contracts narrow the [family drafts](../README.md#family-specifications) to testable Rust calls. The client entry points and pins are in the [index](../stackprocessing.md) and [inventory](../../notes/INVENTORY.md). Both clients keep their defaults. All inputs are read-only unless marked mutable. Use disjoint, caller-owned outputs, Rust slices with exact active lengths and native byte order. Flat inputs describe identical ordered regions including the last short block. The host checks matching origins. Length, shape, kernel, bounds, overflow and workspace errors use ImageError before output mutation. Floating kernels assume finite data and representable intermediate results unless specified. Compare f32 to 1e-5 absolute plus 1e-5 relative, f64 to 1e-10 each. Integer and mask values are exact. No internal scheduling.

## Example calls

The [portable crate](../../crates/chunkprocessing/src/lib.rs) exposes the following calls. Keep the plan and work buffer across repeated blocks of the same shape. A real streaming caller uses global coordinates in a [window](../windows.md) and supplies the clipped input support for the requested output.

```rust
use chunkprocessing::{linear_algebra, gaussian, ImageError, View, ViewMut};

fn example() -> Result<(), ImageError> {
    let source = View::new(&[3.0, 6.0, 9.0], [1, 1, 3])?;
    let plan = gaussian::box_filter([0, 0, 1])?;
    let mut work = vec![0.0; plan.workspace_len(source.shape())?];
    let mut out = [0.0; 3];
    plan.apply(source, &mut work, ViewMut::new(&mut out, [1, 1, 3])?)?;
    assert_eq!(out, [3.0, 6.0, 5.0]);

    let mut magnitude = [0.0];
    linear_algebra::magnitude_into([&[3.0], &[4.0], &[0.0]], &mut magnitude)?;
    assert_eq!(magnitude, [5.0]);
    Ok(())
}
```

The [Rust driver](../../benchmarks/extensions.rs) has complete examples across families. The [managed measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/EXTENSIONS.md) cover the C and .NET subset. Original implementations supplied behavioral references. The numerical routines use Rust and its standard library, including the FFT, assignment and eigenvalue solvers. See the [morphology attribution](../../THIRD_PARTY_NOTICES.md) for line parameters.

## Components and color

`types::Vector3<C>` is the Rust array `[C; 3]` in XYZ order. For a
single vector use `Vector3<f32>`. A planar field uses `Vector3<&[f32]>`
or `Vector3<&mut [f32]>`. A gradient can write into three positioned
views. Component order stays XYZ regardless of the ZYX sample indexing.
The array has no metadata or owned pixel storage beyond its components.
Array literals pass directly. Validate lengths and positions in the
receiving kernel. Preserve independent allocations and mutable borrows.

Use `linear_algebra` for operations on XYZ fields and
`color` for color representations. The current color kernels
specifically require RGB in channel order R, G, B. Splitting and joining
remain explicit operations. No color conversion is implied.

The [RGB operations](../../crates/chunkprocessing/src/color/mod.rs) work on
interleaved colors and separate channels. The [vector operations](../../crates/chunkprocessing/src/linear_algebra/mod.rs)
use independently stored XYZ components. Import the two modules directly from the crate root.

For RGB split, join and scaling, each channel length must equal the number
of packed RGB triples. Vector components must have one entry per vector.
Likewise, pointwise masking, byte logic and comparisons require both input
lengths to match the output length. A mismatch returns `ImageError::Buffer`
before any destination is written.

See [geometry](geometry.md#vectors-and-color). In `color`, `split_rgb_into(&[u8], [&mut [u8];3])` and `join_rgb_into([&[u8];3], &mut [u8])` explicitly convert 3N packed bytes to/from N elements per R,G,B channel. `rgb_scale_into(&[u8], [f64;2], [&mut [f32];3])` scales with increasing, f32-representable finite bounds in f64 before writing.

In `linear_algebra`, `magnitude_into(Vector3<&[f32]>, &mut [f32])` takes independent, possibly repeated components. `project_into(Vector3<&[f32]>, [Vector3<f32>;3], Vector3<&mut [f32]>)` multiplies by rows. For example [3,4,0] has magnitude 5. All use constant scratch. For component-wise operations call the scalar kernel on each original plane. Packed pointwise mappings that treat every channel identically can use the entire byte span.

Private C entry points cp_v1_rgb_split, cp_v1_rgb_join and cp_v1_magnitude_f32 take the packed or scalar span and three component spans as pointer/count pairs, as declared in the header. Check each range including output/output overlap. Managed Native.SplitRgbInto(packed,r,g,b), JoinRgbInto(r,g,b,packed), MagnitudeInto(x,y,z,output) use byte or float spans, no hidden packing or extra pixel buffers. Pin just for the call. RGB is always channel-last and vectors have independent planes. Reject empty FFI spans. Test guards, overlap, repeated inputs, component order and oversized rentals.

## Local kernels

Use [filters](filters.md) and [intensity](intensity.md) for formulas. `minimum_into(src,axes,dst)` matches maximum_into with min, including selected axes, ranks 1–4, reflected radius one and caller region. For example [1,4,2,9,3] becomes [1,1,2,2,3]. For spatial filters use `View<T,3>` and `ViewMut<T,3>` in ZYX order. For partial output add `_windowed` before `_into` and pass a `Window<T,3>`.

* `box_filter([rz,ry,rx])` returns a reusable separable plan with the Gaussian workspace_len, apply interfaces. Equal f32 weights, XYZ typed passes, zero exterior, full XY output with clipped Z support. Allocate only the three coefficient lists on construction. `derivative_into(src,axis,order,dst)` uses the listed order 1–6 stencil via f32 convolution on a single axis (Z=0,Y=1,X=2).
* `sobel_into(src,dst)` returns StackProcessing f32 magnitude, using the specified three smoothing orders, zero exterior and one neighbor per axis. No working image. [median_into(src,radius,scratch,dst)](median.md) takes MedianSample values (integer or total-ordered floating point) with zero exterior and a caller selection buffer of at least (2r+1)^k samples for k nonsingleton domain axes. Their windowed counterparts support partial output regions and reject missing internal halo before writing.
* `intensity::arithmetic_into(a,b,op,out)` uses f32 slices and Operand::Samples(slice) or Scalar(value) on either side. Arithmetic is Add, Subtract, Multiply, Divide, Minimum or Maximum. Reject zero divisors before writing. `compare_into(a,b,relation,out)` accepts matching typed slices and emits byte masks for Equal, NotEqual, Less, LessEqual, Greater and GreaterEqual. `range_into(a,[lo,hi],out)` accepts f32 and includes both bounds.
* `mask_into(a,mask,outside,out)` selects typed samples on nonzero bytes. `logic_into(a,b,op,out)` applies byte And, Or, Xor or Difference (nonzero a and zero b), and `not_into(a,out)` tests zero. `cast_into(a,out)` accepts lossless conversions implementing From, including u8/u16 to f32. No narrowing policy is implied. All are single-pass constant scratch except division validation.

## Reductions

In `reductions` follow the [reduction rules](reductions.md). `Statistics::of(&[f32])` returns a mergeable state with count, min, max, sum, mean, variance() and std_dev(). Call merge(other) in source order. Empty partials are identities with infinite extrema and zero other fields. Use f64 centered sums, sample variance and checked u64 counts.

`histogram_into(samples,bins)` for u8/i8/u16/i16 overwrites 256 or 65536 u64 bins respectively. `binned_into(&[T],edges,bins)` replaces counts for the same eight types as `accumulate_binned_into`. It uses strictly increasing finite left edges and skips nonfinite samples. Clamp underflow and overflow into the first and last bins. `merge_counts_into(counts,dst)` assumes identical domains and checks for overflow before addition. [HistogramView](reductions.md#borrowed-histogram-estimators) accepts integer, uniform or explicit coordinates and u64 masses for `otsu_threshold()`, `moments_threshold()` and `quantile(q)`. Skip empty bins, reject zero total. For keys [0,10] with counts [3,3] the two thresholds are 5, median is 0. No heap storage. These are StackProcessing conventions. Keep Python threshold estimation separate.

## Geometry

`resampling::crop_windowed_into(src,offset,dst)` copies from global output indices plus a ZYX u64 offset, using contiguous runs across borrowed windows. The adapter resolves inclusive bounds and client-specific zero maxima before calling. `resize_windowed_into(src,output_shape,Interpolation::Nearest | Linear,dst)` uses f32 windows, global output coordinates, XYZ endpoint spacing and f64 interpolation. Half ties round up. Each singleton input axis maps all output coordinates to source index zero. A singleton output axis samples source index zero. `affine_windowed_into(src,xyz_rows,background,dst)` takes three f64 rows of four coefficients mapping global output XYZ indices to input XYZ. The host composes physical geometry. Require a finite nonsingular linear part, interpolate XYZ using f32 fractions, fill outside [0,size−1) per axis including exact final indices. Reject spatial indices above 2^53. Verify coverage of every needed neighbor before writes. All three take Window<T,3> and ViewMut<T,3>, constant scratch. See [geometry](geometry.md).

## Named symmetric matrices

Rust exports `SymmetricMatrix3<C>` from `types`, the crate root and `structure_tensor`. The
six public fields `xx`, `xy`, `xz`, `yy`, `yz`, `zz` all have type C.
They describe the symmetric matrix with rows (xx,xy,xz), (xy,yy,yz),
(xz,yz,zz). A field can hold a scalar, an entire component slice or a
positioned view. The axes name spatial directions independently of the
ZYX order used to locate pixels. Field order in a literal is immaterial.

```rust
let matrix = SymmetricMatrix3 { xx, xy, xz, yy, yz, zz };
tensor_response3_into(matrix, TensorResponse::Forstner, dst)?;
```

- `SymmetricMatrix3::from_upper_triangle([C; 6]) -> Self` and
  `into_upper_triangle(self) -> [C; 6]` move components in XX, XY, XZ,
  YY, YZ, ZZ order. Use this mapping explicitly at array boundaries.
- `as_slices<T>(&self) -> SymmetricMatrix3<&[T]>` for `C: AsRef<[T]>`
  and `as_mut_slices<T>(&mut self) -> SymmetricMatrix3<&mut [T]>`
  for `C: AsMut<[T]>` reborrow existing storage. No pixel copy, heap
  allocation, interleaving or new scratch. Shared slices can alias.
  Exclusive slices must be disjoint.
- Component construction is structural. Kernels check their own lengths,
  output regions and workspace before writing. Retain the existing
  operation-specific empty-input, precision and exceptional-value rules.
  No implicit array conversion at public Rust kernel entry points.
- The private ABI, .NET and Python retain their own signatures, ordering
  and validation. Keep variable-rank analysis, vector outputs, the twelve
  eigensystem outputs and the C layout of `Moments3` unchanged.

Test shuffled field declarations, six distinguishable values, address
identity, invalid lengths and regions, guards and zero allocations. Check
the outer product at (2, −3, 5) against (4, −6, 10, 9, −15, 25). The
symmetric matrix with upper triangle (4, 1, 2, 5, 3, 6) has determinant
70 and trace 15. Compare the same numerical fixtures across bindings.

## Symmetric outer product

`linear_algebra::outer_product3_into([gx, gy, gz]: Vector3<&[f32]>, dst: SymmetricMatrix3<&mut [f32]>) -> Result<(), ImageError>`
takes nine equally long nonempty flat spans of corresponding samples.
Return ImageError::Buffer before any write for unequal or zero lengths.
Inputs may repeat. The [binding](../bindings.md#symmetric-outer-product-of-three-float32-components)
enforces exclusive outputs. Traverse once, read x,y,z and store
(x×x, x×y, x×z, y×y, y×z, z×z) using six independent Float32 products.
For (2,−3,5) expect (4,−6,10,9,−15,25). Match scalar product bits,
including signed zero, infinity and overflow. Compare NaNs by classification.
This pointwise kernel consumes existing gradients in arbitrary partitions.
It needs no coordinates, halo, packing, normalization, filtering, heap
storage or workers. Use constant local storage. The six planes are the
independent components of a symmetric matrix in the order used by eigen3.

## Tensors and PCA

The structure tensor at a pixel is the outer product of the image
gradient, optionally integrated over a neighborhood. `StructureTensor`
prepares the computation. `SymmetricMatrix3` stores its six Cartesian
components. The matrix type also accepts Hessians and general real
symmetric matrices, including indefinite ones.

Use `structure_tensor_into(src, sigma, rho, dst)` for one call or
`StructureTensor::new(sigma, rho)?.apply(src, work, dst)` for caller-owned
scratch. Both names are exported at the crate root and in `structure_tensor`.
The source is a `View<f32, 3>`. With a `Window<f32, 3>`, use
`structure_tensor_windowed_into` or `apply_windowed`. The destination is a
`SymmetricMatrix3<ViewMut<f32, 3>>` of six independently borrowed,
equally positioned full XY regions. Use the same kernels and require
identical output for both calls, including slab boundaries.

Each scale is an `Option<(f64, usize)>` giving standard deviation and
radius in samples. Sigma smooths the input before centered differences.
Rho integrates the six products. None or zero sigma at either stage skips
its smoothing and support. Derivatives remain active. Use zero exterior at
each stage. Require the requested output expanded along Z by the integration
radius, one derivative neighbor and the initial radius, clipping at each step.

Validate all six regions and source support before allocating pixel
scratch or writing. `workspace_len(domain, output_region)` counts f32
elements. The one-call function allocates this amount temporarily. Prepared
execution requires at least that many elements and allocates nothing.
Use a smoothed slab expanded by integration and derivative support only
when initial smoothing is active. Keep three gradient slabs expanded by
integration support. Reuse one product slab when integrating, otherwise
write directly to output. Share Gaussian scratch. Fixed-size output slabs
bound memory as depth grows.

`structure_tensor::eigen3(matrix: SymmetricMatrix3<f64>)` takes finite f64 values. Return descending eigenvalues and corresponding orthonormal rows. Compare signs up to ± and repeated eigenspaces via projectors. `Pca::new(components)` requires at least two channels. Call `update(&[&[T]])` with equal-length active component slices (f32 or f64), accumulating sums and products in f64. `covariance_into(&mut [f64])` gives the population matrix in row-major order. `solve_into(scratch,(values,rows))` takes at least C² f64 scratch elements followed by C values and C² row entries. Reject empty population, invalid geometry and count overflow. State holds C+C² doubles. On eigensolver nonconvergence discard the result. Example two samples (0,0,0), (2,0,0) produce eigenvalues [1,0,0]. See [reductions](reductions.md#covariance-and-pca). Python tensor noise and ascending order remain adapter responsibilities.

## Components, distance and object edits

Follow [objects](objects.md). In `morphology`, `connected_components_windowed_into(src,parents,dst)` consumes a full Window<u8,3> from dense, slab or grid owners. Supply a matching contiguous zero-origin label view with N u32 samples and at least `label_workspace_len(shape)` u32 parents, ceil(N/2)+1 including background. Require the provisional count to fit u32. Use six neighbors, nonzero foreground and compact labels 1..count in order of first ZYX occurrence, returning count. Keep the global destination until equivalences are resolved. No per-slab finalization. Public numbering needs consumer verification before dispatch.

`edit_windowed_into(src,edit,labels,parents,sizes,dst)` takes the same buffers plus one u64 per parent and N output bytes. RemoveSmall(limit) clears components of size ≤ limit. FillHoles(limit,value) selects zero components of size ≤ limit disconnected from every physical face, preserving other samples. Require a nonzero fill value and a size limit in 0..=i32::MAX. Use 6-connectivity. Both require complete-domain random access, with no automatic spill or whole-image temporary allocation.

`DistanceWorkspace::new(domain, max_output_depth, radius)` reserves one f64 squared-distance slab expanded by radius at each Z end (clipped to domain depth) and one line of parabola records for the longest dimension. `work.signed_windowed_into(src,dst)` emits a full XY f32 slab at a global Z origin from a u8 window. Use positive radius and depth satisfying the reference Int32 window bound. Use two separable Euclidean transforms, one per class, with virtual zero planes beyond physical Z only. Return NaN at distance ≥ radius or without an opposite sample. Foreground distances are negative. An isolated voxel with radius 2 has center −1 and face neighbor +1. Missing internal coverage fails before mutation. Workspace allocation occurs once per plan, with no per-call allocation.

## Spectra

In `fft`, `Complex` is a `[f32; 2]` sample, real then imaginary. `FftPlan::new([depth,height,width],batch_depth)` plans positive local dimensions with checked products. Use depth and batch depth one for XY. Longer inputs transform disjoint Z batches, including a separate short tail. Call `transform_in_place(&mut [Complex], inverse)` on full complex data. `forward_into(&[f32], &mut [Complex])` and `inverse_into(&mut [Complex], &mut [f32])` use a full spectrum. `forward_real_into` and `inverse_real_into` have the same signatures with packed X width floor(W/2)+1. Keep the original plan for the inverse. Both inverses consume the spectrum and emit its real inverse. Packed inverse assumes Hermitian input. Use the [spectral conventions](spectra.md) including normalized inverse and tolerance. `shift_into(src,dst)` shifts full pairs by floor(n/2) along each axis using the full shape.

Separate reusable one-dimensional plans for X,Y,Z and an optional final depth. Power-of-two lengths use radix 2. Other lengths use Bluestein convolution padded to the next power of two ≥ 2n−1. Store f64 complex roots, chirps and transformed convolution kernels, plus one reusable f64 complex line of the maximum padded length. No volume scratch, no per-transform allocation. Plan one batch at a time for bounded streaming. Compare rectangular odd and even shapes to direct DFT, with off-center phases, DC, identities, batch tails and packed round trips. No FFTW dependency.

## Registration

See [registration](registration.md). In `registration`, Point is finite f64 XYZ. The host retains point attributes and manifests. `distances_into(points,units,out)` fills n² row-major f64 values with positive XYZ units. `matching_distance(a,b)` uses Hungarian mean Euclidean cost at equal size and sorted greedy mass transfers at unequal size, tie-breaking by input indices. Empty/empty gives zero and one empty set gives infinity. Reserve O(n) assignment state with distances evaluated on demand, or O(nm) distance/index pairs and two mass vectors for unequal populations. Check capacity before fitting.

`register(fixed,moving,Options::default())` implements the twelve-parameter search and defaults in the draft. Require both populations nonempty. Return forward and inverse affine XYZ rows, distance, iteration count and convergence flag. The objective compares moving to transformed fixed. Reuse matching storage and one transformed point list. `transform(rows,p)` applies one matrix. `inverse(rows)` rejects singular or nonfinite transforms. Preserve mathematical direction in adapters. Finite coordinates and representable distances are required throughout.

`slice_shift([h,w],fixed,moving,radius,fraction)` takes two equal f32 planes and returns [dx,dy] in pixels with constant scratch. `ransac_2d(matches,draws,max_error,min_ratio)` takes pairs of moving and fixed XY points, and the host's ordered list of distinct index triples. Return optional moving-to-fixed 2×3 rows with inlier count and original mean Euclidean error. Refit on the best inliers if possible. No random generator or model-specific storage is retained. Preserve inclusive threshold and first tie. Check invalid parameters before fitting. Only these numerical operations belong here. File formats, random sampling and persistence stay with StackProcessing.

## Additional pointwise calls and composition

* `color::map_rgb_into(packed, table, output)` maps each packed RGB8 triple in storage order to a disjoint packed output using three 256-byte lookup tables in RGB order. The .NET call `Native.MapRgbInto(packed,table,output)` uses a contiguous 768-byte table and the same span and alias rules as the other component calls. Use the same scalar lookup per component on separate buffers without assembling a packed temporary.
* `dot_into(components,reference,out)`, `cross_into(components,reference,[dx,dy,dz])`, `angle_into(components,reference,out)` and `squared_magnitude_into(components,out)` operate on three f32 slices and a fixed XYZ f32 vector where applicable. Cross is sample × reference. Angle uses f64 intermediates with the 1e-18 norm rule in geometry.md, output f32 radians. Require finite reference coordinates. All use constant scratch.
* `intensity::saturating_cast_into` narrows f32 spans to u8 or u16 with ties to even, saturating to the destination range, NaN to zero. This explicit policy matches ChunkFunctions clampRoundToByte and clampRoundToUInt16. `unary_into(a,op,out)` applies Abs, Log, Sqrt, Square, ShiftScale(shift,scale), Invert(max) or Clamp(low,high) on f32 slices. Log and sqrt use IEEE results for nonpositive values. Check bound ordering before writing.
* `ball.branches(contrast)` returns the ordered pair of optional BinaryFilter values for WhiteTopHat, BlackTopHat, Gradient or Contour plus the effective ball. None forwards the original mask. Use `ball.passes(filter)` per branch and combine equal active spans with `Logic::Difference`. Contour always uses radius one. The host retains both branches only until aligned and emits the result immediately. See [composition](filters.md#compound-morphology).

## Ordered global passes and complex components

* `reductions::accumulate_projection(plane,transform,sum)` reads each numeric sample as f64, applies Identity, Abs, Square, SqrtAbs or LogAbs (log of one plus absolute value), casts to f32 and adds to the corresponding f32 accumulator. The caller zeroes the active plane and visits input in Z order. No hidden storage.
* `Equalizer::new(counts,[low,high])` borrows 256 or 65536 dense u64 counts and checks total mass and finite increasing bounds. Allocate two u64 arrays for prefixes and occurrence counters. Use `apply(&[T], &mut [T])` for u8/i8 or u16/i16 respectively. Bin zero represents the minimum of T. Use a single sample type for each ordered sweep. Width or length mismatch leaves output and ranks untouched. Apply the [ordered occurrence rule](reductions.md#sampling-quantiles-and-equalization) and [nearest-even storage directly from f64](equalization-noise.md) with no per-call allocation or full histogram scan. The host replays disjoint samples in order. Identity of a job is the lifetime of the mutable state. `reset()` clears only the counters. Empty bins map to the preceding CDF endpoint. After the expected count of a bin, its occurrence counter wraps to zero.
* `fft::compose_into(a,b,polar,dst)` converts two equal f64 component slices to interleaved pairs. Select rectangular coordinates with false or radius/angle in radians with true. `component_into(src,component,dst)` yields f32 Real, Imaginary, Magnitude or Phase. `conjugate_into(src,dst)` negates the imaginary channel. Constant scratch, strict active lengths. Preserve signed zero on the phase branch cut.
