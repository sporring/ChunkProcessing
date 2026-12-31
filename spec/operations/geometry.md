# Regions, components and geometric transforms

See [planar images in Rust](planar.md) for YX cropping, resizing and coordinate sampling.

The [plane geometry calls](stack-planes.md#plane-geometry) implement explicit XY spacing, paired slices and both Euler directions independently of endpoint resize.

**Status** — Draft from Chunk, ChunkFunctions (K), StackChunk and StackAffineResampler. See the [public entry points](../stackprocessing.md) and [common rules](../README.md#family-specifications). Keep XYZ parameter order distinct from ZYX storage order.

## Regions and axis order

| Operation | Required interpretation and checks |
|---|---|
| pad, cropSides | Six lower/upper side counts in XYZ order. Pad fills the declared typed value, then copies the interior. Crop removes sides. Check asymmetric widths, overflow and whole-axis removal. |
| cropXY, crop, cropBoundary | StackChunk 2270 and 2396 interprets positive maxima as inclusive. Negative values trim the far side. **Zero differs by axis.** XY zero trims nothing at the far end. Z zero selects the inclusive last index 0. Test min=0,max=0 on each axis, negative one, reversed endpoints and cropBoundary 0 before translating to half-open intervals. |
| squeeze | K 550 compacts nonsingleton XYZ extents in order and appends ones to retain three dimensions. (1,4,2) becomes (4,2,1) with identical byte order. Preserve ownership of the copied result where required. |
| concatenateAlong | Validate axis and matching remaining extents. Place the second input directly after the first along that axis. Check [A,B] versus [B,A], mismatched widths and overflow. |
| permuteAxes | Output extent i is input extent order[i]. Require a bijection. Test a nonsymmetric 2 × 3 × 4 XYZ field with value x+10y+100z, the inverse permutation and repeated axes. |

Each output region needs its mapped source box or boxes. Translate views when their strides and lifetime suffice. Where an owned result is required, write directly into it. No full-size index arrays. A permutation moving Z into XY may require random access or a second pass for a sequential source.

**qim3d conflict.** pad and pad_to have their own split rounding and zero-array dtype. trim removes every empty plane on each axis, including interior planes. The [Python probe](../../reference/qim3d/filters.py) maps [1,0,2] to [1,2]. This requires axis occupancy reductions, O(sum of axis lengths) flags and a compaction pass. Preserve subsample views and their owner, ratio_subsample stride selection and random oblique slice interpolation and RNG effects. StackProcessing's slice selection is a [reader decision](transport.md#tiff-stacks).

## Vectors and color

Borrow independent X-fastest component planes with one spatial extent. Preserve component order and owner multiplicity for toVectorImage, element, range, append and repeated selections. Check negative or out-of-range indices where representable, empty ranges and mismatched spatial shapes. Test selecting the same owner twice, releasing in reverse order and cancellation. Map, cast, stretch and crop components independently where supported. Host callbacks stay outside Rust. Budget one result per changed component and O(C) descriptors for C components.

Packed RGB8 uses three consecutive bytes per logical X sample. Accept the packed TIFF payload (3W,H,1) and independent (W,H,1) components without an adapter repack. A split or join required by an existing API is an explicit conversion. colorToVector3 expects three u8 components and increasing output limits. Compute low + byte × (high−low)/255 in f64. Check [0,128,255] and distinguish RGB from three scalar time points. Python overlay is channel-last with intensity normalization, alpha and zero-image rules. Tensor components can be leading axes. Preserve the client layout even when a fallback is needed.

For f32/f64 magnitude use sqrt(sum of squares). For squared magnitude omit the square root. Preserve reference-vector length and operand order for dot, cross and angle. For angle reject a reference norm below 10⁻¹⁸, return NaN for a sample norm below that threshold, otherwise acos of the normalized dot clamped to [−1,1]. Test [3,4,0] → magnitude 5, squared 25, perpendicular angle π/2 and both cross-product orders. Use constant per-sample accumulators and disjoint scalar or component outputs. Match the available typed routes before advertising either precision.

## Resampling

For a whole image use `resampling::resize_into(src, mode, dst)?`.
The source and destination views supply the full shapes. Preserve the
same endpoint coordinates, nearest ties, linear arithmetic and destination
rounding as `resampling::resize_windowed_into(window, output_shape, mode, dst)` for
every Scalar type. See the [volume contract](../windows.md#operation-signatures).
Check against a hand-computed ramp and a partitioned resize in both modes.

StackChunk 349–555 uses explicit output sizes for resize and positive factors for resample. Round scaled sizes to nearest with midpoint away from zero and a minimum of one. For explicit resize the endpoint spacing is (input−1)/(output−1) unless either length is one, when spacing is one. Preserve the factor path's own spacing and missing source metadata behavior. Accept normalized nearest-neighbor and linear names including nn. Reject unknown names, zero lengths and nonpositive factors.

ChunkProcessing explicit-size resize uses the same endpoint mapping on Z, Y and X. When an input axis has one sample, every requested output coordinate on that axis maps to zero. A singleton output samples index zero. This revises the previous XY exterior rule independently of the historical StackProcessing spacing convention. Both nearest and linear must replicate a single 7 to a constant image and a 1×3 row to three identical rows at 3×3. Use global extents even for a partial destination. Explicit physical transforms retain their own background rules.

The native paths support the fixed scalar types from the [inventory](../../notes/INVENTORY.md#reading-the-tables). Explicit-size resize uses the [eight numeric types](../scalar-types.md) and also supports nearest sampling for Boolean images. Affine sampling remains Float32. Map a requested output range back to the required input planes, including the second plane for linear interpolation. Keep at most an adjacent pair for monotone Z traversal. Check [0,10] resized to three samples with linear interpolation → [0,5,10]. Test singleton axes, half-index nearest ties, integer rounding and a final partial slab. For euler2DTransform pin the native rotation center, units, translation direction, fill and conversion with off-center impulses before dispatch. A rotation may require a full plane.

qim3d stretch uses its own endpoint coordinates and interpolation orders 0–5. Higher-order spline prefiltering can require global state. downscale_img may return the original object. Preserve these semantics and each nonlinear warp's map and boundary mode in Python.

## Affine resampling

For 3D affine sampling, convert the public transform to `Affine3` once
before traversal. Matrix rows and the typed map must give bit-identical
results across X cuts, uneven Z slabs and dense storage. Keep validation,
the two cached owners and interpolation in a single non-generic kernel.
This does not require scratch or change the support region.

Map an XYZ index i to origin + direction × (spacing ⊙ i). Invert by subtracting origin, applying inverse direction and dividing by spacing. Supply the output-to-input transform explicitly. Preserve physical units and axis handedness. Reject invalid geometry before writing. StackAffineResampler 57–96 returns background whenever **any** input coordinate is below zero or ≥ size−1. Even the last exact integer index then gets background. This differs from clamped extension and also matters on singleton axes. Otherwise take floor and the next neighbor on each axis and interpolate X, Y, Z in that order with f32 fractions and the supplied typed interpolation rule.

Map the four corners for a single output slice or the eight corners for an affine box. Include upper interpolation neighbors, clip in the source domain and enumerate required grid cells. Verify coverage before dispatch. The existing stage can collect entire input and output lists. A bounded implementation needs a seekable reader or a proven live-set bound. Check translated and rotated ramps, non-unit anisotropic spacing, a missing corner cell, singular directions and the last-index background rule. Python shear3d, curve_warp and center_twist use different maps and nearest extension. A corner bound alone is insufficient for nonlinear transforms.
