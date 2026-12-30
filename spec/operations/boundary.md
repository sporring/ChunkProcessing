# Physical boundary rules

Use `Boundary` (also exported from `types`) for dense and windowed filters.
The rule describes the exterior of the logical image, independent of storage.

## Rust contract for v0.2.0

`Boundary<T = f64>` represents `Constant(value)`, `Nearest`, `Reflect`,
`Mirror` or `Periodic`. Its default is constant zero. A rank or morphology
filter takes a sample of its own type, preserving exact integers and floating
sign bits. Weighted filters take finite Float64 constants and convert at the
accumulation precision. Reject a nonfinite fill before writing the destination.
The constant travels with the rule, including in ordered derivative passes.
There is no second fill setting on a Rust filter.

Use `Kernel::new(weights)?.boundary(rule)` or
`Kernel::separable([kx, ky, kz])?.boundaries([z, y, x])`.
Use `Kernel::axis(axis, taps)?` for one pass. Call `convolve` or `correlate`
on a complete image, or `convolve_windowed` or `correlate_windowed` with
caller scratch. Fixed kernels need no scratch. Separable passes keep the same
typed rolling buffer and extend the input of **each pass** independently.
The last boundary setter replaces all three rules. In a fixed stencil at
a corner, the first out-of-domain constant in Z, Y, X order supplies the
sample. Flipping the kernel never changes the boundary mapping. Use the same
accumulator precision, ascending source offsets and typed stores as for zero.
Keep zero as the default for the short convolution and correlation calls.

On every axis the halo covers the in-domain portion of the footprint. A
periodic crossing needs both ends of that axis in global coordinates.
Check coverage before any output write. Never pad the source or allocate
storage proportional to the radius beyond the existing workspace bound.

An asymmetric X kernel [1, 2, 4] on [1, 3, 6] with exterior 10 gives
[45, 16, 34] by convolution and [24, 31, 55] by correlation. Check distinct
axis fills, wide and singleton supports, split owners, missing wrapped
coverage, unchanged guards and dense/window agreement for each rule.

`Boundary::map(self, index: i128, length: u64) -> Option<u64>` returns an
in-range index, or `None` for an empty axis or a fill value. For length
four the mappings outside either end are as follows.

| Rule | −2 | −1 | 4 | 5 |
|---|---|---|---|---|
| Zero | None | None | None | None |
| Constant | None | None | None | None |
| Reflect | 1 | 0 | 3 | 2 |
| Mirror | 2 | 1 | 2 | 1 |
| Nearest | 0 | 0 | 3 | 3 |
| Periodic | 2 | 3 | 0 | 1 |

`Periodic` means circular extension by the physical length. Reflect repeats
edges with period 2n. Mirror has period 2(n−1). Every mapped rule selects
index zero on a singleton axis. Zero always supplies zero. Constant uses
the specified exterior value or zero for operations without a fill
parameter. Keep the existing singleton median rule.

An interior seam always reads actual neighbors. Reject insufficient
coverage before writing. When using global coordinates, a rectangular
window crossing a periodic edge must span that physical axis. Other axes
retain their clipped support. Borrow opposite planes directly. Reuse
the existing bounded XYZ Gaussian ring even across periodic seams. No
extra allocations, padded image, or changes in arithmetic, pass order
or workspace formulas. Check both Gaussian orders against independent
modular indexing and compare partitioned results with the dense operation.
Use direct interior runs and resolve the boundary only where a tap can
cross an edge. Preserve tap order and signed zeros when loading a sample
from a different owner. In particular, a negative subnormal can round to
negative zero before the final tap of a Float32 pass.

## Periodic boundaries in a stream

The caller supplies periodic halos along streamed axes. ChunkProcessing
defines the support and index mapping. It never schedules a read, retains
an earlier batch or stages a period. Resident volume calls keep the same
periodic rule.

For a local Gaussian or median stencil on full XY planes, let the first
requested Z be `s`, the output count `B`, the physical depth `D` and the
active Z radius `r`. To avoid spanning the gap between opposite ends,
the caller may present a local domain of depth `B + 2r`. Local plane `j`
borrows physical plane `(s + j − r) mod D` using Euclidean modulo. Write
only local Z in `[r, r+B)` and return that output at global Z `s`. Preserve
the physical XY shape and its boundary rule. Size workspace for the
submitted shape. Repeated positions may refer to the same read-only
storage. Keep a singleton median axis singleton with effective radius zero.

This construction requires complete support for every requested output.
For multiple streamed axes that includes edges and corners. A caller
using global coordinates still gets a coverage error for a missing
opposite edge. Check the first and last batches against resident results,
including repeated planes for a radius larger than the depth.

## Bindings and numerical API revision 5

Use `boundary=` on Python filters and sampling plans. The image extension
names are `zero`, `reflect`, `mirror`, `nearest`, `periodic` and `constant`.
Map an upstream SciPy `mode="wrap"` to `boundary="periodic"` in the consumer.
Keep `mode` for resize interpolation, `grid_mode` for sampling coordinates,
and Sobel `directional="wrap"` for integer arithmetic. Resampling keeps its own coordinate conventions.

The .NET `Boundary` enum replaces the median Boolean and is also an optional
argument to `GaussianZyxInto` and `GaussianZyxWindowInto`. All four volume and window calls default to Zero.
Specify Constant and cval for a nonzero exterior. Median cval uses the
pixel type. Gaussian cval uses double precision.

The boundary codes keep the existing argument sizes and order. The median byte and region
argument B encode zero, reflect, mirror, nearest, periodic and constant
as 0–5. The dense filter byte and Gaussian region real[3] encode reflect,
mirror, nearest, periodic, constant and zero as 0–5. A zero-initialized
Gaussian region therefore keeps reflection. Validate codes before writes.
Revision 5 uses the median codes in real[0] and the fill in real[1] for
fixed and axis convolution and correlation. For constant median the low
sample-sized bytes of argument C hold the sample bits. Gaussian uses real[4]
for the constant. XY stencil codes 0–5 mean zero, nearest, reflect, mirror,
periodic and constant with the fill in real[0].

## Interior and edge equivalence

Classify a sample as interior on an axis of length n when its left and
right distances from the physical ends are both at least the radius.
When the two edge bands overlap, write each output exactly once. A tile
or vector block boundary never changes this classification.

For sampled Gaussian partials preserve Float64 pair differences, positive
response to an increasing ramp, farthest-first fused accumulation and the
typed store at the end of the pass. For matching integer derivatives keep
the Float64 line or ring and the single final nearest-even saturating
store. For dense Sobel preserve the directional evaluation order, reflected
neighbors and each profile's promotion and overflow rules. Check short
axes, exact support widths, block tails and physical faces against direct
indexing. Require bitwise equality to the previous implementation on
deterministic finite inputs. No new heap allocation or caller scratch.

## Default and binding policy for v0.2.0

Constant zero is the default in Rust, Python and .NET for the filters that
offer boundary selection, including Gaussian smoothing. Request reflection
explicitly for the previous Gaussian convention. This intentionally changes
edge values and can affect later passes and threshold decisions. Retain all
previous explicit choices. Resampling and algorithms with no boundary setting
have separate mathematical contracts.

Python convolution and correlation accept keyword-only `boundary="zero"`
and `cval=0`. The .NET volume and window methods take optional
`Boundary boundary = Boundary.Zero, double cval = 0`. The enum and string
codes in the bindings keep their established meanings. Only constant uses
the supplied fill. Plane finite differences retain the host's Z support
contract and select the XY rule. Sampled Gaussian derivative passes use
the same extension as smoothing including in antisymmetric pairs. For dense
gradient and Hessian analysis, apply extension separately at smoothing and
differencing for centered gradients and Hessians. For centered4, extend the
source before smoothing at exterior stencil positions, including on singleton
axes. Explicit nearest retains the original continuation.
