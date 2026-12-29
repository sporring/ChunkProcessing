# Physical boundary rules

Use `Boundary` (also exported from `types`) for both dense filters and
windowed Gaussian and median. The native encodings and operation defaults
remain compatible with earlier calls.
Specialized calls with a restricted set of modes retain their restrictions.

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

## Bindings and numerical API revision 3

Use `boundary=` on Python filters and sampling plans. The image extension
names are `zero`, `reflect`, `mirror`, `nearest`, `periodic` and `constant`.
Map an upstream SciPy `mode="wrap"` to `boundary="periodic"` in the consumer.
Keep `mode` for resize interpolation, `grid_mode` for sampling coordinates,
and Sobel `directional="wrap"` for integer arithmetic. Sampling and plane
stencils keep their specialized sets of supported values.

The .NET `Boundary` enum replaces the median Boolean and is also an optional
argument to `GaussianZyxInto` and `GaussianZyxWindowInto`. Defaults remain
Zero for median and Reflect for Gaussian. All four median and Gaussian
volume/window calls support Periodic. Operations without a configurable
fill value use zero for Constant.

The boundary codes keep the existing argument sizes and order. The median byte and region
argument B encode zero, reflect, mirror, nearest, periodic and constant
as 0–5. The dense filter byte and Gaussian region real[3] encode reflect,
mirror, nearest, periodic, constant and zero as 0–5. A zero-initialized
Gaussian region therefore keeps reflection. Validate codes before writes.
Revision 3 adds codes and retains the native operation meanings from revision 2.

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
