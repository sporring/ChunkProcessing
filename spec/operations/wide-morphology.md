# Widened integer grayscale morphology

Requested in the local numerical priorities update to qim3d `77be0fd`.
This is an opt-in whole-array calculation. Existing qim3d dispatch and
the default [typed non-flat arithmetic](qim3d-extensions.md#non-flat-grayscale-morphology)
stay unchanged. StackProcessing binary morphology is separate.

## Interface

`grey_plan(kind, dtype, footprint=None, origin=0, boundary="zero", cval=0,
*, size=None, axes=None, structure=None, arithmetic="typed")` accepts
`arithmetic="wide"` for non-flat erosion, dilation, opening, closing,
white_tophat and black_tophat. For example,

```python
plan = cp.grey_plan("opening", a.dtype, structure=heights, arithmetic="wide")
cache = np.empty(plan.workspace(a.shape), dtype=plan.workspace_dtype)
assert cache.nbytes == plan.workspace_bytes(a.shape)  # True
plan.apply_into(a, out, cache)
```

The matched private adapter takes lib first. Rust uses
`Neighborhood::structured_wide_with_workspace(src, op, heights: &[i64], work: &mut [i64], dst)`.
`structured_workspace_len(op, shape)` returns a count of elements, with the
same count for both profiles. Private `cp_v1_structured_wide_volume_T`
uses the structured ABI with signed 64-bit heights and work, in elements.
Use signed or unsigned 8-, 16- or 32-bit images, YX or ZYX with X
contiguous. The output has the input shape and type. Require an explicit
structure, no size, a matching optional Boolean footprint with at least
one vote and finite integral active heights of magnitude ≤ 2³². Snapshot
active heights and offsets in C order. Use the existing increasing
selected axes, anchor floor(size/2) + origin, scalar mode and
source-representable constant. Reject unsupported combinations, invalid
bounds, insufficient or incorrectly typed scratch and writable overlap
before mutation. Borrow inputs immutably and return the supplied output.

## Mathematical definition

For active offset u relative to the anchor and corresponding height h(u),
erosion E at p is min over u of a(p+u) − h(u). Dilation D at p is max
over u of a(p−u) + h(u). Opening is D(E(a)), closing is E(D(a)).
White top-hat is a − D(E(a)), black top-hat is E(D(a)) − a. Apply
reflect, mirror, nearest, periodic, zero or constant at each pass's physical border.
A constant exterior supplies cval before the active height adjustment.
Excluded axes have offset zero. Each pass requires its signed support,
reflected for dilation. A composition resolves second-pass locations
against the domain before fetching first-pass neighborhoods.

Keep all votes, intermediate pixels and differences in signed Int64.
Each expression combines at most two original samples and two heights,
so its magnitude is bounded by 2³⁴. Saturate exactly once to the
destination range after the complete operation. No rounding is necessary.
Check exact agreement with a direct arbitrary-precision integer reference.

## Memory

A single pass uses no caller scratch. For two passes let V be the
number of active votes, R the product of extents before X and W the
width. Cache S = min(V, max(1, R−1)) rows. The caller bound is
**8 × S × W bytes**, reused between rows. Allocate that many bytes
if omitted. Reject unaddressable sizes before allocation. The kernel
also has two machine words per cached row and fixed 64-sample accumulator
blocks. Typed and wide compound passes use a local table for S ≤ 128,
with capacity 256 machine words. Above that bound they request one heap
table of S entries before writing. The limit applies to slots, even if
the number of votes is higher. Single passes need no row tags.
The plan stores O(V) offsets and heights plus footprint metadata.
No widened source or destination image, padded volume or internal
scheduling. Keep the existing typed workspace for default calls.

## Independent witnesses and compatibility

For constant UInt32 100 with [0,0,4], every reflected erosion vote
set is [100,100,96]. The minimum is 96. Opening restores 100 and
the white top-hat is zero. On SciPy 1.18.1, macOS arm64, the observed
results were 100, 104 and 4294967292. No input or intermediate requires
overflow. The discrepancy does not justify a different UInt32 definition.

For UInt8 [0,1,2] and [0,4,0], exact erosion is [−4,−3,−2]. The final
UInt8 erosion is [0,0,0]. In opening those negative values are still
needed, so the final result is [0,1,2]. The typed erosion wraps to
[252,253,254]. SciPy 1.18.1 on the same host gave [0,0,1]. Preserve
the old typed tests and record the external observations separately.
A host that adopts the new policy must also cover its fallback routes
so installing a native build cannot silently change the result.
