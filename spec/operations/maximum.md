# Neighborhood maximum

**Status** — Reference tested for qim3d. The [Rust window API](../windows.md) supports ranks 1–4. The [dense bindings](../scalar-types.md) support centered 3 × 3 × 3 maximum and minimum for all eight numeric types and Boolean masks. Minimum uses identical support and total ordering with the comparison reversed. The StackProcessing maximum plane path accepts UInt16.

The [specialized extrema kernel](../../crates/chunkprocessing/src/morphology/extrema.rs)
implements grayscale erosion and dilation with a symmetric, flat rectangular
footprint of radius one on each selected axis. The complete-view and
windowed minimum and maximum functions remain available at the crate root.

## Client behavior

[qim3d 1.7.0 filters.maximum](https://github.com/qim-center/qim3d/blob/6bebbc454d45f562ebd219231e6bccadf95a6c1c/qim3d/filters/_common_filter_methods.py#L554) with `size=3` calls SciPy on NumPy input. The [Maximum class](https://github.com/qim-center/qim3d/blob/6bebbc454d45f562ebd219231e6bccadf95a6c1c/qim3d/filters/_common_filter_methods.py#L165) wraps that function. Omitting both size and footprint raises RuntimeError at the function and ValueError at construction. Preserve class and keyword behavior. Use fallback for unsupported footprints, origins, border modes, dtypes, strides and Dask.

StackProcessing has no corresponding public neighborhood maximum at [291d7e5](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackChunk.fs#L1901). Its pairwise maximum and [binary dilation](binary-morphology.md) have separate contracts. A new stage such as `neighborhoodMaximum` would need its own wrapper.

## Numerical contract

Return the largest sample within one step on every active axis, including the center. Preserve shape and dtype exactly. Use half-sample reflection at physical boundaries. At radius one reflection repeats the edge value. A singleton axis maps to itself. For [1,4,2,9,3] the result is [4,4,9,9,9]. A split after the third sample must still expose the 9 to its left neighbor.

Fixtures are native-endian UInt16, dense ZYX with X contiguous. The Rust rank 1–4 generalization selects axes explicitly. A scalar size of 3 in qim3d acts on *all* axes. For TZYX, a spatial-only maximum needs size (1,3,3,3). Preserve that distinction.

## Region and memory contract

For `maximum_into(src, axes, dst)`, a full X row may reduce the other active axes first and then take the three-sample X maximum. Retain the original neighbors until their last use, including across X cells. This must use the caller's destination and constant local state without a temporary row allocation. Check short rows, vector tails, padding and inactive axes against a direct neighborhood oracle.

Expand each active axis of the output by one on each side, clipped to the physical domain. Start with dense views and slabs. B consecutive full output planes need at most B + 2 input planes. Also accept a [local grid of borrowed subvolumes](../../DESIGN.md#multidimensional-chunk-neighborhoods) covering the same box. Use a single pass with constant index state, no heap scratch and direct writes to disjoint caller storage. Reject absent internal neighbors, overflow, invalid axes, incompatible sizes and overlap before writing. Retain owners until the last read. Return the supplied compatible Python output by identity.

## Grid example

The [seam fixture](../../tests/fixtures/maximum.json) divides a 3 × 5 × 7 volume into cells of nominal shape 1 × 2 × 3 in ZYX order. There are 27 cells. The final Y and X intervals each have length one. The impulse at (1,2,3) occupies the first voxel of cell (1,1,1). Its value 65535 reaches all the following outputs across different kinds of boundaries.

| Output voxel | Output cell | Boundary crossed |
|---|---|---|
| (1,2,2) | (1,1,0) | X face |
| (1,1,2) | (1,0,0) | Y and X edge |
| (0,1,2) | (0,0,0) | Z, Y and X corner |

Exactly the box `[0,3) × [1,4) × [2,5)` must light up. The Python reference filters a clipped dense input view for each output cell and checks the valid samples. Future Rust grid tests must repeat this with separately owned cells and write only the requested output. Omit cell (1,1,1) when computing cell (0,0,0) to test missing corner coverage.

## Evidence

The [cases](../../tests/fixtures/maximum.json) encode a line or one nonzero voxel in an otherwise zero volume. Each expected box is half-open, with low and high ZYX corners. The [checker](../../reference/qim3d/filters.py) compares function and class results, cuts slabs on all three axes and exercises singleton, corner, seam, partial block and time-axis behavior. The [binding tests](../../bindings/python/test_native.py) check dense calls, sentinel regions, borrowed addresses and error-before-write. Test coordinate mapping independently because several boundary policies yield identical maxima.
