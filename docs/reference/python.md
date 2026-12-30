# Python API reference

Import `chunkprocessing` as `cp` to use the numerical operations described here.
The [API guide](../API.md) introduces the design and shows how to allocate outputs
and reuse scratch. This reference covers v0.2.0 in development. For supported
layouts and numerical conventions, see the [Python contract](../../spec/python.md).

## Contents

- [Working with arrays](#working-with-arrays)
- [Backend selection](#backend-selection)
- [Intensity and masks](#intensity-and-masks)
- [Neighborhood filters](#neighborhood-filters)
- [Convolution and smoothing](#convolution-and-smoothing)
- [Derivatives and tensors](#derivatives-and-tensors)
- [Vector and matrix operations](#vector-and-matrix-operations)
- [Subpixel geometry](#subpixel-geometry)
- [Labels and distances](#labels-and-distances)
- [Resampling](#resampling)
- [Fourier transforms](#fourier-transforms)
- [Borrowed windows](#borrowed-windows)
- [Neighborhood plans](#neighborhood-plans)
- [Tensor plans](#tensor-plans)
- [Sampling plans](#sampling-plans)
- [FFT plans](#fft-plans)
- [TIFF](#tiff)
- [Zarr](#zarr)
- [HDF5](#hdf5)

## Working with arrays

Process NumPy arrays synchronously with the matching Rust library.

Most image operations write into a destination supplied by the caller and
return that same array. Labeling returns a component count, and float_bounds
returns scalar values. The binding borrows pixel data without copying it.
Keep inputs unchanged and writable arrays disjoint for the duration of a call.
Do not resize or access writable storage concurrently while a call is running.

Arrays must normally be native-endian, aligned and C-contiguous. Sampling also
accepts supported positive-stride source channels, crops and transposes.
Spatial shapes are (height, width) or (depth, height, width). Common real
dtypes are uint8, int8, uint16, int16, uint32, int32, float32 and float64.
Masks use bool by default, while PackedMask borrows native UInt64 words.
Threshold, minimum, maximum, median, labeling, EDT and point sampling also
accept int64 and uint64. FFT plans use complex64 for complex input and spectra.
Plan scratch sizes count elements unless the documentation specifies bytes.

The wheel loads its accompanying numerical library. For a source build or an
explicit override, set CHUNKPROCESSING_LIB before the first call. Alternatively,
open_backend() selects a library explicitly. Missing or incompatible builds raise
BackendUnavailableError. Invalid parameters, incompatible buffers and
insufficient scratch generally raise ValueError. Discard output if execution fails.

`cp.API_REVISION` is `11` for this interface.

## Backend selection

### `cp.open_backend`

```python
cp.open_backend(path=None)
```

Select and validate a numerical library before supplying any arrays.

**Parameters**

- `path` (`str or path-like, optional`) — Explicit library file. If omitted, use the current CHUNKPROCESSING_LIB override or, if unset, the library shipped with the wheel.

**Returns**

- `backend` — Cached object with the same numerical methods and plans as this module. Retain it across calls. Its selection stays fixed even if the environment changes. Restart after replacing a binary in place.

**Raises**

- `BackendUnavailableError` — Missing library, wrong ABI, insufficient API revision or missing export. An invalid override never falls back to the bundled library.

### `cp.BackendUnavailableError`

The selected numerical library could not be loaded or matched.

## Intensity and masks

### `cp.threshold_into`

```python
cp.threshold_into(src, level, out)
```

Write strict src > level into a Boolean array of rank 1–4.

**Parameters**

- `src` (`ndarray`) — Rank 1 to 4, numeric or Boolean.
- `level` (`scalar`) — Finite threshold in the source range. Use an integer for integer data. For 64-bit integer inputs, Boolean and floating levels are rejected.
- `out` (`ndarray of bool`) — Same shape as src. Equality gives False.

**Returns**

- `ndarray` — The supplied output array.

**Examples**

```pycon
>>> import chunkprocessing as cp
>>> import numpy as np
>>> x = np.array([4, 5, 6], dtype=np.uint16)
>>> cp.threshold_into(x, 5, np.empty(x.shape, dtype=bool)).tolist()
[False, False, True]
```

### `cp.stretch_into`

```python
cp.stretch_into(src, in_lo, in_hi, out_lo, out_hi, out)
```

Stretch intensities directly into a possibly different numeric dtype.

**Parameters**

- `src` (`ndarray`) — Nonempty dense numeric input of rank 1 to 4.
- `in_lo` (`float`) — Finite lower input clipping point.
- `in_hi` (`float`) — Finite upper input clipping point, strictly greater than in_lo.
- `out_lo` (`float`) — Output endpoint at and below in_lo.
- `out_hi` (`float`) — Output endpoint at and above in_hi. Smaller values invert the contrast.
- `out` (`ndarray`) — Same shape in the chosen result dtype, disjoint from the source.

**Returns**

- `ndarray` — The supplied destination.

**Notes**

Supply matching nonempty dense arrays of rank 1–4. The finite input
bounds must increase. Output bounds may coincide or decrease. Samples
outside the window map to the corresponding endpoint. Use Float64
arithmetic for Int32, UInt32 or Float64 on either side, Float32
otherwise. Integer stores round to nearest even and saturate, with
NaN mapping to zero. Floating outputs preserve NaN. Rounding just once
can give a different result from stretching into an integer temporary
and converting that temporary to a second type.

**Examples**

```pycon
>>> import chunkprocessing as cp
>>> import numpy as np
>>> x = np.array([-1, 0, 0.5, 1, 2], dtype=np.float32)
>>> out = np.empty(x.shape, dtype=np.uint8)
>>> cp.stretch_into(x, 0, 1, 255, 0, out).tolist()
[255, 255, 128, 0, 0]
```

### `cp.PackedMask`

```python
cp.PackedMask(words, width)
```

Borrow dense native UInt64 words with a logical pixel width.

**Parameters**

- `words` (`ndarray`) — C-contiguous native uint64 words. X runs from low to high bits within each word.
- `width` (`int`) — Unpadded number of pixels per row. The last storage dimension is ceil(width/64).

**Notes**

The last axis has ceil(width / 64) words. Low X occupies the low bits.
Inputs must have zero high padding. Writable destinations may be uninitialized.
Use empty(shape) to allocate or pass a caller-owned ndarray and width.

### `cp.PackedMask.empty`

```python
cp.PackedMask.empty(shape)
```

Allocate uninitialized packed storage for a positive logical shape.

**Parameters**

- `shape` (`tuple of int`) — Positive pixel extents of rank 1 to 4, including the unpadded width.

**Returns**

- `PackedMask` — Uninitialized words with the requested pixel shape.

### `cp.PackedMask.shape`

Return the mask shape in pixels, excluding padding at the end of each row.

### `cp.PackedMask.words`

Return the original UInt64 array containing the packed mask without copying its data.

### `cp.pack_mask_into`

```python
cp.pack_mask_into(src, out)
```

Pack a dense NumPy bool array into out. Any nonzero byte means true.

**Parameters**

- `src` (`ndarray`) — Dense Boolean input, with X on the last axis.
- `out` (`PackedMask`) — Writable packed rows with the same logical shape.

**Returns**

- `PackedMask` — The supplied packed destination.

### `cp.unpack_mask_into`

```python
cp.unpack_mask_into(src, out)
```

Write canonical 0/1 bytes to a matching NumPy bool array.

**Parameters**

- `src` (`PackedMask`) — Borrowed input with zero high padding.
- `out` (`ndarray`) — Writable bool pixels with the unpacked shape.

**Returns**

- `ndarray` — The supplied destination.

### `cp.threshold_packed_into`

```python
cp.threshold_packed_into(src, level, out)
```

Write the strict UInt16 comparison src > level into a PackedMask.

**Parameters**

- `src` (`ndarray`) — Dense uint16 source.
- `level` (`int`) — Strict threshold in the source range. Equality produces false.
- `out` (`PackedMask`) — Writable packed rows with the same logical shape.

**Returns**

- `PackedMask` — The supplied packed destination.

### `cp.compare_packed_into`

```python
cp.compare_packed_into(a, b, op, out)
```

Compare UInt16 arrays into a PackedMask using eq, ne, lt, le, gt or ge.

**Parameters**

- `a` (`ndarray`) — Dense uint16 left operand.
- `b` (`ndarray`) — Dense uint16 right operand.
- `op` (`str`) — Pairwise relation, one of eq, ne, lt, le, gt or ge.
- `out` (`PackedMask`) — Writable packed rows with the same logical shape.

**Returns**

- `PackedMask` — The supplied packed destination.

### `cp.packed_logic_into`

```python
cp.packed_logic_into(a, b, op, out)
```

Combine PackedMask inputs using and, or, xor or difference (a AND NOT b).

**Parameters**

- `a` (`PackedMask`) — Borrowed left operand with zero high padding.
- `b` (`PackedMask`) — Borrowed right operand with zero high padding.
- `op` (`str`) — One of and, or, xor or difference. Difference keeps bits in a that are absent from b.
- `out` (`PackedMask`) — Writable packed rows with the same logical shape.

**Returns**

- `PackedMask` — The supplied packed destination.

### `cp.packed_not_into`

```python
cp.packed_not_into(src, out)
```

Complement a PackedMask and clear high padding in each output row.

**Parameters**

- `src` (`PackedMask`) — Borrowed input with zero high padding.
- `out` (`PackedMask`) — Writable packed rows with the same logical shape.

**Returns**

- `PackedMask` — The supplied packed destination.

### `cp.packed_count`

```python
cp.packed_count(src)
```

Return the exact number of foreground pixels in a PackedMask.

**Parameters**

- `src` (`PackedMask`) — Borrowed input with zero high padding.

**Returns**

- `int` — Number of set pixels, excluding padding.

### `cp.packed_zonohedral_into`

```python
cp.packed_zonohedral_into(src, op, radius, out, *, scratch=None)
```

Apply a directional approximation of a disk in YX or a ball in ZYX.

**Parameters**

- `src` (`PackedMask`) — Borrowed input with zero high padding.
- `op` (`str`) — One of dilate, erode, open or close. Each directional pass uses zero exterior.
- `radius` (`int`) — Radius from 0 to 32. Zero copies the input.
- `out` (`PackedMask`) — Writable packed rows with the same logical shape.
- `scratch` (`PackedMask`) — Separate mask of matching shape. Required for positive radius.

**Returns**

- `PackedMask` — The supplied packed destination.

**Notes**

Select dilate, erode, open or close. Use zero exterior at each
directional pass. Erosion reflects the dilation offsets and reverses
the pass order. For radii 1–32 supply a separate PackedMask
scratch volume of the same shape. Radius zero copies without scratch.
Return out. For arbitrary footprints use grey_plan on dense arrays.

## Neighborhood filters

### `cp.minimum_into`

```python
cp.minimum_into(src, out, *, policy='total')
```

Replace each voxel with the smallest value in a centered 3×3 or 3×3×3 neighborhood with reflected edges.

**Parameters**

- `src` (`ndarray`) — Nonempty YX image or ZYX volume. Numeric and Boolean samples are supported.
- `out` (`ndarray`) — Writable destination with the input shape and dtype.
- `policy` (`{"total", "propagate"}, optional`) — For floats select total ordering or propagate any active NaN. Propagation requires a flat footprint.

**Returns**

- `ndarray` — The supplied output array.

**Notes**

Each result uses radius one on all three axes. No image scratch is needed.

### `cp.maximum_into`

```python
cp.maximum_into(src, out, *, policy='total')
```

Replace each voxel with the largest value in a centered 3×3 or 3×3×3 neighborhood with reflected edges.

**Parameters**

- `src` (`ndarray`) — Nonempty YX image or ZYX volume. Numeric and Boolean samples are supported.
- `out` (`ndarray`) — Writable destination with the input shape and dtype.
- `policy` (`{"total", "propagate"}, optional`) — For floats select total ordering or propagate any active NaN. Propagation requires a flat footprint.

**Returns**

- `ndarray` — The supplied output array.

**Notes**

Each result uses radius one on all three axes. No image scratch is needed.

### `cp.median_into`

```python
cp.median_into(src, radius, out, *, boundary='zero', cval=0, scratch=None, policy='total')
```

Replace each voxel with the median of an odd neighborhood that skips singleton axes.

**Parameters**

- `src` (`ndarray`) — Nonempty YX image or ZYX volume. Numeric and Boolean samples are supported.
- `radius` (`int`) — Nonnegative radius. Width is 2*radius + 1.
- `out` (`ndarray`) — Writable destination with the input shape and dtype.
- `boundary` (`str, optional`) — Choose zero (default), reflect, mirror, nearest, periodic or constant. Constant uses cval.
- `scratch` (`ndarray, optional`) — Flat writable workspace in the source dtype, disjoint from src and out. The minimum is width**k elements, where k counts axes longer than one. Omit for minimum allocation. If the preferred length is available, the kernel may overwrite that entire prefix. Pass only the minimum slice to preserve the rest of a larger array.
- `policy` (`{"total", "propagate"}, optional`) — Floats use total order by default. Only floating inputs accept "propagate", which returns NaN for any NaN in the neighborhood.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray` — The supplied output array.

**Notes**

Rank the whole neighborhood together. A length-one axis contributes
one position. For a YX image or explicit footprint use median_plan.

**Examples**

```pycon
>>> import chunkprocessing as cp
>>> import numpy as np
>>> src = np.arange(125, dtype=np.uint16).reshape(5, 5, 5)
>>> n = cp.median_preferred_scratch_len(src.shape, src.dtype, 2)
>>> work = np.empty(n, dtype=src.dtype)
>>> dst = cp.median_into(src, 2, np.empty_like(src), scratch=work)
>>> int(dst[2, 2, 2]), int(dst[0, 0, 0])
(62, 0)
```

### `cp.median_preferred_scratch_len`

```python
cp.median_preferred_scratch_len(shape, dtype, radius)
```

Return the preferred flat workspace length for median_into.

**Parameters**

- `shape` (`tuple of int`) — Positive YX or ZYX dimensions.
- `dtype` (`numpy.dtype`) — Native input dtype.
- `radius` (`int`) — Nonnegative median radius.

**Returns**

- `int` — Input elements per concurrent call. For uint8 and uint16 inputs with three nonsingleton axes, supplying this many enables rolling histograms at radii 2 and 3. Other cases return the minimum.

**Notes**

A flat buffer can be reused without clearing. The returned length
applies to median_into. For median_plan use plan.workspace(shape).

### `cp.median_plan`

```python
cp.median_plan(dtype, size=None, footprint=None, origin=0, boundary='zero', cval=0, *, axes=None, policy='total')
```

Prepare a median filter for a box or Boolean footprint, selecting the upper middle sample for even counts.

**Parameters**

- `dtype` (`dtype-like`) — Source sample type.
- `size` (`int or tuple of int, optional`) — Positive widths on the selected axes.
- `footprint` (`ndarray of bool, optional`) — Active votes on the selected axes. At least one entry must be true.
- `origin` (`int or tuple of int, optional`) — Anchor offset from floor(size/2) on each selected axis.
- `boundary` (`str, optional`) — Physical border rule. Choose reflect (repeat endpoints), mirror, nearest, periodic, zero or constant.
- `cval` (`scalar, optional`) — Exterior value for constant boundaries.
- `axes` (`tuple of int, optional`) — Distinct axes in pass order. Negative indices count from the end. Default is all axes.
- `policy` (`{"total", "propagate"}, optional`) — For floats select total ordering or propagate any active NaN. Propagation requires a flat footprint.

**Returns**

- `neighborhood plan` — Call apply_into(src, out, work=None) on YX or ZYX arrays. workspace(shape) counts flat workspace_dtype elements. workspace_bytes(shape) gives bytes. The plan allocates scratch when omitted.

**Notes**

Use one of size or footprint. Each selected footprint entry contributes, even on
singleton axes. For integer rank filters a float32 or float64 output converts
only the selected value.

**Examples**

```pycon
>>> import chunkprocessing as cp
>>> import numpy as np
>>> a = np.arange(9, dtype=np.int16).reshape(3, 3)
>>> plan = cp.median_plan(a.dtype, size=3)
>>> work = np.empty(plan.workspace(a.shape), plan.workspace_dtype)
>>> int(plan.apply_into(a, np.empty_like(a), work)[1, 1])
4
```

### `cp.disk_into`

```python
cp.disk_into(src, op, radius, out, *, approximate=False, scratch=None)
```

Filter a YX image with a disk centered at each pixel and zero exterior.

**Parameters**

- `src` (`ndarray`) — Dense scalar image in YX order.
- `op` (`str`) — Select minimum, maximum, dilation, opening, closing, white_tophat or black_tophat.
- `radius` (`int`) — Disk radius in pixels.
- `out` (`ndarray`) — Disjoint writable image matching src.
- `approximate` (`bool`) — Use the line-pass approximation instead of the Euclidean disk.
- `scratch` (`ndarray, optional`) — Disjoint flat buffer of the same dtype. Omit to allocate the required storage for this call.

**Returns**

- `ndarray` — The supplied output array.

### `cp.grey_plan`

```python
cp.grey_plan(kind, dtype, footprint=None, origin=0, boundary='zero', cval=0, *, size=None, axes=None, structure=None, arithmetic='typed', policy='total')
```

Prepare a reusable neighborhood filter for local extrema or grayscale morphology.

**Parameters**

- `kind` (`str`) — Choose minimum, maximum, erosion, dilation, opening, closing, white_tophat or black_tophat.
- `dtype` (`dtype-like`) — Source sample type.
- `footprint` (`ndarray of bool, optional`) — Active votes on the selected axes. At least one entry must be true.
- `origin` (`int or tuple of int, optional`) — Anchor offset from floor(size/2) on each selected axis.
- `boundary` (`str or tuple of str, optional`) — Reflect, mirror, nearest, periodic, zero or constant in lowercase. Rectangular extrema also accept one boundary per selected axis.
- `cval` (`scalar, optional`) — Exterior value for constant boundaries.
- `size` (`int or tuple of int, optional`) — Positive widths on the selected axes.
- `axes` (`tuple of int, optional`) — Distinct axes in pass order. Negative indices count from the end. Default is all axes.
- `structure` (`ndarray, optional`) — Non-flat heights for morphology. With no footprint, the whole structure is active.
- `arithmetic` (`{"typed", "wide"}, optional`) — Wide uses int64 scratch for integer non-flat morphology and saturates once at the final write.
- `policy` (`{"total", "propagate"}, optional`) — For floats select total ordering or propagate any active NaN. Propagation requires a flat footprint.

**Returns**

- `neighborhood plan` — Call apply_into(src, out, work=None) on YX or ZYX arrays. workspace(shape) counts flat workspace_dtype elements. workspace_bytes(shape) gives bytes. The plan allocates scratch when omitted.

**Notes**

Supply size, footprint or a structure. Integer minimum and maximum can write
float32 or float64. Dilation reverses the footprint offsets.

## Convolution and smoothing

### `cp.convolve_into`

```python
cp.convolve_into(src, weights, out, *, boundary='zero', cval=0)
```

Convolve with a centered YX or ZYX kernel and a selectable exterior.

**Parameters**

- `src` (`ndarray`) — Aligned dense input in YX or ZYX order. Keep it unchanged throughout the call.
- `weights` (`ndarray`) — Odd YX or ZYX kernel. A weight at offset d multiplies the sample at p − d. Use float64 for float64 input and float32 otherwise.
- `out` (`ndarray`) — Writable output matching the source shape and dtype. Use disjoint storage.
- `boundary` (`str, optional`) — Choose zero (default), constant, reflect, mirror, nearest or periodic.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray` — The supplied destination.

### `cp.convolve_axis_into`

```python
cp.convolve_axis_into(src, axis, taps, out, *, boundary='zero', cval=0)
```

Convolve along a YX or ZYX axis with a selectable exterior.

**Parameters**

- `src` (`ndarray`) — Aligned dense input in YX or ZYX order. Keep it unchanged throughout the call.
- `axis` (`int`) — Zero-based array axis in YX or ZYX order.
- `taps` (`ndarray`) — Odd kernel reversed about its center for convolution. Use float64 for float64 input and float32 otherwise.
- `out` (`ndarray`) — Writable output matching the source shape and dtype. Use disjoint storage.
- `boundary` (`str, optional`) — Choose zero (default), constant, reflect, mirror, nearest or periodic.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray` — The supplied destination.

### `cp.correlate_into`

```python
cp.correlate_into(src, weights, out, *, boundary='zero', cval=0)
```

Cross-correlate using samples at p + d for weights at offset d.

**Parameters**

- `src` (`ndarray`) — YX image or ZYX volume with 8-, 16- or 32-bit integers, float32 or float64.
- `weights` (`ndarray`) — Finite odd-sized YX or ZYX kernel in stored order, with no axis reversal. Use float64 for float64 input and float32 otherwise.
- `out` (`ndarray`) — Writable destination with the input shape and dtype.
- `boundary` (`str, optional`) — Choose zero (default), constant, reflect, mirror, nearest or periodic.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray` — The supplied output array.

**Notes**

Use an asymmetric kernel to distinguish this operation from flipped convolution.
The accumulator precision matches convolve_into.

### `cp.box_into`

```python
cp.box_into(src, radius, out, *, boundary='zero', cval=0, scratch=None)
```

Average a rectangular neighborhood with separable uniform weights.

**Parameters**

- `src` (`ndarray`) — Contiguous YX or ZYX image of a supported real dtype.
- `radius` (`int or tuple`) — Half-width per axis in array order. A scalar applies to all axes.
- `out` (`ndarray`) — Matching writable image.
- `boundary` (`str`) — Physical extension rule. The default uses zero.
- `cval` (`float`) — Exterior sample for constant extension.
- `scratch` (`ndarray or None`) — Writable flat scratch in the source dtype. Reserve one plane for YX and 1 + min(depth, 2 * radius_z + 1) planes for ZYX.

**Returns**

- `ndarray` — The supplied destination.

### `cp.gaussian_into`

```python
cp.gaussian_into(src, sigma, out, *, order=0, radius=None, scratch=None, boundary='zero', cval=0, axes=None, policy='standard')
```

Smooth selected axes or compute one floating first partial with order.

**Parameters**

- `src` (`ndarray`) — Nonempty numeric YX or ZYX array.
- `sigma` (`float or tuple of float`) — Nonnegative Gaussian scales in samples. Zero skips the corresponding axis.
- `out` (`ndarray`) — Same shape and dtype, or float32 or float64 for integer input with at least one positive smoothing scale.
- `order` (`int or tuple of int, optional`) — Zero smooths. For one first partial specify a single 1 and otherwise zeros. First partials require matching floats, increasing axes and a single boundary rule.
- `radius` (`int or tuple of int, optional`) — Nonnegative support radius per selected axis. Default is floor(4*sigma + 0.5).
- `scratch` (`ndarray, optional`) — Flat output-typed scratch. For mixed types, reordered axes or per-axis rules use max(src.shape) elements. Otherwise use H*W*max(0, number of positive scales - 1). Allocated if omitted.
- `boundary` (`str or tuple of str, optional`) — Reflect, mirror, nearest, periodic, zero or constant in lowercase, once or per selected axis. The default is zero. Reflect repeats the edge sample. Use nearest to replicate the edge or constant with cval for a fixed exterior.
- `cval` (`scalar, optional`) — Exterior value for constant boundaries.
- `axes` (`tuple of int, optional`) — Distinct axes in pass order. Negative indices count from the end. Default is all axes.
- `policy` (`{"standard", "propagate", "auto"}, optional`) — For matching floats select propagate to omit zero taps and propagate active NaNs and infinity signs. Auto uses standard smoothing unless samples or constant padding contain negative zero, nonfinite samples or magnitudes above one quarter of the Float64 maximum. Padding must be finite. Auto and propagate require order zero.

**Returns**

- `ndarray` — The supplied output array.

**Notes**

Also exported as gaussian_into. Values are stored in the destination dtype
between separable passes. Matching integer smoothing uses Float64
sums and truncates toward zero after each pass. Choose a floating
output to retain fractional values. Changing boundary leaves the support
and axis order unchanged. Float64 propagation preserves finite constants
and local bounds without a preliminary scan. Standard smoothing can round
a finite constant by a few last bits. Auto decides once for the whole
array with at most one bounds scan. Use an explicit policy if processing
independent regions must give the same rounding throughout.

### `cp.gaussian_zyx_into`

```python
cp.gaussian_zyx_into(src, sigma, out, *, order=0, radius=None, scratch=None, boundary='zero', cval=0, axes=None, policy='standard')
```

Smooth selected axes or compute one floating first partial with order.

**Parameters**

- `src` (`ndarray`) — Nonempty numeric YX or ZYX array.
- `sigma` (`float or tuple of float`) — Nonnegative Gaussian scales in samples. Zero skips the corresponding axis.
- `out` (`ndarray`) — Same shape and dtype, or float32 or float64 for integer input with at least one positive smoothing scale.
- `order` (`int or tuple of int, optional`) — Zero smooths. For one first partial specify a single 1 and otherwise zeros. First partials require matching floats, increasing axes and a single boundary rule.
- `radius` (`int or tuple of int, optional`) — Nonnegative support radius per selected axis. Default is floor(4*sigma + 0.5).
- `scratch` (`ndarray, optional`) — Flat output-typed scratch. For mixed types, reordered axes or per-axis rules use max(src.shape) elements. Otherwise use H*W*max(0, number of positive scales - 1). Allocated if omitted.
- `boundary` (`str or tuple of str, optional`) — Reflect, mirror, nearest, periodic, zero or constant in lowercase, once or per selected axis. The default is zero. Reflect repeats the edge sample. Use nearest to replicate the edge or constant with cval for a fixed exterior.
- `cval` (`scalar, optional`) — Exterior value for constant boundaries.
- `axes` (`tuple of int, optional`) — Distinct axes in pass order. Negative indices count from the end. Default is all axes.
- `policy` (`{"standard", "propagate", "auto"}, optional`) — For matching floats select propagate to omit zero taps and propagate active NaNs and infinity signs. Auto uses standard smoothing unless samples or constant padding contain negative zero, nonfinite samples or magnitudes above one quarter of the Float64 maximum. Padding must be finite. Auto and propagate require order zero.

**Returns**

- `ndarray` — The supplied output array.

**Notes**

Also exported as gaussian_into. Values are stored in the destination dtype
between separable passes. Matching integer smoothing uses Float64
sums and truncates toward zero after each pass. Choose a floating
output to retain fractional values. Changing boundary leaves the support
and axis order unchanged. Float64 propagation preserves finite constants
and local bounds without a preliminary scan. Standard smoothing can round
a finite constant by a few last bits. Auto decides once for the whole
array with at most one bounds scan. Use an explicit policy if processing
independent regions must give the same rounding throughout.

## Derivatives and tensors

### `cp.gaussian_derivative_into`

```python
cp.gaussian_derivative_into(src, sigma, out, *, order, axes=None, radius=None, boundary='zero', cval=0, scratch=None)
```

Write Gaussian derivatives of orders 0–6 in selected axis order.

**Parameters**

- `src` (`ndarray`) — Nonempty numeric YX or ZYX array.
- `sigma` (`float or tuple of float`) — Nonnegative Gaussian scales in samples. Zero skips the corresponding axis.
- `out` (`ndarray`) — Same shape. Match the input type or use float32 or float64 for integer input.
- `order` (`int or tuple of int`) — Orders 0 to 6 in axes order, including at least one derivative.
- `axes` (`tuple of int, optional`) — Distinct axes in pass order. Negative indices count from the end. Default is all axes.
- `radius` (`int or tuple of int, optional`) — Nonnegative support radius per selected axis. Default is floor(4*sigma + 0.5).
- `boundary` (`str or tuple of str, optional`) — Reflect, mirror, nearest, periodic, zero or constant in lowercase, once or per selected axis.
- `cval` (`scalar, optional`) — Exterior value for constant boundaries.
- `scratch` (`ndarray, optional`) — For floating output, max(src.shape) output elements. For matching integers, supply gaussian_derivative_workspace_bytes(...) // 8 float64 elements. Allocate automatically if omitted.

**Returns**

- `ndarray` — The supplied output array.

**Notes**

Integer results round once to nearest even with saturation. Floating
outputs store in destination precision after each axis. A zero
scale skips even a requested derivative. For a single first partial
in increasing axis order, gaussian_into uses the same coefficients
with up to two temporary XY planes. This call needs only one
longest line for floating output.

### `cp.gaussian_derivative_workspace_bytes`

```python
cp.gaussian_derivative_workspace_bytes(shape, dtype, sigma, *, order, axes=None, radius=None, boundary='zero')
```

Return scratch bytes for matching integer Gaussian derivatives.

**Parameters**

- `shape` (`tuple of int`) — Complete logical dimensions in array order. Use ZYX for volumes.
- `dtype` (`dtype-like`) — Source sample type.
- `sigma` (`float or tuple`) — Scales in sample units. Zero skips the corresponding pass.
- `order` (`int or tuple`) — Orders 0 to 6 in pass order, including at least one derivative.
- `axes` (`tuple of int`) — Distinct axes in pass order. By default use all axes.
- `radius` (`int or tuple`) — Half widths, defaulting to floor(4*sigma + 0.5).
- `boundary` (`str or tuple`) — Extension per selected axis. Choose zero (default), constant, reflect, mirror, nearest or periodic.

**Returns**

- `int` — Number of bytes. Divide by eight to allocate float64 elements.

**Notes**

Use the shape and dtype of the source and the same filter parameters
as gaussian_derivative_into. Allocate a flat native float64 workspace
of this many bytes divided by eight. Includes taps and rolling storage.

### `cp.derivative_into`

```python
cp.derivative_into(src, axis, order, out)
```

Estimate a first through sixth partial derivative along one axis with zero exterior.

A rising unit ramp has first derivative +1 in the interior.

**Parameters**

- `src` (`ndarray`) — Dense float32 image in YX or ZYX order.
- `axis` (`int`) — Zero-based array axis in YX or ZYX order.
- `order` (`int`) — Difference order, from 1 through 6.
- `out` (`ndarray`) — Writable output matching the source shape and dtype. Use disjoint storage.

**Returns**

- `ndarray` — The supplied destination.

### `cp.gradient2_into`

```python
cp.gradient2_into(src, out, *, boundary='zero', cval=0)
```

Compute centered first differences along X and Y.

**Parameters**

- `src` (`ndarray`) — Complete Float32 YX image.
- `out` (`tuple`) — Disjoint Float32 destinations in X, Y order.
- `boundary` (`str`) — Physical extension rule. The default uses zero.
- `cval` (`float`) — Exterior sample for constant extension.

**Returns**

- `tuple` — The supplied destination.

### `cp.gradient3_into`

```python
cp.gradient3_into(src, out, *, boundary='zero', cval=0)
```

Estimate how quickly intensity changes along X, Y and Z at each voxel.

Each component uses (next - previous) / 2. A unit ramp along X
gives an interior X component of +1.

**Parameters**

- `src` (`ndarray`) — Dense float32 volume in ZYX order.
- `out` (`sequence of ndarray`) — Three writable float32 fields in XYZ order.
- `boundary` (`str`) — Choose zero, constant, reflect, mirror, nearest or periodic for XY. The Z exterior remains zero.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `array or sequence` — The supplied component destinations.

### `cp.hessian2_into`

```python
cp.hessian2_into(src, out, *, boundary='zero', cval=0)
```

Compute centered second differences on an XY image.

**Parameters**

- `src` (`ndarray`) — Complete Float32 YX image.
- `out` (`tuple`) — Disjoint Float32 destinations in XX, XY, YY order.
- `boundary` (`str`) — Physical extension rule. The default uses zero.
- `cval` (`float`) — Exterior sample for constant extension.

**Returns**

- `tuple` — The supplied destination.

### `cp.hessian3_into`

```python
cp.hessian3_into(src, out, *, boundary='zero', cval=0)
```

Compute the symmetric matrix of second intensity derivatives at each voxel.

XX, YY and ZZ measure curvature along each axis. XY, XZ and YZ
measure how the slope along one axis changes along another.

**Parameters**

- `src` (`ndarray`) — Dense float32 volume in ZYX order.
- `out` (`sequence of ndarray`) — Six writable float32 fields in XX, XY, XZ, YY, YZ, ZZ order.
- `boundary` (`str`) — Choose zero, constant, reflect, mirror, nearest or periodic for XY. The Z exterior remains zero.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `array or sequence` — The supplied component destinations.

### `cp.sobel2_into`

```python
cp.sobel2_into(src, out)
```

Measure normalized Sobel magnitude on a plane with zero exterior.

**Parameters**

- `src` (`ndarray`) — Complete Float32 YX image.
- `out` (`ndarray`) — Writable Float32 YX image.

**Returns**

- `ndarray` — The supplied destination.

### `cp.harris_response2_into`

```python
cp.harris_response2_into(src, k, out)
```

Compute determinant minus k times the squared trace.

**Parameters**

- `src` (`tuple`) — Matching Float32 arrays in XX, XY, YY order.
- `k` (`float`) — Finite Harris penalty coefficient.
- `out` (`ndarray`) — Matching writable Float32 destination.

**Returns**

- `ndarray` — The supplied destination.

### `cp.forstner_response2_into`

```python
cp.forstner_response2_into(src, out)
```

Compute determinant over trace, returning zero for trace at most 1e-12.

**Parameters**

- `src` (`tuple`) — Matching Float32 arrays in XX, XY, YY order.
- `out` (`ndarray`) — Matching writable Float32 destination.

**Returns**

- `ndarray` — The supplied destination.

### `cp.laplacian_into`

```python
cp.laplacian_into(src, out, *, boundary='zero', cval=0)
```

Compute the Laplacian by summing the three axial second derivatives. The boundary rule applies to XY.

**Parameters**

- `src` (`ndarray`) — Dense float32 image in YX or ZYX order.
- `out` (`ndarray`) — Writable output matching the source shape and dtype. Use disjoint storage.
- `boundary` (`str`) — Choose zero, constant, reflect, mirror, nearest or periodic for XY. The Z exterior remains zero.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray` — The supplied destination.

### `cp.sobel3_into`

```python
cp.sobel3_into(src, out)
```

Measure edge strength with the 3D Sobel gradient using normalized smoothing weights and zero outside the volume.

**Parameters**

- `src` (`ndarray`) — Dense float32 volume in ZYX order.
- `out` (`ndarray`) — Writable output matching the source shape and dtype. Use disjoint storage.

**Returns**

- `ndarray` — The supplied destination.

### `cp.sobel_magnitude_into`

```python
cp.sobel_magnitude_into(src, out, work=None, *, directional='wrap')
```

Measure edge strength in an image or volume using unnormalized Sobel weights and reflected boundaries.

**Parameters**

- `src` (`ndarray`) — Nonempty numeric YX or ZYX array.
- `out` (`ndarray`) — Same shape. Preserve floating dtype. For 8-, 16- or 32-bit integers use float16, float32 or float64 respectively.
- `work` (`ndarray, optional`) — No scratch required. Leave unset.
- `directional` (`{"wrap", "wide"}, optional`) — Integer arithmetic wraps at the input width by default. Use "wide" for integer images to preserve signed differences and sum squares exactly before taking the square root. Floating inputs use "wrap" with ordinary floating-point arithmetic.

**Returns**

- `ndarray` — The supplied output array.

**Notes**

No normalization. An interior unit ramp gives magnitude 8 in YX or 32 in ZYX.

### `cp.gradient_into`

```python
cp.gradient_into(src, sigma, out, *, method, boundary='zero', cval=0, work=None)
```

Estimate the rate of change of image intensity along Z, Y and X at each voxel.

The centered methods smooth first and then take finite differences.
The gaussian method uses derivatives of the Gaussian kernel.

**Parameters**

- `src` (`ndarray`) — ZYX float32 or float64 volume.
- `sigma` (`float`) — Nonnegative smoothing scale in voxels.
- `out` (`ndarray or sequence`) — Source-typed volumes in Z, Y, X order, separate or stacked on a leading axis.
- `method` (`str`) — Use centered for three-point differences, centered4 for five points or gaussian for sampled derivatives with positive sigma.
- `boundary` (`str, optional`) — Choose zero, constant, reflect, mirror, nearest or periodic.
- `work` (`ndarray, optional`) — Flat source-typed scratch, allocated if omitted. Use five XY planes for centered differences, two for gaussian or 7*H*W + 12*(H+W) samples for centered4.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray or sequence` — The supplied component storage.

### `cp.hessian_into`

```python
cp.hessian_into(src, sigma, out, *, boundary='zero', cval=0, work=None)
```

Compute the Hessian of the smoothed image at each voxel.

The six independent second derivatives describe curvature along
each axis and how the slope along one axis changes along another.
All six use the same smoothed image.

**Parameters**

- `src` (`ndarray`) — ZYX float32 or float64 volume.
- `sigma` (`float`) — Nonnegative smoothing scale in voxels.
- `out` (`ndarray or sequence`) — Source-typed volumes in ZZ, ZY, ZX, YY, YX, XX order, separate or stacked on a leading axis.
- `boundary` (`str, optional`) — Choose zero, constant, reflect, mirror, nearest or periodic.
- `work` (`ndarray, optional`) — Five flat XY planes in the input dtype. Allocated if omitted.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray or sequence` — The supplied component storage.

### `cp.structure_tensor_workspace_len`

```python
cp.structure_tensor_workspace_len(shape, z, depth, sigma, rho)
```

Return the number of float32 scratch elements needed to compute the structure tensor for the requested rows or planes.

**Parameters**

- `shape` (`tuple of int`) — Complete logical dimensions in array order. Use YX for images and ZYX for volumes.
- `z` (`int`) — Zero-based global index of the first requested row or plane.
- `depth` (`int`) — Number of consecutive output rows or planes in this request.
- `sigma` (`tuple`) — Initial Gaussian (standard deviation in pixels, integer radius).
- `rho` (`tuple`) — Integration Gaussian (standard deviation in pixels, integer radius).

**Returns**

- `int` — Number of float32 elements in the scratch buffer.

### `cp.structure_tensor_into`

```python
cp.structure_tensor_into(src, sigma, rho, scratch, out)
```

Describe local image orientation using the independent components of the structure tensor.

**Parameters**

- `src` (`ndarray`) — Dense float32 image in YX or ZYX order.
- `sigma` (`tuple`) — Initial Gaussian (standard deviation in pixels, integer radius).
- `rho` (`tuple`) — Integration Gaussian (standard deviation in pixels, integer radius).
- `scratch` (`ndarray`) — Flat writable float32 storage sized by structure_tensor_workspace_len for this interval.
- `out` (`sequence of ndarray`) — Writable float32 fields in XX, XY, YY order for YX images or XX, XY, XZ, YY, YZ, ZZ order for volumes.

**Returns**

- `array or sequence` — The supplied component destinations.

### `cp.tensor_plan`

```python
cp.tensor_plan(dtype, sigma, rho, *, vectors='largest', method='centered4')
```

Estimate local orientation from the eigenvectors of a 3D structure tensor.

**Parameters**

- `dtype` (`dtype-like`) — float32 or float64.
- `sigma` (`float`) — Nonnegative smoothing scale in voxels.
- `rho` (`float`) — Nonnegative integration scale in voxels.
- `vectors` (`{"largest", "middle", "smallest", "full"}, optional`) — Select the direction of greatest variation (default), intermediate variation, least variation or all three. The largest often gives a surface normal and the smallest can follow a fiber. A repeated eigenvalue has no unique direction.
- `method` (`str, optional`) — Use centered for three-point differences, centered4 for five points or gaussian for sampled derivatives with positive sigma.

**Returns**

- `tensor plan` — Call apply_into(src, values, vectors, work=None) on ZYX volumes. workspace(shape) counts source-typed elements. Descending eigenvalues have shape (3, Z, Y, X). One XYZ direction has the same shape. With vectors="full", supply (3, 3, Z, Y, X) in eigenvalue then XYZ order.

## Vector and matrix operations

### `cp.magnitude2_into`

```python
cp.magnitude2_into(src, out)
```

Measure Euclidean lengths of XY vectors.

**Parameters**

- `src` (`tuple`) — Matching Float32 arrays in X, Y order.
- `out` (`ndarray`) — Matching writable Float32 destination.

**Returns**

- `ndarray` — The supplied destination.

### `cp.squared_magnitude2_into`

```python
cp.squared_magnitude2_into(src, out)
```

Compute squared XY lengths without a square root.

**Parameters**

- `src` (`tuple`) — Matching Float32 arrays in X, Y order.
- `out` (`ndarray`) — Matching writable Float32 destination.

**Returns**

- `ndarray` — The supplied destination.

### `cp.dot2_into`

```python
cp.dot2_into(src, reference, out)
```

Take the dot product of each XY vector with a fixed vector.

**Parameters**

- `src` (`tuple`) — Matching Float32 arrays in X, Y order.
- `reference` (`pair`) — Constant X and Y components.
- `out` (`ndarray`) — Matching writable Float32 destination.

**Returns**

- `ndarray` — The supplied destination.

### `cp.project2_into`

```python
cp.project2_into(src, basis, out)
```

Project each XY vector onto two basis rows.

**Parameters**

- `src` (`tuple`) — Matching Float32 arrays in X, Y order.
- `basis` (`array-like`) — Two XY rows of two projection coefficients.
- `out` (`tuple`) — Two independent writable Float32 arrays in XY order.

**Returns**

- `tuple` — The supplied destination.

### `cp.cross3_into`

```python
cp.cross3_into(a, b, out)
```

Compute the right-handed cross product of two vector fields at each position and return out.

**Parameters**

- `a` (`sequence or ndarray`) — Left XYZ field.
- `b` (`sequence or ndarray`) — Right XYZ field.
- `out` (`sequence or ndarray`) — Three exclusive result components in XYZ order.

**Returns**

- `array or sequence` — The supplied component destinations.

**Notes**

Each argument is a triple of dense arrays or a leading three-channel
array. All nine components have matching rank 1–4 shapes and one
Float32 or Float64 dtype. Products round before subtraction.
Writable components must be disjoint from all other components.

### `cp.symmetric_eigenvalues3_into`

```python
cp.symmetric_eigenvalues3_into(a, out)
```

Write three descending algebraic eigenvalues for each symmetric matrix.

**Parameters**

- `a` (`sequence of ndarray`) — Six float32 fields in XX, XY, XZ, YY, YZ, ZZ order.
- `out` (`sequence of ndarray`) — Three disjoint float32 arrays for descending eigenvalues.

**Returns**

- `array or sequence` — The supplied component destinations.

**Notes**

Use the same input convention as symmetric_eigensystem3_into. Supply
three exclusive Float32 ZYX outputs. Return out. Nonfinite inputs
yield NaNs for the affected voxel.

### `cp.symmetric_eigenvector3_into`

```python
cp.symmetric_eigenvector3_into(a, index, out)
```

Find the unit eigenvector for the selected eigenvalue of each symmetric matrix and return its XYZ components in out.

**Parameters**

- `a` (`sequence of ndarray`) — Six float32 fields in XX, XY, XZ, YY, YZ, ZZ order.
- `index` (`int`) — Zero for the largest eigenvalue, one for the middle or two for the smallest.
- `out` (`sequence of ndarray`) — Three disjoint float32 arrays for the X, Y and Z components.

**Returns**

- `array or sequence` — The supplied component destinations.

**Notes**

Use the same inputs as symmetric_eigensystem3_into. Index 0 selects
the largest eigenvalue, 1 the middle and 2 the smallest. Supply three
exclusive Float32 ZYX outputs. Nonfinite matrices yield NaNs.

### `cp.symmetric_eigensystem3_into`

```python
cp.symmetric_eigensystem3_into(a, out)
```

Solve independent real symmetric matrices using Float64 arithmetic.

**Parameters**

- `a` (`sequence of arrays or ndarray`) — Six dense Float32 ZYX arrays in XX, XY, XZ, YY, YZ, ZZ order, or one (6, D, H, W) array. Pass hessian3_into output directly. For hessian_into output, unpack zz, zy, zx, yy, yx, xx and pass (xx, yx, zx, yy, zy, zz).
- `out` (`sequence of arrays or ndarray`) — Twelve disjoint writable Float32 components. Three descending algebraic eigenvalues followed by their three unit XYZ vectors. The largest absolute vector component is positive, with XYZ ties.

**Returns**

- `out` — Caller storage. Nonfinite inputs yield NaNs at that sample. Compare repeated eigenspaces by their projection matrices.

## Subpixel geometry

### `cp.critical_point_dtype`

```python
cp.critical_point_dtype(rank=3)
```

Describe a record containing position, descending eigenvalues and kind.

**Parameters**

- `rank` (`int`) — Use 2 for XY and 3 for XYZ.

**Returns**

- `dtype` — Aligned NumPy record dtype for extrema_into.

### `cp.extrema_into`

```python
cp.extrema_into(src, out, first_cell=0)
```

Find simultaneous zeros of centered partials and classify their Hessians.

**Parameters**

- `src` (`ndarray`) — Finite contiguous YX or ZYX field, 8–32 bit integers or float32/64. Cells require a one-sample halo. Flat regions are skipped.
- `out` (`ndarray`) — Writable vector of critical_point_dtype(src.ndim) records, with room for at least two records in 2D and six in 3D. Use the written prefix. Discard failed batches.
- `first_cell` (`int`) — Start at zero and pass the previous continuation to resume.

**Returns**

- `tuple` — Number written and next cell, or None in the second slot when done.

### `cp.fast_extrema_into`

```python
cp.fast_extrema_into(src, kind, threshold, out, first_cell=0)
```

Find strict grid extrema away from the outer border.

**Parameters**

- `src` (`ndarray`) — Complete Float32 YX or ZYX response image.
- `kind` (`str`) — Select maximum, minimum or both.
- `threshold` (`float`) — Contrast threshold for the selected extrema.
- `out` (`ndarray`) — Writable uintp array of shape (capacity, rank). Results are XY or XYZ.
- `first_cell` (`int`) — Resume at this scan index. Start with zero.

**Returns**

- `tuple` — Written count and next cell, or None for the next cell on completion.

### `cp.scale_extrema_into`

```python
cp.scale_extrema_into(src, lower, upper, threshold, out, first_cell=0)
```

Find strict peaks and troughs across space and neighboring scales.

**Parameters**

- `src` (`ndarray`) — Complete Float32 YX or ZYX response image.
- `lower` (`ndarray or None`) — Matching Float32 response at the previous scale.
- `upper` (`ndarray or None`) — Matching Float32 response at the next scale.
- `threshold` (`float`) — Contrast threshold for the selected extrema.
- `out` (`ndarray`) — Writable uintp array of shape (capacity, rank). Results are XY or XYZ.
- `first_cell` (`int`) — Resume at this scan index. Start with zero.

**Returns**

- `tuple` — Written count and next cell, or None for the next cell on completion.

### `cp.length`

```python
cp.length(lines, spacing)
```

Measure the physical length of a line or a batch of explicit segments.

**Parameters**

- `lines` (`ndarray`) — Contiguous float64 endpoints of shape (2,D) or (N,2,D), D = 2 or 3. Disconnected segments remain separate. No implicit closing edge.
- `spacing` (`sequence of float`) — Positive finite sample sizes in XY or XYZ order.

**Returns**

- `float` — Sum of Euclidean lengths in the spacing unit. Empty batches give zero.

### `cp.surface_area`

```python
cp.surface_area(triangles, spacing)
```

Measure the physical area of one triangle or a mesh without adding boundary caps.

**Parameters**

- `triangles` (`ndarray`) — Contiguous float64 XYZ vertices of shape (3,3) or (N,3,3).
- `spacing` (`sequence of float`) — Positive finite voxel sizes in XYZ order.

**Returns**

- `float` — Sum of unsigned areas in squared spacing units. Collapsed faces contribute zero.

### `cp.volume`

```python
cp.volume(mask, spacing)
```

Measure the foreground volume of a binary image without unpacking it.

**Parameters**

- `mask` (`ndarray or PackedMask`) — ZYX Boolean or uint8 C-contiguous array, or a three-dimensional packed mask. Every nonzero byte contributes one complete voxel.
- `spacing` (`sequence of float`) — Positive finite voxel sizes in XYZ order.

**Returns**

- `float` — Foreground voxel count times voxel size in cubic spacing units.

### `cp.draw_into`

```python
cp.draw_into(primitives, value, out, *, origin=None)
```

Set all pixels or voxels touched by points, segments or surface triangles.

**Parameters**

- `primitives` (`ndarray`) — Contiguous float64 XY or XYZ geometry in any order. For D coordinates use (D,) or (N,D) for points, (N,2,D) for segments and (N,3,3) for XYZ triangles. Also accepts the written prefix from extrema_into.
- `value` (`scalar`) — Replacement value converted once to the destination dtype.
- `out` (`ndarray`) — Initialized writable C-contiguous YX or ZYX array, disjoint from primitives. Supports bool, 8–64 bit integers and float32 or float64.
- `origin` (`tuple of int, optional`) — Nonnegative global XY or XYZ index of the first sample. Defaults to zero. Use depth one and a Z origin for a plane from a volume.

**Returns**

- `ndarray` — The supplied image. Shared boundaries mark all incident cells. Uncovered samples and the interior of a closed mesh are preserved.

### `cp.z_order`

```python
cp.z_order(primitives)
```

Check the plane range and order of a batch without sorting it.

**Parameters**

- `primitives` (`ndarray`) — XYZ points, segments, triangles or stationary records as in draw_into.

**Returns**

- `tuple` — First plane, exclusive end plane and whether first touched planes are nondecreasing. Bounds may be negative. Empty input gives (0, 0, True).

### `cp.sort_by_z_in_place`

```python
cp.sort_by_z_in_place(primitives)
```

Order whole XYZ records by first touched plane without allocating a copy.

**Parameters**

- `primitives` (`ndarray`) — Writable geometry accepted by z_order. Already ordered batches remain unchanged. Otherwise tied records may change order.

**Returns**

- `tuple` — First plane, exclusive end plane and True. Drawing accepts unsorted batches directly, including those from individual detection layers.

### `cp.hessian_at`

```python
cp.hessian_at(src, point)
```

Interpolate the centered Hessian at a fractional XY or XYZ position.

**Parameters**

- `src` (`ndarray`) — Dense scalar YX or ZYX image with at least four samples per axis.
- `point` (`sequence`) — XY or XYZ coordinates in the closed interval [1, length − 2] on each axis.

**Returns**

- `ndarray` — Float64 entries in XX, XY, YY or XX, XY, XZ, YY, YZ, ZZ order.

### `cp.determinant`

```python
cp.determinant(matrix)
```

Compute the signed volume scale of a real 3×3 linear map.

**Parameters**

- `matrix` (`ndarray`) — Dense float64 (3,3) matrix or six symmetric upper triangle entries.

**Returns**

- `float` — Determinant computed by cofactor expansion.

### `cp.trace`

```python
cp.trace(matrix)
```

Sum the diagonal of a matrix, giving the Laplacian for a Hessian.

**Parameters**

- `matrix` (`ndarray`) — Dense float64 (3,3) matrix or six symmetric upper triangle entries.

**Returns**

- `float` — Sum of the three diagonal entries.

### `cp.transform_in_place`

```python
cp.transform_in_place(vertices, rows)
```

Apply a Cartesian affine map to points, segments or faces in place.

**Parameters**

- `vertices` (`ndarray`) — Exclusive contiguous float64 (...,2) XY or (...,3) XYZ vertices.
- `rows` (`ndarray`) — Disjoint float64 affine rows of shape (2,3) or (3,4), translation last.

**Returns**

- `ndarray` — The supplied vertices with each position transformed once.

### `cp.intersect_lines_into`

```python
cp.intersect_lines_into(a, b, out, first_pair=0)
```

Find transverse crossings of two XY segment lists.

**Parameters**

- `a` (`ndarray`) — Contiguous float64 (N,2,2) segments.
- `b` (`ndarray`) — Contiguous float64 (M,2,2) segments.
- `out` (`ndarray`) — Nonempty writable float64 (K,2) points, disjoint from both inputs. Shared endpoints or edges can produce repeated hits.
- `first_pair` (`int`) — Zero or the previous continuation in left-major order.

**Returns**

- `tuple` — Written prefix length and next pair, or None in the second slot when done.

### `cp.intersect_line_surface_into`

```python
cp.intersect_line_surface_into(a, b, out, first_pair=0)
```

Find transverse hits of XYZ segments on a triangular surface.

**Parameters**

- `a` (`ndarray`) — Contiguous float64 (N,2,3) segments.
- `b` (`ndarray`) — Contiguous float64 (M,3,3) triangles.
- `out` (`ndarray`) — Nonempty writable float64 (K,3) points, disjoint from both inputs. Shared endpoints or edges can produce repeated hits.
- `first_pair` (`int`) — Zero or the previous continuation in left-major order.

**Returns**

- `tuple` — Written prefix length and next pair, or None in the second slot when done.

### `cp.intersect_surfaces_into`

```python
cp.intersect_surfaces_into(a, b, out, first_pair=0)
```

Find positive-length intersections of nonparallel triangular faces.

**Parameters**

- `a` (`ndarray`) — Contiguous float64 (N,3,3) triangles.
- `b` (`ndarray`) — Contiguous float64 (M,3,3) triangles.
- `out` (`ndarray`) — Nonempty writable float64 (K,2,3) segments, disjoint from both inputs. Shared endpoints or edges can produce repeated hits.
- `first_pair` (`int`) — Zero or the previous continuation in left-major order.

**Returns**

- `tuple` — Written prefix length and next pair, or None in the second slot when done.

## Labels and distances

### `cp.label_workspace_len`

```python
cp.label_workspace_len(shape_zyx, connectivity)
```

Return the number of parent entries needed to label connected components in the complete image.

**Parameters**

- `shape_zyx` (`tuple of int`) — Positive YX or ZYX dimensions.
- `connectivity` (`int`) — 1 or 2 in YX for 4 or 8 neighbors. In ZYX, 1, 2 or 3 for 6, 18 or 26 neighbors.

**Returns**

- `int` — ceil(number of samples / 2) + 1 unsigned parent entries.

### `cp.label_into`

```python
cp.label_into(src, connectivity, labels, parents)
```

Write compact YX or ZYX labels and return the component count.

**Parameters**

- `src` (`ndarray`) — YX or ZYX numeric or Boolean input. Nonzero samples are foreground.
- `connectivity` (`int`) — 1 or 2 in YX for 4 or 8 neighbors. In ZYX, 1, 2 or 3 for 6, 18 or 26 neighbors.
- `labels` (`ndarray`) — Same shape, int32 below 2**31 - 2 samples and intp otherwise. Zero is background.
- `parents` (`ndarray`) — Flat uint32 or uintp scratch matching the label width. Size with label_workspace_len.

**Returns**

- `int` — Number of components, numbered from one by first occurrence.

### `cp.boxes_into`

```python
cp.boxes_into(labels, max_label, starts, stops, present)
```

Write half-open YX or ZYX bounds and presence for IDs 1 through max_label.

**Parameters**

- `labels` (`ndarray`) — YX or ZYX int32 or intp labels.
- `max_label` (`int`) — Largest positive ID to include.
- `starts` (`ndarray`) — Inclusive intp coordinates of shape (max_label, labels.ndim).
- `stops` (`ndarray`) — Exclusive intp coordinates with the same shape as starts.
- `present` (`ndarray`) — Boolean flags of length max_label. Row i describes ID i+1.

**Returns**

- `tuple` — The supplied starts, stops and present arrays. Absent IDs have zero bounds.

### `cp.edit_into`

```python
cp.edit_into(src, limit, labels, parents, sizes, out, *, fill=0)
```

Clear small components or fill enclosed holes with a nonzero fill byte.

**Parameters**

- `src` (`ndarray`) — Complete uint8 mask. Nonzero means foreground.
- `limit` (`int`) — Inclusive maximum component size in voxels. Components use face connectivity.
- `labels` (`ndarray`) — Flat uint32 scratch, one label per voxel of the full domain.
- `parents` (`ndarray`) — Flat uint32 parent table sized by label_workspace_len.
- `sizes` (`ndarray`) — Flat uint64 counts with space for each parent entry, including background.
- `out` (`ndarray`) — Writable output matching the source shape and dtype. Use disjoint storage.
- `fill` (`int`) — Zero removes foreground objects. Values 1 to 255 fill eligible background. The border closes YX holes. ZYX regions touching a face stay open.

**Returns**

- `ndarray` — The supplied destination.

### `cp.edt_into`

```python
cp.edt_into(mask, distances, work=None)
```

Compute the exact Euclidean distance from each pixel or voxel to the nearest zero on a unit grid.

**Parameters**

- `mask` (`ndarray`) — Numeric or Boolean YX or ZYX array.
- `distances` (`ndarray`) — Writable float64 array matching the input shape.
- `work` (`ndarray, optional`) — Flat float64 scratch with 3*max(mask.shape) elements. Allocated if omitted.

**Returns**

- `ndarray` — The supplied distances. With no zeros the virtual zero lies at (-1, 0) in YX or (-1, 0, 0) in ZYX.

### `cp.signed_distance_workspace`

```python
cp.signed_distance_workspace(shape, depth, radius)
```

Return (field, line) lengths in Float64 elements for an output slab.

**Parameters**

- `shape` (`tuple of int`) — Complete logical dimensions in array order. Use YX for images and ZYX for volumes.
- `depth` (`int`) — Number of consecutive output rows or planes in this request.
- `radius` (`int`) — Positive distance band radius in samples.

**Returns**

- `tuple of int` — Field and line lengths in float64 elements, in that order.

### `cp.signed_distance_into`

```python
cp.signed_distance_into(src, radius, field, line, out)
```

Measure distance to the opposite mask class within a band around the boundary, with negative values inside the foreground.

**Parameters**

- `src` (`ndarray`) — Dense uint8 or bool mask. Nonzero means foreground.
- `radius` (`int`) — Positive distance band radius in samples.
- `field` (`ndarray`) — Flat float64 buffer of the first length from signed_distance_workspace.
- `line` (`ndarray`) — Separate flat float64 buffer of the second length from signed_distance_workspace.
- `out` (`ndarray`) — Signed float32 distances in pixels. Foreground is negative and background is positive. Distances at or beyond the band radius are NaN.

**Returns**

- `ndarray` — The supplied destination.

**Notes**

A YX image has no implicit background. A volume has background at
the physical Z ends. Supply real neighbors across internal seams.

## Resampling

### `cp.crop_into`

```python
cp.crop_into(src, offset, out)
```

Copy a box from a YX or ZYX offset into out.

**Parameters**

- `src` (`ndarray`) — Aligned dense input in YX or ZYX order. Keep it unchanged throughout the call.
- `offset` (`tuple of int`) — Nonnegative YX or ZYX coordinates of the crop origin in the source.
- `out` (`ndarray`) — Writable YX or ZYX result in the source dtype. Its shape selects the output extent.

**Returns**

- `ndarray` — The supplied destination.

### `cp.resize_into`

```python
cp.resize_into(src, out, *, mode='linear')
```

Resize to out.shape using endpoint linear or nearest sampling.

**Parameters**

- `src` (`ndarray`) — Nonempty YX image or ZYX volume. Numeric and Boolean samples are supported.
- `out` (`ndarray`) — YX or ZYX destination of the same dtype. Its shape defines the resize.
- `mode` (`{"linear", "nearest"}, optional`) — Default is linear. Boolean data requires nearest.

**Returns**

- `ndarray` — The supplied output array.

### `cp.affine_into`

```python
cp.affine_into(src, rows, background, out)
```

Sample Float32 with an inverse XY or XYZ map and constant background.

**Parameters**

- `src` (`ndarray`) — Dense float32 image in YX or ZYX order.
- `rows` (`array-like`) — Two XY rows of three coefficients or three XYZ rows of four. These map output positions to input positions, including translation.
- `background` (`float`) — Constant intensity used for points outside the sampling domain.
- `out` (`ndarray`) — Writable float32 array. Its shape defines the output extent.

**Returns**

- `ndarray` — The supplied destination.

### `cp.validate_sampling_source`

```python
cp.validate_sampling_source(src)
```

Check storage before reading a YX or ZYX sampling source.

**Parameters**

- `src` (`ndarray`) — Borrowed YX or ZYX array, optionally a supported positive-stride NumPy view.

**Returns**

- `ndarray` — The validated input object.

**Notes**

Return src by identity or raise ValueError. Accept the dtypes and
layouts of order-zero point sampling, including read-only sources.
No pixels are read or copied. Sampling still checks order, boundary,
output, workspace and aliasing at execution.

### `cp.float_bounds`

```python
cp.float_bounds(src)
```

Return finite minimum, maximum, nonfinite and negative-zero flags.

**Parameters**

- `src` (`ndarray`) — Rank 1 to 4 float32 or float64 array.

**Returns**

- `tuple` — Finite minimum, finite maximum, nonfinite flag and negative-zero flag. Both extrema are NaN if no finite samples exist.

### `cp.sample_into`

```python
cp.sample_into(src, coords, order, boundary, cval, out, *, prefilter=False, work=None)
```

Interpolate at borrowed Float64 array coordinates.

**Parameters**

- `src` (`ndarray`) — YX or ZYX samples. Positive strides into same-type contiguous NumPy owners are supported, including individual channels and transposes. The reachable span including gaps must be disjoint from writable arrays.
- `coords` (`sequence of ndarrays or ndarray`) — One finite float64 field per source axis in array order. Each field has the output shape. A leading axis can stack the fields.
- `order` (`int`) — 0 for nearest, 1 for linear, or 2 to 5 with prefilter enabled. Masks require 0.
- `boundary` (`str`) — Choose constant outside the center domain, grid-constant for individual exterior taps, or nearest to clamp taps.
- `cval` (`scalar, optional`) — Exterior value for constant boundaries.
- `out` (`ndarray`) — Rank 1 to 3 destination of the source dtype.
- `prefilter` (`bool, optional`) — Enable spline coefficient generation for orders 2 to 5. Requires one float64 field, padded by 12 per side except in constant boundary.
- `work` (`ndarray, optional`) — Flat float64 coefficient workspace for prefiltering. Allocate product(n + 2*p) elements with p=0 for constant and 12 otherwise. Omission allocates it internally.

**Returns**

- `ndarray` — The supplied output array.

**Notes**

Integer samples are rounded once, with half ties away from zero, then saturated.
For int64 and uint64, use order 0 or 1, constant or nearest boundary, cval=0
and prefilter=False. Selected values and knots retain all 64 bits.
Linear interpolation rounds the exact result for the given coordinates.

### `cp.zoom_plan`

```python
cp.zoom_plan(input_shape, output_shape, dtype, order=1, boundary='constant', cval=0, grid_mode=False, *, prefilter=False)
```

Plan endpoint or pixel-center resampling.

**Parameters**

- `input_shape` (`tuple of int`) — Positive YX or ZYX input dimensions.
- `output_shape` (`tuple of int`) — Positive destination dimensions in the same axis order.
- `dtype` (`dtype-like`) — Source sample type.
- `order` (`int, optional`) — 0 for nearest, 1 for linear, or 2 to 5 with prefilter enabled. Masks require 0.
- `boundary` (`str, optional`) — Choose constant outside the center domain, grid-constant for individual exterior taps, or nearest to clamp taps.
- `cval` (`scalar, optional`) — Exterior value for constant boundaries.
- `grid_mode` (`bool, optional`) — Map pixel centers across the full extent. False aligns endpoints.
- `prefilter` (`bool, optional`) — Enable spline coefficient generation for orders 2 to 5. Requires one float64 field, padded by 12 per side except in constant boundary.

**Returns**

- `sampling plan` — Sources may have positive strides into same-type NumPy storage. Destination and workspace must remain C-contiguous. Use output_shape and apply_into(src, out, work=None). Source and output have the planned dtype. workspace() counts float64 coefficients. Omit work for orders 0 and 1.

**Notes**

Integer samples are rounded once, with half ties away from zero, then saturated.

### `cp.rotate_plan`

```python
cp.rotate_plan(input_shape, dtype, angle, axes=(1, 0), reshape=True, order=1, boundary='constant', cval=0, *, prefilter=False)
```

Plan a centered rotation in degrees with optional expansion.

**Parameters**

- `input_shape` (`tuple of int`) — Positive YX or ZYX input dimensions.
- `dtype` (`dtype-like`) — Source sample type.
- `angle` (`float`) — Angle in degrees about the image center.
- `axes` (`pair of int, optional`) — Rotation plane. Defaults to axes 1 and 0.
- `reshape` (`bool, optional`) — Expand to contain the rotated image.
- `order` (`int, optional`) — 0 for nearest, 1 for linear, or 2 to 5 with prefilter enabled. Masks require 0.
- `boundary` (`str, optional`) — Choose constant outside the center domain, grid-constant for individual exterior taps, or nearest to clamp taps.
- `cval` (`scalar, optional`) — Exterior value for constant boundaries.
- `prefilter` (`bool, optional`) — Enable spline coefficient generation for orders 2 to 5. Requires one float64 field, padded by 12 per side except in constant boundary.

**Returns**

- `sampling plan` — Sources may have positive strides into same-type NumPy storage. Destination and workspace must remain C-contiguous. Use output_shape and apply_into(src, out, work=None). Source and output have the planned dtype. workspace() counts float64 coefficients. Omit work for orders 0 and 1.

**Notes**

Integer samples are rounded once, with half ties away from zero, then saturated.

### `cp.affine_plan`

```python
cp.affine_plan(input_shape, output_shape, dtype, matrix, offset, order=1, boundary='constant', cval=0, *, prefilter=False)
```

Plan inverse affine mapping in array-axis order.

**Parameters**

- `input_shape` (`tuple of int`) — Positive YX or ZYX input dimensions.
- `output_shape` (`tuple of int`) — Positive destination dimensions in the same axis order.
- `dtype` (`dtype-like`) — Source sample type.
- `matrix` (`array_like`) — Square inverse coordinate matrix in array order.
- `offset` (`array_like`) — One additive input-coordinate offset per axis.
- `order` (`int, optional`) — 0 for nearest, 1 for linear, or 2 to 5 with prefilter enabled. Masks require 0.
- `boundary` (`str, optional`) — Choose constant outside the center domain, grid-constant for individual exterior taps, or nearest to clamp taps.
- `cval` (`scalar, optional`) — Exterior value for constant boundaries.
- `prefilter` (`bool, optional`) — Enable spline coefficient generation for orders 2 to 5. Requires one float64 field, padded by 12 per side except in constant boundary.

**Returns**

- `sampling plan` — Sources may have positive strides into same-type NumPy storage. Destination and workspace must remain C-contiguous. Use output_shape and apply_into(src, out, work=None). Source and output have the planned dtype. workspace() counts float64 coefficients. Omit work for orders 0 and 1.

**Notes**

Integer samples are rounded once, with half ties away from zero, then saturated.

### `cp.shear_plan`

```python
cp.shear_plan(shape, dtype, shifts_zyx, order=1, boundary='nearest')
```

Shear a volume using the same coordinate arithmetic as affine_plan.

**Parameters**

- `shape` (`tuple of int`) — Positive YX or ZYX dimensions.
- `dtype` (`dtype-like`) — Source sample type.
- `shifts_zyx` (`array_like`) — Integer 3 by 3 shifts with zero diagonal. Entry (i, j) adds an offset to source coordinate i that varies from minus to plus the given shift along axis j. A singleton uses the minus value.
- `order` (`int, optional`) — 0 for nearest or 1 for linear. Boolean requires 0.
- `boundary` (`str, optional`) — Clamp exterior taps.

**Returns**

- `sampling plan` — Sources may have positive strides into same-type NumPy storage. Destination and workspace must remain C-contiguous. Use output_shape and apply_into(src, out, work=None). Source and output have the planned dtype. workspace() counts float64 coefficients. Omit work for orders 0 and 1.

**Notes**

Integer samples are rounded once, with half ties away from zero, then saturated.

## Fourier transforms

### `cp.fft_plan`

```python
cp.fft_plan(shape, *, real=True)
```

Plan an unshifted, single-precision XY or XYZ FFT and its normalized inverse.

**Parameters**

- `shape` (`tuple of int`) — Original YX or ZYX shape, including for inverse calls.
- `real` (`bool, default True`) — Transform float32 to complex64 with width // 2 + 1 bins along X. False uses complex64 with the full shape in both directions. Each native-endian complex64 sample stores real then imaginary float32. The C-contiguous X axis has one pair per frequency bin.

**Returns**

- `plan` — Context manager with forward_into(src, out, work=None) and inverse_into(src, out, work=None). Both preserve src and return out. For real plans, inverse_consume instead overwrites a writable packed spectrum, saving one spectrum of scratch. Supply a Hermitian-compatible spectrum to either real inverse. For complex plans, forward_in_place and inverse_in_place take one writable complex64 array and optional work, returning the same array. The optional work array is flat float32 with at least workspace_len(inverse=False, consume=False) elements for the chosen direction. Use separate buffers per simultaneous call. Use a with block or close() to release native tables.

**Examples**

```pycon
>>> import chunkprocessing as cp
>>> import numpy as np
>>> x = np.ones((2, 3, 5), np.float32)
>>> f = np.empty((2, 3, 3), np.complex64)
>>> with cp.fft_plan(x.shape) as plan:
...     _ = plan.forward_into(x, f)
...     y = plan.inverse_consume(f, np.empty_like(x))
>>> np.allclose(x, y)
True
```

## Borrowed windows

### `cp.window`

```python
cp.window(shape, slabs, *, first_z=0, first_y=None)
```

Borrow consecutive slabs as a single image window for operations that cross slab boundaries.

**Parameters**

- `shape` (`tuple of int`) — Complete logical dimensions in array order. Use ZYX for volumes.
- `slabs` (`sequence of ndarray`) — Consecutive full-width YX strips or full-XY ZYX slabs, including neighbors.
- `first_z` (`int`) — Global plane index at which the first ZYX slab begins.
- `first_y` (`int, optional`) — Global row at which the first YX strip begins. Defaults to zero.

**Returns**

- `Window` — Borrowed slabs with local methods accepting global output coordinates.

**Notes**

The window keeps owners alive for synchronous calls. Pass the global
output Y for strips or Z for slabs to its local filter methods. Labeling and
object edits require complete domain coverage.

**Examples**

```pycon
>>> import chunkprocessing as cp
>>> import numpy as np
>>> planes = [np.full((1, 1, 1), v, np.uint16) for v in (2, 1, 9)]
>>> window = cp.window((5, 1, 1), planes, first_z=1)
>>> out = np.empty((1, 1, 1), np.uint16)
>>> window.maximum_into(2, out).item()
9
```

The following methods are available on `window`, an object returned by `cp.window`.

### `window.affine_into`

```python
window.affine_into(z, rows, background, out)
```

Sample Float32 with three inverse XYZ rows and constant background.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `rows` (`array-like`) — Three rows of four coefficients mapping output XYZ to input XYZ, including translation.
- `background` (`float`) — Constant intensity used for points outside the sampling domain.
- `out` (`ndarray`) — Writable float32 volume. Its shape defines the output extent.

**Returns**

- `ndarray` — The supplied destination.

### `window.convolve_axis_into`

```python
window.convolve_axis_into(z, axis, taps, out, *, boundary='zero', cval=0)
```

Convolve along ZYX axis 0–2 with a selectable exterior.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `axis` (`int`) — Spatial axis, 0 for Z, 1 for Y or 2 for X.
- `taps` (`ndarray`) — Odd kernel reversed about its center for convolution. Use float64 for float64 input and float32 otherwise.
- `out` (`ndarray`) — Writable ZYX result in the source dtype. Its shape selects the output extent.
- `boundary` (`str, optional`) — Choose zero (default), constant, reflect, mirror, nearest or periodic.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray` — The supplied destination.

### `window.convolve_into`

```python
window.convolve_into(z, weights, out, *, boundary='zero', cval=0)
```

Convolve with a centered 3D kernel and a selectable exterior.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `weights` (`ndarray`) — Odd ZYX kernel. A weight at offset d multiplies the sample at p − d. Use float64 for float64 input and float32 otherwise.
- `out` (`ndarray`) — Writable ZYX result in the source dtype. Its shape selects the output extent.
- `boundary` (`str, optional`) — Choose zero (default), constant, reflect, mirror, nearest or periodic.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray` — The supplied destination.

### `window.correlate_into`

```python
window.correlate_into(z, weights, out, *, boundary='zero', cval=0)
```

Apply the same stored-order weights and arithmetic as correlate_into.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `weights` (`ndarray`) — Odd ZYX coefficient array in sampling order. The middle entry multiplies the center. Use float64 for float64 input and float32 otherwise.
- `out` (`ndarray`) — Writable ZYX result in the source dtype. Its shape selects the output extent.
- `boundary` (`str, optional`) — Choose zero (default), constant, reflect, mirror, nearest or periodic.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray` — The supplied destination.

### `window.crop_into`

```python
window.crop_into(z, offset, out)
```

Copy a box from a YX or ZYX offset into out.

**Parameters**

- `z` (`int`) — First global row (YX) or plane (ZYX). The leading output extent sets the interval.
- `offset` (`tuple of int`) — Nonnegative YX or ZYX coordinates of the crop origin in the source.
- `out` (`ndarray`) — Writable YX or ZYX result in the source dtype. Its shape selects the output extent.

**Returns**

- `ndarray` — The supplied destination.

### `window.derivative_into`

```python
window.derivative_into(z, axis, order, out)
```

Estimate a first through sixth partial derivative along Z, Y or X, using zero outside the volume.

A rising unit ramp has first derivative +1 in the interior.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `axis` (`int`) — Spatial axis, 0 for Z, 1 for Y or 2 for X.
- `order` (`int`) — Difference order, from 1 through 6.
- `out` (`ndarray`) — Writable ZYX result in the source dtype. Its shape selects the output extent.

**Returns**

- `ndarray` — The supplied destination.

### `window.edit_into`

```python
window.edit_into(limit, labels, parents, sizes, out, *, fill=0)
```

Clear small components or fill enclosed holes with a nonzero fill byte.

**Parameters**

- `limit` (`int`) — Inclusive maximum component size in voxels. Components use face connectivity.
- `labels` (`ndarray`) — Flat uint32 scratch, one label per voxel of the full domain.
- `parents` (`ndarray`) — Flat uint32 parent table sized by label_workspace_len.
- `sizes` (`ndarray`) — Flat uint64 counts with space for each parent entry, including background.
- `out` (`ndarray`) — Writable YX or ZYX result in the source dtype. Its shape selects the output extent.
- `fill` (`int`) — Zero removes foreground objects. Values 1 to 255 fill eligible background. The border closes YX holes. ZYX regions touching a face stay open.

**Returns**

- `ndarray` — The supplied destination.

### `window.extrema_into`

```python
window.extrema_into(z, out, first_cell=0)
```

Locate stationary points between planes z and z+1 using four borrowed planes.

**Parameters**

- `z` (`int`) — Global lower cell plane. The window must cover z−1 through z+2.
- `out` (`ndarray`) — Writable vector of at least six critical_point_dtype() records.
- `first_cell` (`int`) — Zero initially, then the continuation on this same layer.

**Returns**

- `tuple` — Number written and next cell, or None in the second slot when done.

### `window.gaussian_zyx_into`

```python
window.gaussian_zyx_into(z, sigma, out, *, radius=None, scratch=None, boundary='zero', cval=0)
```

Smooth the requested planes along Z, Y and X, preserving the input dtype and using zero outside the image by default.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `sigma` (`float or tuple`) — Scales in sample units. Zero skips the corresponding pass.
- `out` (`ndarray`) — Writable ZYX slab with the source dtype and full XY dimensions. Its depth selects how many consecutive planes to write.
- `radius` (`int or tuple`) — Half widths, defaulting to floor(4*sigma + 0.5).
- `boundary` (`str`) — Physical edge rule. Periodic support across Z requires full depth.
- `scratch` (`ndarray`) — Flat source-dtype workspace, one XY plane per active axis after the first. Omit to allocate.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray` — The supplied destination.

### `window.gradient2_into`

```python
window.gradient2_into(y, out, *, boundary='zero', cval=0)
```

Compute centered first differences along X and Y.

**Parameters**

- `y` (`int`) — First output row in the complete image.
- `out` (`tuple`) — Disjoint Float32 destinations in X, Y order.
- `boundary` (`str`) — Physical extension rule. The default uses zero.
- `cval` (`float`) — Exterior sample for constant extension.

**Returns**

- `tuple` — The supplied destination.

### `window.gradient3_into`

```python
window.gradient3_into(z, out, *, boundary='zero', cval=0)
```

Estimate how quickly intensity changes along X, Y and Z at each voxel.

Each component uses (next - previous) / 2. A unit ramp along X
gives an interior X component of +1.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `out` (`sequence of ndarray`) — Three writable float32 fields in XYZ order.
- `boundary` (`str`) — Choose zero, constant, reflect, mirror, nearest or periodic for XY. The Z exterior remains zero.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `array or sequence` — The supplied component destinations.

### `window.hessian2_into`

```python
window.hessian2_into(y, out, *, boundary='zero', cval=0)
```

Compute centered second differences on an XY image.

**Parameters**

- `y` (`int`) — First output row in the complete image.
- `out` (`tuple`) — Disjoint Float32 destinations in XX, XY, YY order.
- `boundary` (`str`) — Physical extension rule. The default uses zero.
- `cval` (`float`) — Exterior sample for constant extension.

**Returns**

- `tuple` — The supplied destination.

### `window.hessian3_into`

```python
window.hessian3_into(z, out, *, boundary='zero', cval=0)
```

Compute the symmetric matrix of second intensity derivatives at each voxel.

XX, YY and ZZ measure curvature along each axis. XY, XZ and YZ
measure how the slope along one axis changes along another.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `out` (`sequence of ndarray`) — Six writable float32 fields in XX, XY, XZ, YY, YZ, ZZ order.
- `boundary` (`str`) — Choose zero, constant, reflect, mirror, nearest or periodic for XY. The Z exterior remains zero.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `array or sequence` — The supplied component destinations.

### `window.hessian_at`

```python
window.hessian_at(point)
```

Interpolate a Hessian using the same four planes as window.extrema_into.

**Parameters**

- `point` (`sequence`) — Global XYZ position. The owning cell starts at floor(Z), capped at depth−3.

**Returns**

- `ndarray` — Six float64 values in XX, XY, XZ, YY, YZ, ZZ order.

### `window.label_into`

```python
window.label_into(connectivity, labels, parents)
```

Label the complete domain and return the component count.

**Parameters**

- `connectivity` (`int`) — Use 1 or 2 for four or eight neighbors in YX. In ZYX use 1, 2 or 3 for 6, 18 or 26 neighbors.
- `labels` (`ndarray`) — Complete int32 domain, or intp at 2**31 - 2 samples and above. Background is zero.
- `parents` (`ndarray`) — Flat unsigned scratch matching the label width, sized with label_workspace_len.

**Returns**

- `int` — Number of foreground components. Label zero is background.

### `window.laplacian_into`

```python
window.laplacian_into(z, out, *, boundary='zero', cval=0)
```

Compute the Laplacian by summing the three axial second derivatives. The boundary rule applies to XY.

**Parameters**

- `z` (`int`) — First global row (YX) or plane (ZYX). The leading output extent sets the interval.
- `out` (`ndarray`) — Writable YX or ZYX result in the source dtype. Its shape selects the output extent.
- `boundary` (`str`) — Choose zero, constant, reflect, mirror, nearest or periodic for XY. The Z exterior remains zero.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray` — The supplied destination.

### `window.maximum_into`

```python
window.maximum_into(z, out)
```

Find each local maximum in the requested planes using a radius of one, reflected image edges and total floating-point order.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `out` (`ndarray`) — Writable ZYX result in the source dtype. Its shape selects the output extent.

**Returns**

- `ndarray` — The supplied destination.

### `window.median_into`

```python
window.median_into(z, radius, out, *, boundary='zero', cval=0, scratch=None)
```

Filter the requested planes by the neighborhood median, skipping axes of length one in the full volume and using total floating-point order.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `radius` (`int`) — Nonnegative half width. Singleton axes contribute a single vote.
- `out` (`ndarray`) — Writable ZYX result in the source dtype. Its shape selects the output extent.
- `boundary` (`str`) — Use zero, reflect, mirror, nearest, periodic or constant. Periodic support across Z requires full depth.
- `scratch` (`ndarray`) — Flat array in the source dtype with at least (2*radius + 1)**k elements. Count k nonsingleton axes of the global shape. Omit to allocate.
- `cval` (`scalar, optional`) — Exterior sample for constant extension. Defaults to zero.

**Returns**

- `ndarray` — The supplied destination.

### `window.minimum_into`

```python
window.minimum_into(z, out)
```

Find each local minimum in the requested planes using a radius of one, reflected image edges and total floating-point order.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `out` (`ndarray`) — Writable ZYX result in the source dtype. Its shape selects the output extent.

**Returns**

- `ndarray` — The supplied destination.

### `window.resize_into`

```python
window.resize_into(output_shape, z, out, *, mode='linear')
```

Resize using the logical output shape and first destination row or plane.

**Parameters**

- `output_shape` (`tuple of int`) — Full target YX or ZYX shape, including rows or planes outside this call.
- `z` (`int`) — First global row (YX) or plane (ZYX). The leading output extent sets the interval.
- `out` (`ndarray`) — Writable YX or ZYX result in the source dtype. Its shape selects the output extent.
- `mode` (`str`) — Choose "linear" or "nearest". Boolean images require nearest.

**Returns**

- `ndarray` — The supplied destination.

### `window.signed_distance_into`

```python
window.signed_distance_into(z, radius, field, line, out)
```

Measure distance to the opposite mask class within a band around the boundary, with negative values inside the foreground.

**Parameters**

- `z` (`int`) — First global row (YX) or plane (ZYX). The leading output extent sets the interval.
- `radius` (`int`) — Positive distance band radius in samples.
- `field` (`ndarray`) — Flat float64 buffer of the first length from signed_distance_workspace.
- `line` (`ndarray`) — Separate flat float64 buffer of the second length from signed_distance_workspace.
- `out` (`ndarray`) — Signed float32 distances in pixels. Foreground is negative and background is positive. Distances at or beyond the band radius are NaN.

**Returns**

- `ndarray` — The supplied destination.

**Notes**

Distances at or beyond the band radius are NaN. Only physical Z ends add implicit background.

### `window.sobel2_into`

```python
window.sobel2_into(y, out)
```

Measure normalized Sobel magnitude on a plane with zero exterior.

**Parameters**

- `y` (`int`) — First output row in the complete image.
- `out` (`ndarray`) — Writable Float32 YX image.

**Returns**

- `ndarray` — The supplied destination.

### `window.sobel3_into`

```python
window.sobel3_into(z, out)
```

Measure edge strength with the 3D Sobel gradient using normalized smoothing weights and zero outside the volume.

**Parameters**

- `z` (`int`) — First global output plane. The destination depth determines the interval.
- `out` (`ndarray`) — Writable ZYX result in the source dtype. Its shape selects the output extent.

**Returns**

- `ndarray` — The supplied destination.

### `window.structure_tensor_into`

```python
window.structure_tensor_into(z, sigma, rho, scratch, out)
```

Describe local image orientation using the six independent components of the structure tensor.

**Parameters**

- `z` (`int`) — First global row (YX) or plane (ZYX). The leading output extent sets the interval.
- `sigma` (`tuple`) — Initial Gaussian (standard deviation in pixels, integer radius).
- `rho` (`tuple`) — Integration Gaussian (standard deviation in pixels, integer radius).
- `scratch` (`ndarray`) — Flat writable float32 storage sized by structure_tensor_workspace_len for this interval.
- `out` (`sequence of ndarray`) — Writable float32 fields in XX, XY, YY order for YX or XX, XY, XZ, YY, YZ, ZZ order for volumes.

**Returns**

- `array or sequence` — The supplied component destinations.

### `window.threshold_into`

```python
window.threshold_into(z, level, out)
```

Mark each sample in the requested planes as true when it exceeds the threshold.

**Parameters**

- `z` (`int`) — First global row (YX) or plane (ZYX). The leading output extent sets the interval.
- `level` (`scalar`) — Strict threshold in the source range. Use an integer for integer data. Equality produces false.
- `out` (`ndarray`) — Writable bool array for the requested interval.

**Returns**

- `ndarray` — The supplied destination.

## Neighborhood plans

The following methods are available on `plan`, an object returned by `cp.grey_plan`, `cp.median_plan`.

### `plan.apply_into`

```python
plan.apply_into(src, out, work=None)
```

Filter one image with the prepared neighborhood and boundary rule. Keep all writable buffers disjoint.

**Parameters**

- `src` (`ndarray`) — Input with the planned dtype and the rank of the footprint.
- `out` (`ndarray`) — Writable array of the input shape and dtype. Flat integer minima, maxima and medians also accept floating output.
- `work` (`ndarray`) — Flat writable workspace_dtype storage of workspace(shape) elements. Omit for automatic allocation.

**Returns**

- `ndarray` — The supplied destination.

### `plan.workspace`

```python
plan.workspace(shape)
```

Return the number of scratch elements needed to filter an image of this shape.

**Parameters**

- `shape` (`tuple of int`) — Complete logical dimensions in array order. Use ZYX for volumes.

**Returns**

- `int` — Element count for one invocation.

### `plan.workspace_bytes`

```python
plan.workspace_bytes(shape)
```

Return the size of one scratch buffer in bytes.

**Parameters**

- `shape` (`tuple of int`) — Complete logical dimensions in array order. Use ZYX for volumes.

**Returns**

- `int` — Byte count for one invocation.

### `plan.workspace_dtype`

Return the dtype required for the flat scratch array, using int64 for widened arithmetic.

## Tensor plans

The following methods are available on `tensor`, an object returned by `cp.tensor_plan`.

### `tensor.apply_into`

```python
tensor.apply_into(src, values, vectors, work=None)
```

Compute the structure tensor eigenvalues and selected eigenvectors for a volume. Keep all writable buffers disjoint.

**Parameters**

- `src` (`ndarray`) — ZYX volume in the planned floating dtype.
- `values` (`ndarray or sequence`) — Three eigenvalue fields in descending order, largest first.
- `vectors` (`ndarray or sequence`) — XYZ components for the selected direction, or three XYZ triples in descending eigenvalue order for a full plan. Each ZYX component must be contiguous. The leading field axis may be reversed.
- `work` (`ndarray`) — Flat writable plan-dtype storage of workspace(shape) elements. Omit for automatic allocation.

**Returns**

- `tuple` — The supplied values and vectors.

### `tensor.workspace`

```python
tensor.workspace(shape)
```

Return the number of scratch elements needed for the structure tensor eigensystem.

**Parameters**

- `shape` (`tuple of int`) — Complete logical dimensions in array order. Use ZYX for volumes.

**Returns**

- `int` — Element count for one invocation.

## Sampling plans

The following methods are available on `sampler`, an object returned by `cp.zoom_plan`, `cp.affine_plan`, `cp.rotate_plan`, `cp.shear_plan`.

### `sampler.apply_into`

```python
sampler.apply_into(src, out, work=None)
```

Resample an image at the coordinates defined by the prepared transform. Keep all writable buffers disjoint.

**Parameters**

- `src` (`ndarray`) — Input with the planned dtype and logical dimensions.
- `out` (`ndarray`) — Disjoint writable array with shape output_shape and the planned dtype.
- `work` (`ndarray`) — Flat writable float64 storage of workspace() elements. Omit for automatic allocation.

**Returns**

- `ndarray` — The supplied destination.

### `sampler.workspace`

```python
sampler.workspace()
```

Return the required number of float64 spline coefficient elements, zero without prefiltering.

**Returns**

- `int` — Element count for one invocation.

## FFT plans

The following methods are available on `fft`, an object returned by `cp.fft_plan`.

### `fft.close`

```python
fft.close()
```

Release the plan after any already-started calls return.

### `fft.forward_in_place`

```python
fft.forward_in_place(data, work=None)
```

Overwrite an exclusive complex volume with its full spectrum.

**Parameters**

- `data` (`ndarray`) — Writable complex64 array of the planned shape. The transform replaces its contents.
- `work` (`ndarray`) — Flat writable float32 storage of workspace_len(...) elements for this direction. Omit for automatic allocation.

**Returns**

- `ndarray` — The transformed input array.

### `fft.forward_into`

```python
fft.forward_into(src, out, work=None)
```

Write the unscaled spectrum and preserve src.

**Parameters**

- `src` (`ndarray`) — Input spatial array in float32 for real plans or complex64 for complex plans.
- `out` (`ndarray`) — Writable unshifted complex64 spectrum, packed along X for real plans.
- `work` (`ndarray`) — Flat writable float32 storage of workspace_len(...) elements for this direction. Omit for automatic allocation.

**Returns**

- `ndarray` — The supplied destination.

### `fft.inverse_consume`

```python
fft.inverse_consume(src, out, work=None)
```

Write the normalized real inverse using src as writable workspace.

**Parameters**

- `src` (`ndarray`) — Writable unshifted complex64 spectrum, packed along X for real plans.
- `out` (`ndarray`) — Writable spatial array in float32 for real plans or complex64 for complex plans.
- `work` (`ndarray`) — Flat writable float32 storage of workspace_len(...) elements for this direction. Omit for automatic allocation.

**Returns**

- `ndarray` — The supplied destination.

### `fft.inverse_in_place`

```python
fft.inverse_in_place(data, work=None)
```

Overwrite an exclusive full complex spectrum with its normalized inverse.

**Parameters**

- `data` (`ndarray`) — Writable complex64 array of the planned shape. The transform replaces its contents.
- `work` (`ndarray`) — Flat writable float32 storage of workspace_len(...) elements for this direction. Omit for automatic allocation.

**Returns**

- `ndarray` — The transformed input array.

### `fft.inverse_into`

```python
fft.inverse_into(src, out, work=None)
```

Write the normalized inverse and preserve the spectrum.

**Parameters**

- `src` (`ndarray`) — Input unshifted complex64 spectrum, packed along X for real plans.
- `out` (`ndarray`) — Writable spatial array in float32 for real plans or complex64 for complex plans.
- `work` (`ndarray`) — Flat writable float32 storage of workspace_len(...) elements for this direction. Omit for automatic allocation.

**Returns**

- `ndarray` — The supplied destination.

### `fft.workspace_len`

```python
fft.workspace_len(inverse=False, *, consume=False)
```

Return the number of float32 scratch elements required for the selected Fourier transform.

**Parameters**

- `inverse` (`bool`) — True selects normalized inverse execution.
- `consume` (`bool`) — True allows the real inverse to overwrite its packed input.

**Returns**

- `int` — Number of float32 elements for one execution.

## TIFF

Install the optional `chunkprocessing-tiff` distribution.

```python
import chunkprocessing_tiff as tiff
```

### `tiff.Finished`

Report the page count, file length and BigTIFF flag of a completed TIFF file.

### `tiff.Layout`

Describe the dimensions and interleaved sample format of a TIFF page.

### `Layout.dtype`

Return the decoded NumPy sample type, or None for an unsupported layout.

### `Layout.shape`

Return the decoded shape in YX order for scalar pages or YXC order for multiple channels.

### `tiff.PageInfo`

Describe one physical TIFF page, its effective layout and the tags present in its image file directory.

### `PageInfo.direct_candidate`

Indicate whether the page layout permits a direct read when the destination also meets the requirements.

### `PageInfo.dtype`

Return the decoded NumPy sample type, or None for an unsupported layout.

### `PageInfo.resolution`

Return the horizontal and vertical pixel densities and the TIFF unit code. Missing values are None.

### `PageInfo.shape`

Return the decoded shape in YX order for scalar pages or YXC order for multiple channels.

### `tiff.TiffReader`

```python
tiff.TiffReader(path, *, page_bytes=1073741824, block_bytes=67108864, allow_tiles=False)
```

Open one file without decoding. Indices address physical top-level IFDs.

**Parameters**

- `path` (`path-like`) — Local filesystem path.
- `page_bytes` (`int`) — Maximum decoded page length in bytes.
- `block_bytes` (`int`) — Maximum allowed block size in bytes.
- `allow_tiles` (`bool`) — Enable supported tiled pages as well as strips.

### `TiffReader.close`

```python
TiffReader.close()
```

Release the TIFF handle. Closing an unfinished writer removes its staging file and leaves any direct file in place.

### `TiffReader.page_info`

```python
TiffReader.page_info(index)
```

Inspect tags, read eligibility and block sizes without decoding.

**Parameters**

- `index` (`int`) — Zero-based physical page number in file order.

**Returns**

- `PageInfo` — Physical page metadata and eligibility for decoding.

### `TiffReader.read_page_into`

```python
TiffReader.read_page_into(index, out)
```

Fill exactly one writable caller-owned YX or YXC page.

**Parameters**

- `index` (`int`) — Zero-based physical page number in file order.
- `out` (`ndarray`) — Exact writable result buffer in page order.

**Returns**

- `ndarray` — The supplied destination.

### `tiff.TiffWriter`

```python
tiff.TiffWriter(path, *, variant='auto', byteorder='native', compression=False, rows_per_strip=0, resolution=None, deflate_level=0, direct=False)
```

Create a new TIFF or BigTIFF file without replacing an existing file. A successful context exit calls finish.

**Parameters**

- `path` (`path-like`) — Local filesystem path.
- `variant` (`str`) — Choose "auto", "classic" or "big" for the file format.
- `byteorder` (`str`) — Choose "native", "little" or "big" for file samples.
- `compression` (`bool or str`) — False or "none" for raw data, True or "deflate" for Deflate, or "lzw".
- `rows_per_strip` (`int`) — Strip height in rows. Zero selects a size automatically.
- `resolution` (`tuple`) — X and Y pixels per unit followed by the TIFF unit code.
- `deflate_level` (`int`) — Compression level 1 through 9, or zero for the codec default.
- `direct` (`bool`) — Write visibly to a new path. The caller must remove incomplete files on failure.

**Notes**

The default publishes a staged file at finish. Use direct=True only
in a private directory. The file is visible immediately. The caller
owns cleanup on all failures, including creation, abort and close.
Neither mode replaces an existing path.

Compression True selects Deflate. Set deflate_level from 1 through 9
or leave zero for the codec default. Resolution is (x, y, TIFF unit).

### `TiffWriter.abort`

```python
TiffWriter.abort()
```

Release the TIFF handle. Closing an unfinished writer removes its staging file and leaves any direct file in place.

### `TiffWriter.close`

```python
TiffWriter.close()
```

Release the TIFF handle. Closing an unfinished writer removes its staging file and leaves any direct file in place.

### `TiffWriter.finish`

```python
TiffWriter.finish()
```

Finalize and close, installing staged files. Return page and byte counts.

### `TiffWriter.write_page`

```python
TiffWriter.write_page(array, *, description='')
```

Append one borrowed YX scalar, YXC RGB8 or two-float page.

**Parameters**

- `array` (`ndarray`) — Native-endian, contiguous samples in image order.
- `description` (`str`) — Text for the ImageDescription tag on this page.

### `tiff.read_stack`

```python
tiff.read_stack(paths, out=None, **limits)
```

Read one scalar plane per supplied path in caller order.

**Parameters**

- `paths` (`sequence of paths`) — One explicit filename per slice, in the intended order.
- `out` (`ndarray`) — Exact writable result buffer in page order. Omit to allocate.
- `limits` (`keyword arguments`) — Reader limits accepted by TiffReader.

**Returns**

- `ndarray` — The supplied destination or a newly allocated result.

### `tiff.read_tiff`

```python
tiff.read_tiff(path, out=None, *, volume=None, **limits)
```

Read homogeneous physical scalar pages. No series selection or virtual mapping.

**Parameters**

- `path` (`path-like`) — Local filesystem path.
- `out` (`ndarray`) — Exact writable result buffer in page order. Omit to allocate.
- `volume` (`bool or None`) — Request a ZYX result even for a single page, or leave automatic shape detection enabled.
- `limits` (`keyword arguments`) — Reader limits accepted by TiffReader.

**Returns**

- `ndarray` — The supplied destination or a newly allocated result.

### `tiff.write_stack`

```python
tiff.write_stack(paths, array, *, sliced_dim=0, **options)
```

Write one contiguous scalar plane to each explicit destination.

**Parameters**

- `paths` (`sequence of paths`) — One explicit filename per slice, in the intended order.
- `array` (`ndarray`) — Native-endian, contiguous samples in image order.
- `sliced_dim` (`int`) — Axis whose successive planes correspond to paths.
- `options` (`keyword arguments`) — File creation settings accepted by TiffWriter.

**Notes**

With direct=True, supply paths in a private directory and discard the
directory on failure. The caller controls publication of the series.

### `tiff.write_tiff`

```python
tiff.write_tiff(path, array, **options)
```

Write scalar YX or ZYX. See TiffWriter for direct=True and cleanup.

**Parameters**

- `path` (`path-like`) — Local filesystem path.
- `array` (`ndarray`) — Native-endian, contiguous samples in image order.
- `options` (`keyword arguments`) — File creation settings accepted by TiffWriter.

**Returns**

- `Finished` — Page count, final byte length and BigTIFF status.

## Zarr

Install the optional `chunkprocessing-zarr` distribution.

```python
import chunkprocessing_zarr as zarr
```

### `zarr.ZarrArray`

```python
zarr.ZarrArray(path, *, access='read', max_chunk_bytes=67108864)
```

Open an array directory, e.g. scan.zarr/0, with stable metadata.

**Parameters**

- `path` (`path-like`) — Local filesystem path.
- `access` (`str`) — Use "read" for read-only access or "close" or "sync" for writing.
- `max_chunk_bytes` (`int`) — Maximum permitted decoded chunk size in bytes.

**Notes**

Use access="read" (default), "close" for ordinary writes or "sync"
to synchronize each file before rename. Neither write mode commits a
dataset. Shape and chunks follow metadata order. Fill is a native scalar.
Use as a context manager, with one handle per worker.

### `ZarrArray.close`

```python
ZarrArray.close()
```

Release native resources once any active call returns.

### `ZarrArray.read_chunk_into`

```python
ZarrArray.read_chunk_into(indices, dst)
```

Read one complete Zarr chunk into dst, including edge padding, and return dst. Discard dst after I/O errors.

**Parameters**

- `indices` (`tuple of int`) — Zero-based storage chunk coordinates along each array axis.
- `dst` (`ndarray`) — Writable destination in dataset dtype for the complete padded storage chunk.

**Returns**

- `ndarray` — The supplied padded buffer.

### `ZarrArray.read_into`

```python
ZarrArray.read_into(dst)
```

Read the full Zarr array into the supplied C-order destination and return it. Discard the destination on failure.

**Parameters**

- `dst` (`ndarray`) — Writable destination in dataset dtype for the entire logical array.

**Returns**

- `ndarray` — The supplied destination.

### `ZarrArray.write`

```python
ZarrArray.write(src, *, skip_fill=False)
```

Write a dense array. Optionally omit absent bitwise fill-only keys.

**Parameters**

- `src` (`ndarray`) — Borrowed source in dataset dtype for the entire logical array.
- `skip_fill` (`bool`) — Allow omission of missing keys whose complete payload matches the fill bits.

**Notes**

Complete keys already replaced remain visible if a later key fails.

### `ZarrArray.write_chunk`

```python
ZarrArray.write_chunk(indices, src)
```

Write one complete Zarr chunk from the supplied padded array, replacing any previous chunk at that position.

**Parameters**

- `indices` (`tuple of int`) — Zero-based storage chunk coordinates along each array axis.
- `src` (`ndarray`) — Borrowed source in dataset dtype for the complete padded storage chunk.

## HDF5

Install the optional `chunkprocessing-hdf5` distribution.

```python
import chunkprocessing_hdf5 as hdf5
```

### `hdf5.Hdf5Reader`

```python
hdf5.Hdf5Reader(path, dataset, *, max_chunk_bytes=67108864)
```

Read logical regions of a named HDF5 dataset in file axis order.

**Parameters**

- `path` (`path-like`) — Local filesystem path.
- `dataset` (`str`) — Name of the dataset inside the file, for example /entry/data.
- `max_chunk_bytes` (`int`) — Maximum permitted decoded chunk size in bytes.

### `Hdf5Reader.close`

```python
Hdf5Reader.close()
```

Close a reader or abort an unfinished writer.

### `Hdf5Reader.read_into`

```python
Hdf5Reader.read_into(origin, dst)
```

Read the selected HDF5 region into dst and return it. Its shape defines the selected extent.

**Parameters**

- `origin` (`tuple of int`) — Zero-based starting coordinates in file axis order.
- `dst` (`ndarray`) — Writable destination in dataset dtype for the region at origin. Its shape defines the selected extent.

**Returns**

- `ndarray` — The supplied destination.

### `hdf5.Hdf5Writer`

```python
hdf5.Hdf5Writer(path, dataset, shape, dtype, *, chunks=None, deflate=0, shuffle=False, sync=False, max_chunk_bytes=67108864)
```

Stage a new file. A successful context exit finishes the dataset.

**Parameters**

- `path` (`path-like`) — Local filesystem path.
- `dataset` (`str`) — Name of the dataset inside the file, for example /entry/data.
- `shape` (`tuple of int`) — Positive dataset extents in file axis order, last dimension fastest.
- `dtype` (`dtype-like`) — Source sample type.
- `chunks` (`tuple of int`) — Storage block extents in dataset order. Omit for contiguous storage.
- `deflate` (`int`) — Zero disables compression. Levels 1 through 9 require chunked storage.
- `shuffle` (`bool`) — Reorder bytes of each chunk before compression.
- `sync` (`bool`) — Request file synchronization on successful finish.
- `max_chunk_bytes` (`int`) — Maximum permitted decoded chunk size in bytes.

### `Hdf5Writer.close`

```python
Hdf5Writer.close()
```

Close a reader or abort an unfinished writer.

### `Hdf5Writer.finish`

```python
Hdf5Writer.finish()
```

Finalize and publish, failing if the target already exists.

### `Hdf5Writer.write`

```python
Hdf5Writer.write(origin, src)
```

Write one complete region from a native, packed array.

**Parameters**

- `origin` (`tuple of int`) — Zero-based starting coordinates in file axis order.
- `src` (`ndarray`) — Borrowed source in dataset dtype for the region at origin. Its shape defines the selected extent.
