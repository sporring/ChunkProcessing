"""Synchronous whole-array operations using the matching Rust shared library.

Use disjoint writable destinations. Keep inputs immutable and do not resize
or concurrently access writable storage during a call. No pixel data is copied
across the binding. Labeling returns a count and float_bounds returns scalars.
Image kernels return their destinations.
"""

import os
from functools import lru_cache

if __package__:
    from . import _native
else:
    import _native

__all__ = [
    "affine_plan",
    "boxes_into",
    "correlate_f32_into",
    "correlate_into",
    "edt_into",
    "float_bounds",
    "gaussian_derivative_into",
    "gaussian_into",
    "gaussian_zyx_into",
    "gradient_into",
    "grey_plan",
    "hessian_into",
    "label_into",
    "label_workspace_len",
    "maximum_into",
    "maximum_u16_into",
    "median_into",
    "median_plan",
    "minimum_into",
    "minimum_u16_into",
    "resize_into",
    "rotate_plan",
    "sample_into",
    "shear_plan",
    "sobel_magnitude_into",
    "tensor_plan",
    "threshold_into",
    "threshold_u16_into",
    "zoom_plan",
]


@lru_cache(maxsize=1)
def _library():
    lib = _native.load_matched(os.environ.get("CHUNKPROCESSING_LIB"))
    if lib is None:
        raise RuntimeError("Set CHUNKPROCESSING_LIB to the matching native library")
    return lib


def threshold_u16_into(src, level, out):
    """Write strict UInt16 > integer level into a Boolean array of rank 1–4."""
    if out is None or _native.threshold(_library(), src, level, out) is NotImplemented:
        raise ValueError("Invalid UInt16 threshold input or level")
    return out


def maximum_u16_into(src, out):
    """Centered 3×3×3 reflected maximum."""
    return _native.maximum_u16_into(_library(), src, out)


def minimum_u16_into(src, out):
    """Centered 3×3×3 reflected minimum."""
    return _native.minimum_u16_into(_library(), src, out)


def median_into(src, radius, out, *, mode="zero", scratch=None):
    """Odd median on nonsingleton axes. Use mode="reflect" to override zero exterior."""
    return _native.median_into(_library(), src, radius, out, mode=mode, scratch=scratch)


def resize_into(src, out, *, mode="linear"):
    """Resize to out.shape using endpoint linear or nearest sampling."""
    return _native.resize_into(_library(), src, out, mode=mode)


def correlate_f32_into(src, weights, out):
    """Apply finite Float32 weights in ZYX order with a zero exterior."""
    return _native.correlate_f32_into(_library(), src, weights, out)


def gaussian_derivative_into(
    src, sigma, out, *, order, axes=None, radius=None, mode="reflect", cval=0, scratch=None
):
    """Write floating Gaussian derivatives of orders 0–6 in selected axis order."""
    return _native.gaussian_derivative_into(
        _library(),
        src,
        sigma,
        out,
        order=order,
        axes=axes,
        radius=radius,
        mode=mode,
        cval=cval,
        scratch=scratch,
    )


def gaussian_zyx_into(
    src, sigma, out, *, order=0, radius=None, scratch=None, mode="reflect", cval=0, axes=None
):
    """Smooth selected axes or compute one floating first partial with order."""
    return _native.gaussian_zyx_into(
        _library(),
        src,
        sigma,
        out,
        order=order,
        radius=radius,
        scratch=scratch,
        mode=mode,
        cval=cval,
        axes=axes,
    )


def threshold_into(src, level, out):
    """Write strict src > level into a Boolean array of rank 1–4."""
    return _native.threshold_into(_library(), src, level, out)


def maximum_into(src, out):
    """Centered 3×3×3 reflected maximum, using total order for floats."""
    return _native.maximum_into(_library(), src, out)


def minimum_into(src, out):
    """Centered 3×3×3 reflected minimum, using total order for floats."""
    return _native.minimum_into(_library(), src, out)


def correlate_into(src, weights, out):
    """Apply ZYX weights with zero exterior. Use float32 weights except float64 for float64 input."""
    return _native.correlate_into(_library(), src, weights, out)


gaussian_into = gaussian_zyx_into


def median_plan(dtype, size=None, footprint=None, origin=0, mode="reflect", cval=0, *, axes=None):
    """Reusable upper-median plan for a box or a Boolean footprint."""
    return _native.median_plan(_library(), dtype, size, footprint, origin, mode, cval, axes=axes)


def grey_plan(
    kind,
    dtype,
    footprint=None,
    origin=0,
    mode="reflect",
    cval=0,
    *,
    size=None,
    axes=None,
    structure=None,
    arithmetic="typed",
):
    """Plan grayscale filtering. Wide non-flat integer morphology saturates only the result."""
    return _native.grey_plan(
        _library(),
        kind,
        dtype,
        footprint,
        origin,
        mode,
        cval,
        size=size,
        axes=axes,
        structure=structure,
        arithmetic=arithmetic,
    )


def sobel_magnitude_into(src, out, work=None, *, directional="wrap"):
    """Reflected Sobel magnitude. Use directional="wide" for exact integer sums of squares."""
    return _native.sobel_magnitude_into(_library(), src, out, work, directional=directional)


def gradient_into(src, sigma, out, *, method, mode="nearest", work=None):
    """Write Z,Y,X gradients using centered4, centered (three-point) or gaussian."""
    return _native.gradient_into(_library(), src, sigma, out, method=method, mode=mode, work=work)


def hessian_into(src, sigma, out, *, mode="nearest", work=None):
    """Write ZZ, ZY, ZX, YY, YX, XX centered differences after a single smoothing."""
    return _native.hessian_into(_library(), src, sigma, out, mode=mode, work=work)


def tensor_plan(dtype, sigma, rho, full=False, *, method="centered4"):
    """Plan ascending eigenvalues and the smallest or all XYZ eigenvectors. Defaults to centered4."""
    return _native.tensor_plan(_library(), dtype, sigma, rho, full, method=method)


def label_workspace_len(shape_zyx, connectivity):
    """Parent entries required for full-volume component labeling."""
    return _native.label_workspace_len(shape_zyx, connectivity)


def label_into(src, connectivity, labels, parents):
    """Write compact YX or ZYX labels and return the component count."""
    return _native.label_into(_library(), src, connectivity, labels, parents)


def boxes_into(labels, max_label, starts, stops, present):
    """Write half-open YX or ZYX bounds and presence for IDs 1 through max_label."""
    return _native.boxes_into(_library(), labels, max_label, starts, stops, present)


def edt_into(mask, distances, work=None):
    """Exact unsigned unit-grid Float64 distance to zero in YX or ZYX."""
    return _native.edt_into(_library(), mask, distances, work)


def zoom_plan(
    input_shape,
    output_shape,
    dtype,
    order=1,
    mode="constant",
    cval=0,
    grid_mode=False,
    *,
    prefilter=False,
):
    """Plan endpoint or pixel-center resampling."""
    return _native.zoom_plan(
        _library(),
        input_shape,
        output_shape,
        dtype,
        order,
        mode,
        cval,
        grid_mode,
        prefilter=prefilter,
    )


def affine_plan(
    input_shape,
    output_shape,
    dtype,
    matrix,
    offset,
    order=1,
    mode="constant",
    cval=0,
    *,
    prefilter=False,
):
    """Plan inverse affine mapping in array-axis order."""
    return _native.affine_plan(
        _library(),
        input_shape,
        output_shape,
        dtype,
        matrix,
        offset,
        order,
        mode,
        cval,
        prefilter=prefilter,
    )


def rotate_plan(
    input_shape,
    dtype,
    angle,
    axes=(1, 0),
    reshape=True,
    order=1,
    mode="constant",
    cval=0,
    *,
    prefilter=False,
):
    """Plan a centered rotation in degrees with optional expansion."""
    return _native.rotate_plan(
        _library(), input_shape, dtype, angle, axes, reshape, order, mode, cval, prefilter=prefilter
    )


def sample_into(src, coords, order, mode, cval, out, *, prefilter=False, work=None):
    """Interpolate at borrowed Float64 array coordinates."""
    return _native.sample_into(
        _library(), src, coords, order, mode, cval, out, prefilter=prefilter, work=work
    )


def shear_plan(shape, dtype, shifts_zyx, order=1, mode="nearest"):
    """Generate linspace shear coordinates directly during sampling."""
    return _native.shear_plan(_library(), shape, dtype, shifts_zyx, order, mode)


def float_bounds(src):
    """Return finite minimum, maximum, nonfinite and negative-zero flags."""
    return _native.float_bounds(_library(), src)
