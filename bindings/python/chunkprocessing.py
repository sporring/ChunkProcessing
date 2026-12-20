"""Synchronous whole-array operations using the matching Rust shared library.

Use disjoint writable destinations. Keep inputs immutable and do not resize
or concurrently access writable storage during a call. No pixel data is copied
across the binding. All functions return the supplied destination.
"""

import os
from functools import lru_cache

if __package__:
    from . import _native
else:
    import _native

__all__ = [
    "correlate_f32_into",
    "correlate_into",
    "gaussian_into",
    "gaussian_zyx_into",
    "gradient_into",
    "grey_plan",
    "hessian_into",
    "maximum_into",
    "maximum_u16_into",
    "median_into",
    "median_plan",
    "minimum_into",
    "minimum_u16_into",
    "resize_into",
    "sobel_magnitude_into",
    "tensor_plan",
    "threshold_into",
    "threshold_u16_into",
]


@lru_cache(maxsize=1)
def _library():
    lib = _native.load(os.environ.get("CHUNKPROCESSING_LIB"))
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


def gaussian_zyx_into(src, sigma, out, *, radius=None, scratch=None, mode="reflect", cval=0):
    """YX or ZYX Gaussian. Pass scalar or per-axis sigma and optional radii."""
    return _native.gaussian_zyx_into(
        _library(),
        src,
        sigma,
        out,
        radius=radius,
        scratch=scratch,
        mode=mode,
        cval=cval,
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


def median_plan(dtype, size=None, footprint=None, origin=0, mode="reflect", cval=0):
    """Reusable upper-median plan for a box or a Boolean footprint."""
    return _native.median_plan(_library(), dtype, size, footprint, origin, mode, cval)


def grey_plan(kind, dtype, footprint=None, origin=0, mode="reflect", cval=0, *, size=None):
    """Plan a minimum, maximum, erosion, dilation, opening, closing or top hat."""
    return _native.grey_plan(_library(), kind, dtype, footprint, origin, mode, cval, size=size)


def sobel_magnitude_into(src, out, work=None, *, directional="wrap"):
    """Unnormalized reflected directional magnitude with NumPy sqrt promotion for integer images."""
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
