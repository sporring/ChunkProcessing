"""Private synchronous full-array operations for the Python binding."""

import ctypes as c
import math
import weakref
from functools import lru_cache
from pathlib import Path
from sys import float_info

import numpy as np

API_REVISION = 11
ARRAY_FILTER_REVISION = 2

_TYPES = {
    np.dtype(name): kind
    for name, kind in [
        ("u1", "u8"),
        ("i1", "i8"),
        ("u2", "u16"),
        ("i2", "i16"),
        ("u4", "u32"),
        ("i4", "i32"),
        ("f4", "f32"),
        ("f8", "f64"),
        ("?", "mask"),
    ]
}


# Only these explicitly selected operations have a wide-integer ABI.
_WIDE = {np.dtype("i8"): "i64", np.dtype("u8"): "u64"}
_SELECT_TYPES = _TYPES | _WIDE
_LIMITS = {
    dtype: (np.iinfo(dtype).min, np.iinfo(dtype).max)
    for dtype in _SELECT_TYPES
    if dtype.kind in "iu"
}


def _kind(src, *, masks=True, types=_TYPES):
    if (
        type(src) is not np.ndarray
        or src.dtype not in types
        or (not masks and src.dtype == np.bool_)
    ):
        raise ValueError("Unsupported scalar image dtype")
    return types[src.dtype]


_THRESHOLDS = {
    dtype: "cp_v1_threshold" if kind == "u16" else "cp_v1_threshold_array_" + kind
    for dtype, kind in _SELECT_TYPES.items()
    if kind != "mask"
}


@lru_cache(maxsize=4)
def _load(path, *, minimum_revision=0):
    # Only historical benchmark controls use the partial, unchecked adapter.
    lib = c.CDLL(path)  # Synchronous calls release the GIL. No Python callbacks.
    lib.cp_v1_abi.argtypes = []
    lib.cp_v1_abi.restype = c.c_uint32
    abi = lib.cp_v1_abi()
    if abi != 3 and (minimum_revision or abi not in (1, 2)):
        if minimum_revision:
            raise OSError(f"Native ABI {abi}, expected 3")
        return None, False
    if minimum_revision:
        query = getattr(lib, "cp_v1_api_revision", None)
        if query is None:
            raise OSError(f"Missing cp_v1_api_revision, need API revision >= {minimum_revision}")
        query.argtypes = []
        query.restype = c.c_uint32
        revision = query()
        if revision < minimum_revision:
            raise OSError(f"Native API revision {revision}, need >= {minimum_revision}")
    u, p, flag = c.c_uint64, c.c_void_p, c.c_uint8
    image = [u, u, u, p, u]
    dst = [p, u]
    signatures = {
        name: image + [u, p, p, p]
        for name in ("boxes_i32", "boxes_intp", "boxes_yx_i32", "boxes_yx_intp")
    }
    signatures["distance_scratch"] = [u, u, u, c.c_uint32, c.c_uint32, p]
    signatures["median_preferred_scratch_len"] = [u, u, u, c.c_uint32, flag, p]
    signatures["derivative_workspace_bytes"] = [u, u, u, p, p, p, p, p, p]
    derivative = image + [p, p, p, p, p, c.c_double] + dst + dst
    for dtype, kind in _SELECT_TYPES.items():
        signatures["sample_" + kind] = image + image + [flag, flag, flag, c.c_double, p, p, p]
        signatures["sample_strided_" + kind] = signatures["sample_" + kind] + [p]
        signatures["maximum_volume_" + kind] = image + dst
        signatures["minimum_volume_" + kind] = image + dst
        signatures["median_volume_" + kind] = image + [c.c_uint32, flag] + dst + dst
        if kind != "mask":
            signatures[_THRESHOLDS[dtype].removeprefix("cp_v1_")] = [
                p, u, np.ctypeslib.as_ctypes_type(dtype), flag, p, u
            ]
            signatures["label_" + kind] = image + [flag, flag] + dst + dst + [p]
            signatures["edt_" + kind] = image + dst + dst
            if dtype in _WIDE:
                continue
            signatures["spline_" + kind] = signatures["sample_" + kind] + [flag] + dst
            signatures["spline_strided_" + kind] = signatures["spline_" + kind] + [p]
            for result in (kind, "f32", "f64") if dtype.kind in "iu" else (kind,):
                signatures[f"gaussian_lines_{kind}_{result}"] = (
                    image + [p, p, p, p, c.c_double] + dst + dst
                )
        signatures["resize_volume_" + kind] = image + [u, u, u, flag] + dst
        border = [flag, c.c_double]
        signatures["neighborhood_volume_" + kind] = image + [flag, p, u] + border + dst + dst
        signatures["rectangle_volume_" + kind] = signatures["neighborhood_volume_" + kind]
        if dtype.kind in "iu":
            signatures["sobel_wide_volume_" + kind] = image + [flag] + dst
            for result in ("f32", "f64"):
                signatures[f"derivative_volume_{kind}_{result}"] = derivative
                signatures[f"extrema_volume_{kind}_{result}"] = image + [flag] + dst
                signatures[f"median_volume_{kind}_{result}"] = signatures["median_volume_" + kind]
                for op in ("rectangle", "neighborhood"):
                    signatures[f"{op}_volume_{kind}_{result}"] = signatures[f"{op}_volume_{kind}"]
        if kind in ("f32", "f64"):
            signatures["float_bounds_" + kind] = [p, u, p]
            signatures["gaussian_partial_" + kind] = image + [p, p, flag, flag] + dst + dst
            signatures["analysis_volume_" + kind] = (
                image + [flag, flag, c.c_double, c.c_double, p, u, u] + dst
            )
        if kind != "mask":
            signatures["structured_volume_" + kind] = (
                image + [flag, p, u, p, u] + border + dst + dst
            )
            if dtype.kind in "iu":
                signatures["structured_wide_volume_" + kind] = signatures[
                    "structured_volume_" + kind
                ]
            signatures["sobel_volume_" + kind] = image + [flag] + dst
            signatures["gaussian_mode_volume_" + kind] = image + [p, p] + border + dst + dst
            signatures["correlate_volume_" + kind] = image + image + dst
            signatures["gaussian_volume_" + kind] = image + [p, p] + dst + dst
            signatures["derivative_volume_" + kind] = derivative
            if dtype.kind == "f":
                signatures["gaussian_propagate_" + kind] = derivative
                for op in ("maximum", "minimum", "median", "neighborhood", "rectangle"):
                    base = f"{op}_volume_{kind}"
                    signatures[base + "_propagate"] = signatures[base]
    numeric = [kind for kind in _TYPES.values() if kind != "mask"]
    for source in numeric:
        for target in numeric:
            suffix = source if source == target else f"{source}_{target}"
            signatures["stretch_" + suffix] = dst + [c.c_double] * 4 + dst
    for kind in ("f32", "f64"):
        signatures["cross3_" + kind] = dst * 9
    signatures["symmetric_eigenvalues3_f32"] = [p, p, u]
    signatures["symmetric_eigenvector3_f32"] = [p, p, u, c.c_int32]
    signatures["symmetric_eigensystem3_f32"] = [p, p, u]
    signatures["fft_plan"] = [flag, u, u, u, p, p]
    signatures["fft_execute"] = [p, flag, p, u, p, u, p, u]
    signatures["pack_mask"] = dst + [u, flag] + dst
    signatures["unpack_mask"] = dst + [u] + dst
    signatures["threshold_packed_u16"] = dst + [c.c_uint16, flag, u] + dst
    signatures["compare_packed_u16"] = [c.c_int32] + dst + dst + [u] + dst
    signatures["packed_logic"] = [c.c_int32] + dst + dst + [u] + dst
    signatures["packed_not"] = dst + [u] + dst
    signatures["packed_zonohedral"] = [u, u, u, flag, c.c_uint32] + dst + dst + dst
    signatures["packed_count"] = dst + [u, p]
    signatures["fft_free"] = [p]
    signatures["stationary"] = [u, u, u, u, p, u, u, p, p, u, p]
    signatures["surface_area"] = [p, u, c.c_double, c.c_double, c.c_double, p]
    signatures["length"] = [u] + signatures["surface_area"]
    signatures["binary_volume"] = [u, p, u, u, u, u, c.c_double, c.c_double, c.c_double, p]
    signatures["draw"] = [u, u, p, u, u, u, u, u, u, u, u, p, p, u]
    signatures["z_order"] = [u, p, u, u, p]
    signatures["intersections"] = [u, p, u, p, u, u, p, u, p]
    signatures["transform_points"] = [u, p, u, p, u]
    signatures["matrix3"] = [p, u, u, p]
    signatures["region"] = [p]
    signatures["region_bytes"] = [u]
    results = {"region": c.c_int64, "region_bytes": u}
    complete = True
    for name, args in signatures.items():
        symbol = "cp_v1_" + name
        fn = getattr(lib, symbol, None)
        if fn is None:
            if minimum_revision:
                raise OSError(f"Missing required native export {symbol}")
            complete = False
        else:
            fn.argtypes = args
            fn.restype = results.get(name, c.c_int32)
    return (lib if hasattr(lib, "cp_v1_threshold") else None), complete


def require_matched(path):
    """Apply the numerical contract before returning a native handle."""
    if not path or c.sizeof(c.c_void_p) != 8:
        raise OSError("Expected a numerical library path and 64-bit pointers")
    lib, _ = _load(str(Path(path).resolve()), minimum_revision=API_REVISION)
    return lib


def load_matched(path):
    """Require the complete export set for this array adapter."""
    try:
        return require_matched(path)
    except (OSError, AttributeError):
        return None


def _check(status):
    if status == 1:
        raise ValueError("Invalid array, kernel or workspace")
    if status == 2:
        raise ValueError("Writable arrays overlap other storage")
    if status:
        raise RuntimeError("Native execution failed. Discard output.")


def _dense(a, dtype):
    return (
        type(a) is np.ndarray
        and a.dtype == dtype
        and a.dtype.metadata is None
        and a.flags.aligned
        and a.flags.c_contiguous
        and min(a.strides, default=0) >= 0
    )


def _volume(a, dtype):
    return _dense(a, dtype) and a.ndim == 3 and a.size > 0


def _validate(src, out, dtype, *, resize=False):
    if (
        not _dense(src, dtype) or src.ndim not in (2,3) or not src.size
        or not _dense(out, dtype) or src.ndim != out.ndim or not out.size
        or not out.flags.writeable
        or (not resize and src.shape != out.shape)
    ):
        raise ValueError("Expected contiguous YX or ZYX arrays and a writable destination")


class PackedMask:
    """Borrow dense native UInt64 words with a logical pixel width.

    Parameters
    ----------
    words : ndarray
        C-contiguous native uint64 words. X runs from low to high bits within each
        word.
    width : int
        Unpadded number of pixels per row. The last storage dimension is
        ceil(width/64).

    Notes
    -----
    The last axis has ceil(width / 64) words. Low X occupies the low bits.
    Inputs must have zero high padding. Writable destinations may be uninitialized.
    Use empty(shape) to allocate or pass a caller-owned ndarray and width.
    """

    __slots__ = ("_words", "_shape")

    def __init__(self, words, width):
        if not _dense(words, np.uint64) or not 1 <= words.ndim <= 4:
            raise ValueError("Expected aligned contiguous UInt64 words of rank 1–4")
        self._shape = _mask_shape(words.shape[:-1] + (width,))
        self._words = words
        self._storage(False)

    @classmethod
    def empty(cls, shape):
        """Allocate uninitialized packed storage for a positive logical shape.

        Parameters
        ----------
        shape : tuple of int
            Positive pixel extents of rank 1 to 4, including the unpadded width.

        Returns
        -------
        PackedMask
            Uninitialized words with the requested pixel shape.
        """
        shape = _mask_shape(tuple(shape))
        return cls(np.empty(shape[:-1] + ((shape[-1] + 63) // 64,), np.uint64), shape[-1])

    @property
    def shape(self):
        """Return the mask shape in pixels, excluding padding at the end of each row."""
        return self._shape

    @property
    def words(self):
        """Return the original UInt64 array containing the packed mask without copying its data."""
        return self._words

    def _storage(self, write):
        words = self.words
        shape = self.shape
        if (
            not _dense(words, np.uint64)
            or words.shape != shape[:-1] + ((shape[-1] + 63) // 64,)
            or (write and not words.flags.writeable)
        ):
            raise ValueError("Invalid packed storage, pitch or write access")
        return words


def _mask_shape(shape):
    if not 1 <= len(shape) <= 4 or any(
        not isinstance(x, (int, np.integer)) or isinstance(x, (bool, np.bool_))
        or not 0 < int(x) <= np.iinfo(np.intp).max for x in shape
    ):
        raise ValueError("Expected one to four positive pixel dimensions")
    return tuple(map(int, shape))


def _words(mask, write=False, shape=None):
    if type(mask) is not PackedMask or (shape is not None and mask.shape != shape):
        raise ValueError("Expected a PackedMask with matching pixel shape")
    return mask._storage(write)


def _pixels(a, dtype, shape, write=False):
    if not _dense(a, dtype) or a.shape != shape or (write and not a.flags.writeable):
        raise ValueError("Invalid pixel shape, dtype, layout or write access")
    return a.ctypes.data, a.size


def pack_mask_into(lib, src, out):
    d = _words(out, True)
    a = _pixels(src, np.bool_, out.shape)
    _check(lib.cp_v1_pack_mask(*a, out.shape[-1], 0, d.ctypes.data, d.size))
    return out


def unpack_mask_into(lib, src, out):
    a = _words(src)
    d = _pixels(out, np.bool_, src.shape, True)
    _check(lib.cp_v1_unpack_mask(a.ctypes.data, a.size, src.shape[-1], *d))
    return out


def threshold_packed_into(lib, src, level, out):
    d = _words(out, True)
    a = _pixels(src, np.uint16, out.shape)
    if not isinstance(level, (int, np.integer)) or not 0 <= int(level) <= 65535:
        raise ValueError("Expected a UInt16 threshold")
    _check(lib.cp_v1_threshold_packed_u16(*a, int(level), 0, out.shape[-1], d.ctypes.data, d.size))
    return out


def compare_packed_into(lib, a, b, op, out):
    d = _words(out, True)
    x = _pixels(a, np.uint16, out.shape)
    y = _pixels(b, np.uint16, out.shape)
    code = ("eq", "ne", "lt", "le", "gt", "ge").index(op)
    _check(lib.cp_v1_compare_packed_u16(code, *x, *y, out.shape[-1], d.ctypes.data, d.size))
    return out


def packed_logic_into(lib, a, b, op, out):
    d = _words(out, True)
    x = _words(a, shape=out.shape)
    y = _words(b, shape=out.shape)
    code = ("and", "or", "xor", "difference").index(op)
    _check(lib.cp_v1_packed_logic(code, x.ctypes.data, x.size, y.ctypes.data, y.size,
                                  out.shape[-1], d.ctypes.data, d.size))
    return out


def packed_not_into(lib, src, out):
    d = _words(out, True)
    a = _words(src, shape=out.shape)
    _check(lib.cp_v1_packed_not(a.ctypes.data, a.size, out.shape[-1], d.ctypes.data, d.size))
    return out


def packed_zonohedral_into(lib, src, op, radius, out, scratch):
    a = _words(src)
    d = _words(out, True, src.shape)
    if (
        len(src.shape) not in (2,3)
        or not isinstance(radius, (int, np.integer))
        or isinstance(radius, (bool, np.bool_))
        or not 0 <= int(radius) <= 32
        or (radius == 0) != (scratch is None)
    ):
        raise ValueError("Expected YX or ZYX, radius 0–32 and scratch only for positive radii")
    code = ("dilate", "erode", "open", "close").index(op)
    temp = (None, 0)
    if scratch is not None:
        t = _words(scratch, True, src.shape)
        temp = (t.ctypes.data, t.size)
    _check(lib.cp_v1_packed_zonohedral(
        *_trailing_shape(src.shape), code + (4 if len(src.shape) == 2 else 0), int(radius), a.ctypes.data, a.size, d.ctypes.data, d.size, *temp
    ))
    return out


def packed_count(lib, src):
    a = _words(src)
    n = c.c_uint64()
    _check(lib.cp_v1_packed_count(a.ctypes.data, a.size, src.shape[-1], c.byref(n)))
    return n.value


def stretch_into(lib, src, in_lo, in_hi, out_lo, out_hi, out):
    source, target = _kind(src, masks=False), _kind(out, masks=False)
    if not (_dense(src, src.dtype) and 1 <= src.ndim <= 4 and src.size
            and _dense(out, out.dtype) and out.shape == src.shape and out.flags.writeable):
        raise ValueError("Expected matching dense images and a writable destination")
    suffix = source if source == target else f"{source}_{target}"
    fn = getattr(lib, "cp_v1_stretch_" + suffix)
    _check(fn(src.ctypes.data, src.size, in_lo, in_hi, out_lo, out_hi, out.ctypes.data, out.size))
    return out


def threshold_into(lib, src, level, out):
    if type(src) is not np.ndarray or not _dense(src, src.dtype) or not 1 <= src.ndim <= 4:
        raise ValueError("Expected a dense image of rank 1–4")
    if not _dense(out, np.bool_) or out.shape != src.shape or not out.flags.writeable:
        raise ValueError("Expected a matching writable bool destination")
    dtype, level = _threshold_level(src.dtype, level)
    fn = getattr(lib, _THRESHOLDS[dtype])
    _check(fn(src.ctypes.data, src.size, level, 0, out.ctypes.data, out.size))
    return out


def _threshold_level(dtype, level):
    limits = _LIMITS.get(dtype)
    if limits is not None:
        if type(level) is not int:
            if not isinstance(level, (int, np.integer)) or (dtype in _WIDE and type(level) is bool):
                raise ValueError("Expected an integer threshold")
            level = int(level)
        if not limits[0] <= level <= limits[1]:
            raise ValueError("Expected an integer level in the source range")
    elif dtype == np.bool_:
        if not isinstance(level, (bool, int, np.bool_, np.integer)) or level not in (
            0,
            1,
        ):
            raise ValueError("Expected a Boolean level")
        # Raw true bytes can be any nonzero value. No byte compares above 255.
        dtype, level = np.dtype("u1"), 255 if level else 0
    else:
        if dtype not in _THRESHOLDS:
            raise ValueError("Unsupported scalar image dtype")
        if not isinstance(level, (float, int, np.floating, np.integer)):
            raise ValueError("Expected a floating level")
        try:
            level = float(level)
        except OverflowError as e:
            raise ValueError("Level out of range") from e
        if not math.isfinite(level) or abs(level) > float(np.finfo(dtype).max):
            raise ValueError("Expected a finite level in the source range")
    return dtype, level


def _rank_suffix(policy, dtype):
    if type(policy) is str and policy == "total":
        return ""
    if type(policy) is str and policy == "propagate" and dtype.kind == "f":
        return "_propagate"
    raise ValueError("Expected total ordering or propagation for floating ranks")


def _extrema(lib, op, src, out, *, policy="total"):
    kind = _kind(src, types=_SELECT_TYPES)
    _validate(src, out, src.dtype)
    fn = getattr(lib, "cp_v1_" + op + "_volume_" + kind + _rank_suffix(policy, src.dtype))
    _check(fn(*_trailing_shape(src.shape), src.ctypes.data, src.size, out.ctypes.data, out.size))
    return out


def maximum_into(lib, src, out, *, policy="total"):
    return _extrema(lib, "maximum", src, out, policy=policy)


def minimum_into(lib, src, out, *, policy="total"):
    return _extrema(lib, "minimum", src, out, policy=policy)


def correlate_into(lib, src, weights, out, *, boundary="zero", cval=0):
    kind = _kind(src, masks=False)
    _validate(src, out, src.dtype)
    edge = _kernel_edge(boundary, cval)
    if boundary != "zero":
        return _region(lib, src, _Op.CORRELATE, 0, out, weights=weights, real=edge)
    if type(weights) is not np.ndarray or not weights.size or weights.ndim != src.ndim or not _dense(weights, np.float64 if kind == "f64" else np.float32):
        raise ValueError("Expected matching contiguous weights of matching rank")
    fn = getattr(lib, "cp_v1_correlate_volume_" + kind)
    _check(
        fn(
            *_trailing_shape(src.shape),
            src.ctypes.data,
            src.size,
            *_trailing_shape(weights.shape),
            weights.ctypes.data,
            weights.size,
            out.ctypes.data,
            out.size,
        )
    )
    return out


def resize_into(lib, src, out, *, mode="linear"):
    kind = _kind(src)
    _validate(src, out, src.dtype, resize=True)
    if type(mode) is not str or mode not in ("nearest", "linear"):
        raise ValueError("Expected nearest or linear")
    if kind == "mask" and mode != "nearest":
        raise ValueError("Boolean resize requires nearest sampling")
    fn = getattr(lib, "cp_v1_resize_volume_" + kind)
    _check(
        fn(
            *_trailing_shape(src.shape),
            src.ctypes.data,
            src.size,
            *_trailing_shape(out.shape),
            mode == "linear",
            out.ctypes.data,
            out.size,
        )
    )
    return out


def _workspace(src, scratch, length, *, dtype=None):
    if dtype is None:
        dtype = src.dtype
    if scratch is None:
        if not length:
            return None
        return np.empty(length, dtype=dtype)
    if (
        not _dense(scratch, dtype)
        or not scratch.flags.writeable
        or scratch.ndim != 1
        or scratch.size < length
    ):
        raise ValueError("Expected a writable flat workspace of the required dtype and length")
    return scratch if scratch.size else None


def median_preferred_scratch_len(lib, shape, dtype, radius):
    shape = _trailing_shape(_shape(shape))
    dtype = np.dtype(dtype)
    if dtype not in _SELECT_TYPES or type(radius) is not int or not 0 <= radius < 2**32:
        raise ValueError("Invalid median dtype or radius")
    kind = {"u8": 1, "u16": 2}.get(_SELECT_TYPES[dtype], 0)
    count = c.c_uint64()
    _check(lib.cp_v1_median_preferred_scratch_len(*shape, radius, kind, c.byref(count)))
    if count.value > np.iinfo(np.intp).max // dtype.itemsize:
        raise ValueError("Median workspace size overflow")
    return count.value


def median_into(lib, src, radius, out, *, boundary="zero", cval=0, scratch=None, policy="total"):
    if (
        type(src) is not np.ndarray
        or src.dtype not in _SELECT_TYPES
        or type(radius) is not int
        or not 0 <= radius < 2**32
        or type(boundary) is not str
        or boundary not in _MEDIAN_BOUNDARIES
    ):
        raise ValueError("Invalid median dtype, radius or boundary")
    _validate(src, out, src.dtype)
    fn = getattr(
        lib,
        "cp_v1_median_volume_" + _SELECT_TYPES[src.dtype] + _rank_suffix(policy, src.dtype),
    )
    length = (2 * radius + 1) ** sum(n > 1 for n in src.shape)
    if length > np.iinfo(np.intp).max // src.itemsize:
        raise ValueError("Median workspace size overflow")
    work = _workspace(src, scratch, length)
    bits = _median_fill(boundary, cval, src.dtype)
    if bits:
        op = _Op.MEDIAN_PROPAGATE if policy == "propagate" else _Op.MEDIAN
        return _region(lib, src, op, 0, out, arg=(radius, 5, bits), work=(work,))
    _check(
        fn(
            *_trailing_shape(src.shape),
            src.ctypes.data,
            src.size,
            radius,
            _MEDIAN_BOUNDARIES.index(boundary),
            out.ctypes.data,
            out.size,
            work.ctypes.data,
            work.size,
        )
    )
    return out


_BOUNDARIES = ("reflect", "mirror", "nearest", "periodic", "constant", "zero")
_MEDIAN_BOUNDARIES = ("zero", *_BOUNDARIES[:-1])
_OPERATIONS = (
    "median",
    "minimum",
    "maximum",
    "dilation",
    "opening",
    "closing",
    "white_tophat",
    "black_tophat",
)


def _boundary(boundary, cval, dtype=None):
    if type(boundary) is not str or boundary not in _BOUNDARIES:
        raise ValueError("Invalid boundary")
    if not isinstance(cval, (int, float, np.integer, np.floating, np.bool_)):
        raise ValueError("Expected a finite constant")  # noqa: TRY004 - adapter contract
    try:
        value = float(cval)
    except OverflowError as e:
        raise ValueError("Constant out of range") from e
    if not math.isfinite(value):
        raise ValueError("Expected a finite constant")
    if dtype is not None:
        if dtype.kind == "f":
            if abs(value) > float(np.finfo(dtype).max):
                raise ValueError("Constant out of range")
        else:
            lo, hi = _LIMITS.get(dtype, (0, 1))
            if not value.is_integer() or not lo <= value <= hi:
                raise ValueError("Expected a constant in the source type")
    return _BOUNDARIES.index(boundary), value


def _kernel_edge(boundary, cval):
    _, fill = _boundary(boundary, cval)
    return _MEDIAN_BOUNDARIES.index(boundary), fill


def _median_fill(boundary, cval, dtype):
    if boundary != "constant":
        return 0
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        if not isinstance(cval, (int, float, np.integer, np.floating)) or not info.min <= cval <= info.max or int(cval) != cval:
            raise ValueError("Expected an exact integer fill in the source type")
    else:
        _boundary(boundary, cval, dtype)
    return int.from_bytes(dtype.type(cval).tobytes(), "little")


def _spatial(src, out, dtype, output_dtype=None):
    if not (
        _dense(src, dtype)
        and src.size
        and src.ndim in (2, 3)
        and _dense(out, dtype if output_dtype is None else output_dtype)
        and out.shape == src.shape
        and out.flags.writeable
    ):
        raise ValueError("Expected matching contiguous YX or ZYX arrays and writable output")
    return (1,) + src.shape if src.ndim == 2 else src.shape


def _span(work):
    return (None, 0) if work is None else (work.ctypes.data, work.size)


def _gaussian_parameters(ndim, sigma, axes, radius, order):
    selected = tuple(range(ndim)) if axes is None else _axes(axes, ndim)

    def triple(value):
        return (0,) * (3 - ndim) + _expand(value, selected, ndim, 0)

    values = triple(sigma)
    if any(type(s) not in (int, float) or not 0 <= s <= float_info.max for s in values):
        raise ValueError("Expected finite nonnegative sigmas")
    sigmas = (c.c_double * 3)(*values)
    radii = None
    if radius is not None:
        sizes = triple(radius)
        if any(type(r) is not int or not 0 <= r < 2**63 for r in sizes):
            raise ValueError("Invalid radius")
        radii = (c.c_uint64 * 3)(*sizes)
    orders = triple(order)
    return selected, values, sigmas, radii, orders


def _pass_order(ndim, selected, boundary, cval):
    active = tuple(a + 3 - ndim for a in selected)
    passes = active + tuple(a for a in range(3) if a not in active)
    per_axis = _expand(boundary, active, 3, "reflect")
    codes = [_boundary(per_axis[a], cval)[0] for a in passes]
    border = ((c.c_uint8 * 3)(*passes), (c.c_uint8 * 3)(*codes), float(cval))
    return border


def _orders(orders):
    if any(type(o) is not int or not 0 <= o <= 6 for o in orders) or not any(orders):
        raise ValueError("Expected derivative orders 0 to 6")
    return (c.c_uint8 * 3)(*orders)


def _derivative_bytes(lib, shape, sigmas, radii, border):
    result = c.c_uint64()
    _check(
        lib.cp_v1_derivative_workspace_bytes(*shape, sigmas, radii, *border[:3], c.byref(result))
    )
    return result.value


def gaussian_derivative_workspace_bytes(
    lib, shape, dtype, sigma, *, order, axes=None, radius=None, boundary="zero"
):
    dims = _shape(shape)
    dtype = np.dtype(dtype)
    if (
        dtype not in _TYPES
        or dtype.metadata is not None
        or dtype.kind not in "iu"
        or math.prod(dims) > np.iinfo(np.intp).max // dtype.itemsize
    ):
        raise ValueError("Expected an addressable 8/16/32-bit integer image")
    selected, _, sigmas, radii, orders = _gaussian_parameters(len(dims), sigma, axes, radius, order)
    border = (_orders(orders), *_pass_order(len(dims), selected, boundary, 0))
    return _derivative_bytes(lib, _trailing_shape(dims), sigmas, radii, border)


def _needs_propagation(lib, src, fill):
    # Reserve headroom for symmetric Float64 pairs and accumulated sums.
    limit = float_info.max / 4
    if abs(fill) > limit or (fill == 0 and math.copysign(1, fill) < 0):
        return True
    lo, hi, nonfinite, negative_zero = float_bounds(lib, src)
    return nonfinite or negative_zero or lo < -limit or hi > limit


def gaussian_zyx_into(
    lib,
    src,
    sigma,
    out,
    *,
    order=0,
    radius=None,
    scratch=None,
    boundary="zero",
    cval=0,
    axes=None,
    extended=False,
    policy="standard",
):
    kind = _kind(src, masks=False)
    result = _kind(out, masks=False)
    mixed = kind != result
    if mixed and not (src.dtype.kind in "iu" and result in ("f32", "f64")):
        raise ValueError("Unsupported Gaussian dtype pair")
    shape = _spatial(src, out, src.dtype, out.dtype)
    selected, values, sigmas, radii, orders = _gaussian_parameters(
        src.ndim, sigma, axes, radius, order
    )
    if type(policy) is not str or policy not in ("standard", "propagate", "auto"):
        raise ValueError("Unknown smoothing policy")
    propagate = policy == "propagate"
    if policy != "standard" and (mixed or src.dtype.kind != "f" or any(orders)):
        raise ValueError("Automatic selection and propagation require matching floating smoothing")
    if policy == "auto":
        modes = _expand(boundary, selected, src.ndim, "reflect")
        for rule in modes:
            _boundary(rule, cval)
        if "constant" in modes:
            _, cval = _boundary("constant", cval, src.dtype)
        else:
            cval = 0.0
        propagate = any(values) and _needs_propagation(lib, src, cval)
    elif propagate and kind == "f32":
        # CPU tuning: positive finite f32 pairs cannot overflow a Float64 sum.
        # With no negative zero or cancellation the regular vector path has
        # identical classification and zero signs, even for zero-weight tails.
        _, fill = _boundary("constant", cval, src.dtype)
        if math.copysign(1.0, fill) > 0:
            lo, _, bad, neg = float_bounds(lib, src)
            # With nonfinite samples every included tap must be positive.
            # The default radius is at most eight sigma when nonzero.
            # An explicit radius in that range gives exp(-32) or larger
            # before normalization, far above Float64 underflow.
            positive = radii is None or all(s == 0 or r <= 8 * s for r, s in zip(radii, values))
            if not neg and lo >= 0 and (not bad or positive):
                propagate = False
    if extended:
        _orders(orders)
    elif any(type(o) is not int or o not in (0, 1) for o in orders) or sum(orders) > 1:
        raise ValueError("Expected smoothing or one first partial")
    if not extended and any(orders):
        if (
            mixed
            or src.dtype.kind != "f"
            or type(boundary) is not str
            or boundary not in _BOUNDARIES
            or selected != tuple(sorted(selected))
        ):
            raise ValueError(
                "Expected same-type floating partial with one boundary in array order"
            )
        fn = getattr(lib, "cp_v1_gaussian_partial_" + kind)
        border = (orders.index(1), _boundary(boundary, cval)[0])
        planes = max(0, sum(s > 0 for s in values) - 1)
        work = _workspace(src, scratch, planes * shape[1] * shape[2])
        if boundary == "constant" and cval:
            a, b = (src, out) if src.ndim == 3 else (src[None], out[None])
            _region(lib, a, _Op.GAUSSIAN_PARTIAL, 0, b,
                    arg=(orders.index(1), int(radii is not None), 5),
                    real=(0., cval, *values, *(radii or ())), work=(work,))
            return out
    elif (
        propagate
        or extended
        or mixed
        or isinstance(boundary, (tuple, list))
        or selected != tuple(sorted(selected))
    ):
        if mixed and not extended and not any(values):
            raise ValueError("Mixed output requires smoothing")
        border = _pass_order(src.ndim, selected, boundary, cval)
        if extended or propagate:
            border = ((c.c_uint8 * 3)(*orders), *border)
            suffix = f"{kind}_{result}" if mixed else kind
            name = "gaussian_propagate_" if propagate else "derivative_volume_"
            fn = getattr(lib, "cp_v1_" + name + suffix)
        else:
            fn = getattr(lib, f"cp_v1_gaussian_lines_{kind}_{result}")
        if extended and out.dtype.kind in "iu":
            n = _derivative_bytes(lib, shape, sigmas, radii, border)
            work = _workspace(out, scratch, n // 8, dtype=np.float64)
        elif propagate and type(boundary) is str and selected == tuple(sorted(selected)):
            planes = max(0, sum(s > 0 for s in values) - 1)
            work = _workspace(out, scratch, planes * shape[1] * shape[2])
        else:
            work = _workspace(out, scratch, max(shape))
    else:
        border = _boundary(boundary, cval)
        if boundary == "reflect":
            fn = getattr(lib, "cp_v1_gaussian_volume_" + kind)
            border = ()
        else:
            fn = getattr(lib, "cp_v1_gaussian_mode_volume_" + kind)
        planes = max(0, sum(s > 0 for s in values) - 1)
        work = _workspace(src, scratch, planes * shape[1] * shape[2])
    _check(
        fn(
            *shape,
            src.ctypes.data,
            src.size,
            sigmas,
            radii,
            *border,
            out.ctypes.data,
            out.size,
            None if work is None else work.ctypes.data,
            0 if work is None else work.size,
        )
    )
    return out


gaussian_into = gaussian_zyx_into


def gaussian_derivative_into(
    lib,
    src,
    sigma,
    out,
    *,
    order,
    axes=None,
    radius=None,
    boundary="zero",
    cval=0,
    scratch=None,
):
    return gaussian_zyx_into(
        lib,
        src,
        sigma,
        out,
        order=order,
        axes=axes,
        radius=radius,
        boundary=boundary,
        cval=cval,
        scratch=scratch,
        extended=True,
    )


def sobel_magnitude_into(lib, src, out, work=None, *, directional="wrap"):
    kind = _kind(src, masks=False)
    promoted = src.dtype if src.dtype.kind == "f" else np.dtype(f"f{2 * src.itemsize}")
    shape = _spatial(src, out, src.dtype, promoted)
    if work is not None:
        _workspace(src, work, 0)
        if np.shares_memory(work, src) or np.shares_memory(work, out):
            raise ValueError("Workspace overlaps an image")
    if directional == "wrap":
        fn = getattr(lib, "cp_v1_sobel_volume_" + kind)
    elif directional == "wide" and src.dtype.kind in "iu":
        fn = getattr(lib, "cp_v1_sobel_wide_volume_" + kind)
    else:
        raise ValueError("Sobel directional must be 'wrap' or, for integer inputs, 'wide'")
    _check(fn(*shape, src.ctypes.data, src.size, src.ndim, out.ctypes.data, out.size))
    return out


def _integers(value):
    if isinstance(value, (tuple, list)):
        if len(value) not in (2, 3):
            raise ValueError("Expected a YX or ZYX tuple")
        values = tuple(value)
    else:
        values = (value,)
    if not 1 <= len(values) <= 3 or any(
        isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in values
    ):
        raise ValueError("Expected integers")
    return tuple(map(int, values))


def _expand(value, axes, rank, default):
    values = tuple(value) if isinstance(value, (list, tuple)) else (value,) * len(axes)
    if len(values) != len(axes):
        raise ValueError("Expected one parameter per selected axis")
    result = [default] * rank
    for axis, v in zip(axes, values):
        result[axis] = v
    return tuple(result)


class _Neighborhood:
    def __init__(
        self,
        lib,
        op,
        dtype,
        size,
        footprint,
        origin,
        boundary,
        cval,
        axes,
        structure=None,
        arithmetic="typed",
        policy="total",
    ):
        self._lib = lib
        self._op = op
        if dtype is None:
            raise ValueError("Missing neighborhood dtype")
        try:
            self.dtype = np.dtype(dtype)
        except TypeError as e:
            raise ValueError("Invalid neighborhood dtype") from e
        if self.dtype.metadata is not None or self.dtype not in _TYPES:
            raise ValueError("Unsupported neighborhood dtype")
        if self.dtype.kind == "b" and op in (6, 7):
            raise ValueError("Boolean subtraction is not supported")
        self._modes = None
        if isinstance(boundary, (tuple, list)):
            if op not in (1, 2) or structure is not None or not boundary:
                raise ValueError("Boundary sequences require rectangular extrema")
            self._modes = tuple(_boundary(v, cval, self.dtype)[0] for v in boundary)
            boundary = boundary[0]
        self._border = _boundary(boundary, cval, self.dtype)
        if type(arithmetic) is not str or arithmetic not in ("typed", "wide"):
            raise ValueError("Invalid morphology arithmetic")
        self._policy = policy
        self._suffix = _rank_suffix(policy, self.dtype)
        if self._suffix and structure is not None:
            raise ValueError("Propagation requires a flat footprint")
        self._wide = arithmetic == "wide"
        if self._wide and (structure is None or self.dtype.kind not in "iu"):
            raise ValueError("Wide arithmetic requires integer images and a structure")
        self._heights = None
        if structure is not None:
            if (
                size is not None
                or self.dtype.kind == "b"
                or type(structure) is not np.ndarray
                or structure.dtype.kind not in "iuf"
                or not np.isfinite(structure).all()
            ):
                raise ValueError("Expected a finite real structure for numeric morphology")
            if footprint is None:
                footprint = np.ones(structure.shape, dtype=bool)
        if (size is None) == (footprint is None):
            raise ValueError("Specify exactly one of size or footprint")
        self._axes = axes
        self._origin = origin if axes is not None else _integers(origin)
        self._cache = {}
        if footprint is not None:
            if (
                type(footprint) is not np.ndarray
                or footprint.dtype != np.bool_
                or footprint.ndim not in ((1, 2, 3) if axes is not None else (2, 3))
                or not footprint.size
            ):
                raise ValueError("Expected a Boolean YX or ZYX footprint")
            size = footprint.shape
            if structure is not None:
                if structure.shape != size:
                    raise ValueError("Structure and footprint shapes differ")
                active = structure[footprint]
                if self._wide:
                    if (
                        not active.size
                        or (active.dtype.kind == "f" and np.any(active != np.trunc(active)))
                        or int(active.min()) < -(2**32)
                        or int(active.max()) > 2**32
                    ):
                        raise ValueError("Expected integral heights of magnitude at most 2**32")
                    heights = active.astype(np.int64, copy=False)
                else:
                    heights = np.asarray(active, dtype=np.float64)
                    if not np.isfinite(heights).all() or (
                        self.dtype.kind != "f"
                        and (
                            np.any(np.abs(heights) > 2**32) or np.any(heights != np.trunc(heights))
                        )
                    ):
                        raise ValueError("Unsupported heights for this image type")
                heights.flags.writeable = False
                self._heights = heights
        if axes is not None:
            self._size = size
            self._footprint = None if footprint is None else footprint.copy()
            return
        self._size = _integers(size)
        if any(not 0 < n < 2**31 for n in self._size):
            raise ValueError("Invalid neighborhood size")
        rank = max(len(self._size), len(self._origin))
        if rank > 1:
            self._prepare(rank, footprint)

    def _prepare(self, rank, footprint=None):
        if rank in self._cache:
            return self._cache[rank]
        if self._axes is None:
            sizes = self._size * rank if len(self._size) == 1 else self._size
            origin = self._origin * rank if len(self._origin) == 1 else self._origin
        else:
            axes = _axes(self._axes, rank)
            sizes = _integers(_expand(self._size, axes, rank, 1))
            origin = _integers(_expand(self._origin, axes, rank, 0))
            if any(not 0 < n < 2**31 for n in sizes):
                raise ValueError("Invalid neighborhood size")
            if self._footprint is not None:
                if (self._op >= 3 or self._heights is not None) and axes != tuple(sorted(axes)):
                    raise ValueError("Morphology footprints require increasing axes")
                footprint = self._footprint.transpose(np.argsort(axes)).reshape(sizes)
        if len(sizes) != rank or len(origin) != rank:
            raise ValueError("Neighborhood rank mismatch")
        anchor = tuple(n // 2 + o for n, o in zip(sizes, origin))
        if any(not 0 <= a < n for a, n in zip(anchor, sizes)):
            raise ValueError("Origin outside footprint")
        if (
            self._heights is None
            and self._op
            and (max(sizes) > 3 or self._modes is not None)
            and (footprint is None or footprint.all())
        ):
            # A compact rectangular plan never enumerates the active voxels.
            if rank == 2:
                sizes = (1, *sizes)
                anchor = (0, *anchor)
            rows = [sizes, anchor]
            if self._modes is not None:
                selected = tuple(range(rank)) if self._axes is None else axes
                if len(selected) != len(self._modes):
                    raise ValueError("Expected one boundary per selected axis")
                active = tuple(a + 3 - rank for a in selected)
                order = active + tuple(a for a in range(3) if a not in active)
                rows.extend((order, self._modes + (0,) * (3 - len(active))))
            descriptor = np.array(rows, dtype=np.int32)
            descriptor.flags.writeable = False
            info = (None, descriptor, None, 0)
            self._cache[rank] = info
            return info
        if self._modes is not None:
            raise ValueError("Boundary sequences require a full rectangle")
        count = math.prod(sizes)
        if count > np.iinfo(np.intp).max // 12:
            raise ValueError("Neighborhood size overflow")
        # Dispatch existing reflected cubes before allocating any offset table.
        fast = None
        if (
            self._heights is None
            and self._axes is None
            and self._border[0] == 0
            and not any(origin)
            and len(set(sizes)) == 1
            and sizes[0] % 2
            and (footprint is None or footprint.all())
        ):
            if self._op == 0:
                fast = median_into
            elif sizes[0] == 3 and self._op in (1, 2, 3):
                fast = minimum_into if self._op == 1 else maximum_into
        offsets = None
        planes = 0
        if fast is None:
            if footprint is not None:
                active = np.nonzero(footprint)
                count = active[0].size
                if not count:
                    raise ValueError("Empty footprint")
            offsets = np.zeros((count, 3), dtype=np.int32)
            axes = (0, 2) if rank == 2 else (0, 1, 2)
            for i, axis in enumerate(axes):
                if footprint is None:
                    grid = offsets[:, axis].reshape(sizes)
                    grid[:] = (np.arange(sizes[i], dtype=np.int32) - anchor[i]).reshape(
                        (-1,) + (1,) * (rank - i - 1)
                    )
                else:
                    offsets[:, axis] = active[i] - anchor[i]
            offsets.flags.writeable = False
            if self._op >= 4:
                planes = min(count, 1 + int(np.ptp(offsets[:, 0])))
        info = fast, offsets, count, planes
        self._cache[rank] = info
        return info

    @property
    def workspace_dtype(self):
        """Return the dtype required for the flat scratch array, using int64 for widened arithmetic."""
        return np.dtype(np.int64) if self._wide else self.dtype

    def workspace_bytes(self, shape):
        """Return the size of one scratch buffer in bytes.

        Parameters
        ----------
        shape : tuple of int
            Complete logical dimensions in array order. Use ZYX for volumes.

        Returns
        -------
        int
            Byte count for one invocation.
        """
        return self.workspace(shape) * self.workspace_dtype.itemsize

    def workspace(self, shape):
        """Return the number of scratch elements needed to filter an image of this shape.

        Parameters
        ----------
        shape : tuple of int
            Complete logical dimensions in array order. Use ZYX for volumes.

        Returns
        -------
        int
            Element count for one invocation.
        """
        count = self._workspace_elements(shape)
        if count > np.iinfo(np.intp).max // self.workspace_dtype.itemsize:
            raise ValueError("Workspace exceeds addressable size")
        return count

    def _workspace_elements(self, shape):
        shape = _integers(shape)
        if (
            len(shape) not in (2, 3)
            or min(shape) <= 0
            or math.prod(shape) > np.iinfo(np.intp).max // self.dtype.itemsize
        ):
            raise ValueError("Invalid image shape")
        fast, _, count, planes = self._prepare(len(shape))
        if count is None:
            return 6 * max(shape)
        if fast is median_into:
            return self._size[0] ** sum(v > 1 for v in shape)
        if self._op == 0:
            return count
        if planes >= shape[0] or (self._heights is not None and planes):
            length = min(count, max(1, math.prod(shape[:-1]) - 1)) * shape[-1]
            if length > np.iinfo(np.intp).max // self.workspace_dtype.itemsize:
                raise ValueError("Row cache exceeds addressable size")
            return length
        return planes * math.prod(shape[1:])

    def apply_into(self, src, out, work=None):
        """Filter one image with the prepared neighborhood and boundary rule. Keep all writable buffers disjoint.

        Parameters
        ----------
        src : ndarray
            Input with the planned dtype and the rank of the footprint.
        out : ndarray
            Writable array of the input shape and dtype. Flat integer minima, maxima
            and medians also accept floating output.
        work : ndarray
            Flat writable workspace_dtype storage of workspace(shape) elements. Omit for
            automatic allocation.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        result = _kind(out)
        mixed = out.dtype != self.dtype
        if mixed and not (
            self.dtype.kind in "iu"
            and out.dtype.kind == "f"
            and self._op <= 2
            and self._heights is None
        ):
            raise ValueError("Unsupported rank output pair")
        shape = _spatial(src, out, self.dtype, out.dtype)
        length = self.workspace(src.shape)
        fast, offsets, count, _ = self._cache[src.ndim]
        scratch = _workspace(src, work, length, dtype=self.workspace_dtype)
        if mixed and fast is median_into:
            fn = getattr(self._lib, f"cp_v1_median_volume_{_TYPES[self.dtype]}_{result}")
            _check(
                fn(
                    *shape,
                    *_span(src),
                    self._size[0] // 2,
                    1,
                    *_span(out),
                    *_span(scratch),
                )
            )
            return out
        if fast is not None:
            a, b = (src, out) if src.ndim == 3 else (src[None], out[None])
            if fast is median_into:
                fast(
                    self._lib,
                    a,
                    self._size[0] // 2,
                    b,
                    boundary="reflect",
                    scratch=scratch,
                    policy=self._policy,
                )
            else:
                if scratch is not None and (
                    np.shares_memory(scratch, src) or np.shares_memory(scratch, out)
                ):
                    raise ValueError("Workspace overlaps an image")
                if mixed:
                    fn = getattr(self._lib, f"cp_v1_extrema_volume_{_TYPES[self.dtype]}_{result}")
                    _check(fn(*shape, *_span(src), int(fast is minimum_into), *_span(out)))
                else:
                    fast(self._lib, a, b, policy=self._policy)
            return out
        if count is not None and src.ndim == 2:
            shape = (src.shape[0], 1, src.shape[1])
        op = "rectangle" if count is None else "neighborhood"
        if self._heights is not None:
            op = "structured_wide" if self._wide else "structured"
        suffix = _TYPES[self.dtype] + ("_" + result if mixed else "")
        fn = getattr(self._lib, f"cp_v1_{op}_volume_{suffix}{self._suffix}")
        _check(
            fn(
                *shape,
                src.ctypes.data,
                src.size,
                self._op,
                offsets.ctypes.data,
                offsets.size,
                *(_span(self._heights) if self._heights is not None else ()),
                *self._border,
                out.ctypes.data,
                out.size,
                *_span(scratch),
            )
        )
        return out


def median_plan(
    lib,
    dtype,
    size=None,
    footprint=None,
    origin=0,
    boundary="zero",
    cval=0,
    *,
    axes=None,
    policy="total",
):
    return _Neighborhood(lib, 0, dtype, size, footprint, origin, boundary, cval, axes, policy=policy)


def grey_plan(
    lib,
    kind,
    dtype,
    footprint=None,
    origin=0,
    boundary="zero",
    cval=0,
    *,
    size=None,
    axes=None,
    structure=None,
    arithmetic="typed",
    policy="total",
):
    if structure is not None and kind in ("minimum", "maximum"):
        raise ValueError("Use erosion or dilation with structure")
    if kind == "erosion":
        kind = "minimum"
    if kind not in _OPERATIONS[1:]:
        raise ValueError("Unknown grayscale operation")
    return _Neighborhood(
        lib,
        _OPERATIONS.index(kind),
        dtype,
        size,
        footprint,
        origin,
        boundary,
        cval,
        axes,
        structure,
        arithmetic,
        policy,
    )


def _components(out, leading, shape, dtype, *, writable=True):
    if type(out) is np.ndarray:
        if out.shape != leading + shape:
            raise ValueError("Wrong component shape")
        parts = [out[i] for i in np.ndindex(leading)]
    elif type(out) in (tuple, list) and len(out) == math.prod(leading):
        parts = list(out)
    else:
        raise ValueError("Wrong number of component arrays")
    if any(not _dense(v, dtype) or v.shape != shape or (writable and not v.flags.writeable) for v in parts):
        raise ValueError("Expected matching dense components and writable outputs")
    return parts


def cross3_into(lib, a, b, out):
    if type(a) is np.ndarray and 2 <= a.ndim <= 5:
        shape, dtype = a.shape[1:], a.dtype
    elif (type(a) in (tuple, list) and len(a) == 3 and type(a[0]) is np.ndarray
          and 1 <= a[0].ndim <= 4):
        shape, dtype = a[0].shape, a[0].dtype
    else:
        raise ValueError("Expected three XYZ components of rank 1–4")
    if dtype not in (np.float32, np.float64):
        raise ValueError("Expected Float32 or Float64")
    # Keep every component alive until the synchronous native call returns.
    parts = _components(a, (3,), shape, dtype, writable=False)
    parts += _components(b, (3,), shape, dtype, writable=False)
    parts += _components(out, (3,), shape, dtype)
    fn = getattr(lib, "cp_v1_cross3_" + _TYPES[dtype])
    _check(fn(*(arg for v in parts for arg in (v.ctypes.data, v.size))))
    return out


def _scale(value):
    if type(value) not in (int, float) or not 0 <= value <= float_info.max:
        raise ValueError("Expected a finite nonnegative scale")
    return float(value)


# Codes 2 and 3 were reserved for ascending order. Mixed builds must fail.
_TENSOR_KINDS = {"largest": 4, "middle": 5, "smallest": 6, "full": 7}


class _Analysis:
    def __init__(self, lib, dtype, kind, method, sigma, rho=0):
        self._lib = lib
        try:
            self.dtype = np.dtype(dtype)
        except TypeError as e:
            raise ValueError("Invalid analysis dtype") from e
        if (
            dtype is None
            or self.dtype.metadata is not None
            or self.dtype not in (np.dtype("f4"), np.dtype("f8"))
        ):
            raise ValueError("Expected Float32 or Float64")
        methods = ("centered", "gaussian", "centered4")
        if method not in methods:
            raise ValueError("Unknown differentiation method")
        self._kind = kind
        self._method = methods.index(method)
        self._sigma = _scale(sigma)
        self._rho = _scale(rho)
        if method == "gaussian" and not self._sigma:
            raise ValueError("Sampled derivatives require positive sigma")

    def workspace(self, shape):
        """Return the number of scratch elements needed for the structure tensor eigensystem.

        Parameters
        ----------
        shape : tuple of int
            Complete logical dimensions in array order. Use ZYX for volumes.

        Returns
        -------
        int
            Element count for one invocation.
        """
        dims = _integers(shape)
        if len(dims) != 3 or min(dims) < 1:
            raise ValueError("Expected positive ZYX dimensions")
        d, h, w = dims
        planes = (5, 2, 7)[self._method] + (3 if self._kind >= _TENSOR_KINDS["largest"] else 0)
        count = planes * h * w
        if self._method == 2:
            count += 12 * (h + w)
        if max(count, d * h * w) > np.iinfo(np.intp).max // self.dtype.itemsize:
            raise ValueError("Analysis size overflow")
        return count

    def _apply(self, src, out, vectors, work, boundary="nearest", cval=0):
        if not _volume(src, self.dtype):
            raise ValueError("Expected a matching dense ZYX source")
        parts = _components(out, (6 if self._kind == 1 else 3,), src.shape, self.dtype)
        if self._kind >= _TENSOR_KINDS["largest"]:
            leading = (3, 3) if self._kind == _TENSOR_KINDS["full"] else (3,)
            parts.extend(_components(vectors, leading, src.shape, self.dtype))
        scratch = _workspace(src, work, self.workspace(src.shape))
        if self._kind in (0, 1):
            code, fill = _kernel_edge(boundary, cval)
            if boundary != "nearest":
                _region(self._lib, src, _Op.ANALYSIS, 0, parts,
                        arg=(self._method, self._kind, code), real=(self._sigma, fill),
                        work=(scratch,), components=len(parts))
                return
        table = (c.c_void_p * len(parts))(*(v.ctypes.data for v in parts))
        fn = getattr(self._lib, "cp_v1_analysis_volume_" + _TYPES[self.dtype])
        _check(
            fn(
                *src.shape,
                src.ctypes.data,
                src.size,
                self._kind,
                self._method,
                self._sigma,
                self._rho,
                table,
                len(parts),
                src.size,
                *_span(scratch),
            )
        )

    def apply_into(self, src, values, vectors, work=None):
        """Compute the structure tensor eigenvalues and selected eigenvectors for a volume. Keep all writable buffers disjoint.

        Parameters
        ----------
        src : ndarray
            ZYX volume in the planned floating dtype.
        values : ndarray or sequence
            Three eigenvalue fields in descending order, largest first.
        vectors : ndarray or sequence
            XYZ components for the selected direction, or three XYZ triples in
            descending eigenvalue order for a full plan. Each ZYX component
            must be contiguous. The leading field axis may be reversed.
        work : ndarray
            Flat writable plan-dtype storage of workspace(shape) elements. Omit for
            automatic allocation.

        Returns
        -------
        tuple
            The supplied values and vectors.
        """
        self._apply(src, values, vectors, work)
        return values, vectors


def gradient_into(lib, src, sigma, out, *, method, boundary="zero", cval=0, work=None):
    if type(src) is not np.ndarray:
        raise ValueError("Expected a ZYX array")
    _Analysis(lib, src.dtype, 0, method, sigma)._apply(src, out, None, work, boundary, cval)
    return out


def hessian_into(lib, src, sigma, out, *, boundary="zero", cval=0, work=None):
    if type(src) is not np.ndarray:
        raise ValueError("Expected a ZYX array")
    _Analysis(lib, src.dtype, 1, "centered", sigma)._apply(src, out, None, work, boundary, cval)
    return out


def tensor_plan(lib, dtype, sigma, rho, *, vectors="largest", method="centered4"):
    if type(vectors) is not str or vectors not in _TENSOR_KINDS:
        raise ValueError("Expected vectors='largest', 'middle', 'smallest' or 'full'")
    return _Analysis(lib, dtype, _TENSOR_KINDS[vectors], method, sigma, rho)


def _shape(value, ranks=(2, 3)):
    shape = _integers(value)
    if len(shape) not in ranks or min(shape) < 1 or math.prod(shape) > np.iinfo(np.intp).max:
        raise ValueError("Invalid spatial shape")
    return shape


def _trailing_shape(shape):
    return (1,) * (3 - len(shape)) + shape


def _destination(a, shape, dtype):
    if not (_dense(a, dtype) and a.shape == shape and a.flags.writeable):
        raise ValueError("Invalid destination dtype, shape or layout")


def _object_dims(shape):
    # The trailing singleton preserves the virtual no-site position (-1,0).
    return (*shape, 1) if len(shape) == 2 else shape


def label_workspace_len(shape_zyx, connectivity):
    shape = _shape(shape_zyx)
    if (
        isinstance(connectivity, bool)
        or not isinstance(connectivity, (int, np.integer))
        or not 1 <= connectivity <= len(shape)
    ):
        raise ValueError("Invalid connectivity for image rank")
    return (math.prod(shape) + 1) // 2 + 1


def _objects(src):
    kind = _kind(src, types=_SELECT_TYPES)
    if not (_dense(src, src.dtype) and src.size and src.ndim in (2, 3)):
        raise ValueError("Expected a dense YX or ZYX image")
    return "u8" if kind == "mask" else kind


def label_into(lib, src, connectivity, labels, parents):
    kind = _objects(src)
    length = label_workspace_len(src.shape, connectivity)
    dtype = np.dtype(np.int32 if src.size < 2**31 - 2 else np.intp)
    _destination(labels, src.shape, dtype)
    if not (
        _dense(parents, np.dtype(f"u{dtype.itemsize}"))
        and parents.ndim == 1
        and parents.flags.writeable
        and parents.size >= length
    ):
        raise ValueError("Invalid label workspace")
    count = c.c_uint64()
    fn = getattr(lib, "cp_v1_label_" + kind)
    _check(
        fn(
            # Keep each X row contiguous. Only EDT needs a trailing virtual axis.
            *_trailing_shape(src.shape),
            *_span(src),
            int(connectivity),
            8 * dtype.itemsize,
            *_span(labels),
            *_span(parents),
            c.byref(count),
        )
    )
    return count.value


def boxes_into(lib, labels, max_label, starts, stops, present):
    if not (
        (_dense(labels, np.int32) or _dense(labels, np.intp))
        and labels.size
        and labels.ndim in (2, 3)
    ):
        raise ValueError("Expected Int32 or Intp labels")
    if isinstance(max_label, bool) or not isinstance(max_label, (int, np.integer)) or max_label < 0:
        raise ValueError("Invalid maximum label")
    n = int(max_label)
    _destination(starts, (n, labels.ndim), np.intp)
    _destination(stops, (n, labels.ndim), np.intp)
    _destination(present, (n,), np.bool_)
    prefix = "cp_v1_boxes_yx_" if labels.ndim == 2 else "cp_v1_boxes_"
    fn = getattr(lib, prefix + ("i32" if labels.dtype == np.int32 else "intp"))
    _check(
        fn(
            *_object_dims(labels.shape),
            *_span(labels),
            n,
            starts.ctypes.data,
            stops.ctypes.data,
            present.ctypes.data,
        )
    )
    return starts, stops, present


def edt_into(lib, mask, distances, work=None):
    kind = _objects(mask)
    _destination(distances, mask.shape, np.float64)
    line = _workspace(distances, work, 3 * max(mask.shape))
    fn = getattr(lib, "cp_v1_edt_" + kind)
    _check(fn(*_object_dims(mask.shape), *_span(mask), *_span(distances), *_span(line)))
    return distances


def _axes(axes, rank):
    if type(axes) is np.ndarray and axes.ndim == 1:
        axes = tuple(axes)
    if isinstance(axes, (int, np.integer)):
        axes = (axes,)
    if (
        not isinstance(axes, (tuple, list))
        or not axes
        or any(
            isinstance(a, bool) or not isinstance(a, (int, np.integer)) or not -rank <= a < rank
            for a in axes
        )
    ):
        raise ValueError("Invalid spatial axes")
    normalized = tuple(int(a) % rank for a in axes)
    if len(set(normalized)) != len(normalized):
        raise ValueError("Duplicate spatial axes")
    return normalized


def validate_sampling_source(src):
    """Run the same source-only checks as order-zero point sampling."""
    _kind(src, types=_SELECT_TYPES)
    _sampling_storage(src, src.dtype, _shape(src.shape))
    return src


def _sampling_storage(src, dtype, shape):
    if (
        type(src) is not np.ndarray
        or src.shape != shape
        or src.dtype != dtype
        or src.dtype.metadata is not None
        or not src.flags.aligned
    ):
        raise ValueError("Unexpected sampling source")
    owner = src
    while type(owner.base) is np.ndarray:
        owner = owner.base
    if src.flags.c_contiguous and min(src.strides) >= 0:
        # Dense ndarrays can also be backed by the Python buffer protocol.
        # Exclude artificial stride descriptors with no verifiable buffer.
        if not owner.flags.owndata:
            try:
                memoryview(owner.base)
            except TypeError as exc:
                raise ValueError("Unverified sampling storage") from exc
        return src.size, ()
    if not (
        owner.flags.owndata
        and (owner.flags.c_contiguous or owner.flags.f_contiguous)
        and owner.dtype == dtype
        and all(s > 0 and s % dtype.itemsize == 0 for s in src.strides)
    ):
        raise ValueError("Expected positive pitches into contiguous NumPy storage")
    extent = dtype.itemsize + sum((n - 1) * s for n, s in zip(shape, src.strides))
    start = src.ctypes.data - owner.ctypes.data
    if start < 0 or extent > np.iinfo(np.intp).max or start + extent > owner.nbytes:
        raise ValueError("Sampling source extends beyond owner")
    strides = _trailing_shape(tuple(s // dtype.itemsize for s in src.strides))
    return extent // dtype.itemsize, ((c.c_uint64 * 3)(*strides),)


class _Sampling:
    def __init__(
        self,
        lib,
        input_shape,
        output_shape,
        dtype,
        order,
        boundary,
        cval,
        operation,
        transform=None,
        *,
        prefilter=False,
    ):
        self.input_shape = _shape(input_shape)
        self.output_shape = _shape(output_shape, (len(self.input_shape),))
        if dtype is None:
            raise ValueError("Expected a scalar dtype")
        try:
            self.dtype = np.dtype(dtype)
        except TypeError as e:
            raise ValueError("Invalid sample dtype") from e
        if self.dtype not in _SELECT_TYPES or self.dtype.metadata is not None:
            raise ValueError("Unsupported sample dtype")
        if type(prefilter) is not bool or type(order) is not int:
            raise ValueError("Invalid prefilter flag or order")
        if prefilter:
            if self.dtype.kind == "b" or not 2 <= order <= 5 or operation == 4:
                raise ValueError("Prefilter requires non-Boolean samples and order 2 through 5")
        elif order not in (0, 1) or (order and self.dtype.kind == "b"):
            raise ValueError("Expected nearest or linear interpolation, nearest only for masks")
        modes = ("constant", "nearest", "grid-constant")
        if type(boundary) is not str or boundary not in modes:
            raise ValueError("Unsupported sampling boundary")
        _, fill = _boundary("constant", cval, self.dtype if self.dtype.kind == "b" else None)
        if self.dtype in _WIDE and (
            operation != 3 or prefilter or boundary == "grid-constant" or fill != 0
        ):
            raise ValueError("64-bit pixels require point sampling, order 0 or 1 and zero fill")
        self._options = (operation, order, modes.index(boundary), fill)
        pad = 0 if boundary == "constant" else 24
        self._length = math.prod(n + pad for n in self.input_shape) if prefilter else 0
        if self._length > np.iinfo(np.intp).max // 8:
            raise ValueError("Coefficient field too large")
        self._transform = transform
        self._lib = lib

    def workspace(self):
        """Return the required number of float64 spline coefficient elements, zero without prefiltering.

        Returns
        -------
        int
            Element count for one invocation.
        """
        return self._length

    def apply_into(self, src, out, work=None):
        """Resample an image at the coordinates defined by the prepared transform. Keep all writable buffers disjoint.

        Parameters
        ----------
        src : ndarray
            Input with the planned dtype and logical dimensions.
        out : ndarray
            Disjoint writable array with shape output_shape and the planned dtype.
        work : ndarray
            Flat writable float64 storage of workspace() elements. Omit for automatic
            allocation.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        _destination(out, self.output_shape, self.dtype)
        return self._run(src, out, (self._transform, None, None), work)

    def _run(self, src, out, arrays, work):
        length, pitch = _sampling_storage(src, self.dtype, self.input_shape)
        suffix = ("strided_" if pitch else "") + _SELECT_TYPES[self.dtype]
        extra = ()
        if self._length:
            fn = getattr(self._lib, "cp_v1_spline_" + suffix)
            if work is None:
                work = np.empty(self._length, np.float64)
            elif (
                not _dense(work, np.float64)
                or work.ndim != 1
                or not work.flags.writeable
                or work.size < self._length
            ):
                raise ValueError("Expected flat writable Float64 coefficients")
            extra = (src.ndim, *_span(work))
        else:
            if work is not None:
                raise ValueError("Unexpected sampling workspace")
            fn = getattr(self._lib, "cp_v1_sample_" + suffix)
        _check(
            fn(
                *_trailing_shape(src.shape),
                src.ctypes.data,
                length,
                *_trailing_shape(out.shape),
                *_span(out),
                *self._options,
                *(None if a is None else a.ctypes.data for a in arrays),
                *extra,
                *pitch,
            )
        )
        return out


def zoom_plan(
    lib,
    input_shape,
    output_shape,
    dtype,
    order=1,
    boundary="constant",
    cval=0,
    grid_mode=False,
    *,
    prefilter=False,
):
    if type(grid_mode) is not bool:
        raise ValueError("Expected Boolean grid_mode")
    return _Sampling(
        lib,
        input_shape,
        output_shape,
        dtype,
        order,
        boundary,
        cval,
        int(grid_mode),
        prefilter=prefilter,
    )


def affine_plan(
    lib,
    input_shape,
    output_shape,
    dtype,
    matrix,
    offset,
    order=1,
    boundary="constant",
    cval=0,
    *,
    prefilter=False,
):
    rank = len(_shape(input_shape))
    matrix = np.asarray(matrix, dtype=np.float64)
    offset = np.asarray(offset, dtype=np.float64)
    if matrix.shape != (rank, rank) or offset.shape != (rank,):
        raise ValueError("Expected a square matrix and one offset per axis")
    transform = np.zeros((3, 4), np.float64)
    transform[-rank:, 3 - rank : 3] = matrix
    transform[-rank:, 3] = offset
    if not np.isfinite(transform).all():
        raise ValueError("Nonfinite affine mapping")
    return _Sampling(
        lib,
        input_shape,
        output_shape,
        dtype,
        order,
        boundary,
        cval,
        2,
        transform,
        prefilter=prefilter,
    )


def rotate_plan(
    lib,
    input_shape,
    dtype,
    angle,
    axes=(1, 0),
    reshape=True,
    order=1,
    boundary="constant",
    cval=0,
    *,
    prefilter=False,
):
    shape = _shape(input_shape)
    axes = sorted(_axes(axes, len(shape)))
    if (
        len(axes) != 2
        or type(reshape) is not bool
        or not isinstance(angle, (int, float, np.integer, np.floating))
        or not math.isfinite(angle)
    ):
        raise ValueError("Invalid rotation")
    # Reduce to +/-45 degrees so quarter turns are exact.
    degrees = abs(float(angle)) % 360
    quadrant = int((degrees + 45) // 90)
    theta = math.radians(degrees - 90 * quadrant)
    co, si = math.cos(theta), math.sin(theta)
    for _ in range(quadrant % 4):
        co, si = -si, co
    if angle < 0:
        si = -si
    rotation = np.array([[co, si], [-si, co]])
    lengths = np.array(shape, dtype=np.float64)[axes]
    output = list(shape)
    if reshape:
        for i, v in zip(axes, abs(rotation) @ lengths):
            output[i] = int(v + 0.5)
    matrix = np.eye(len(shape))
    matrix[np.ix_(axes, axes)] = rotation
    shift = np.zeros(len(shape))
    shift[axes] = (lengths - 1) / 2 - rotation @ ((np.array(output)[axes] - 1) / 2)
    return affine_plan(
        lib,
        shape,
        tuple(output),
        dtype,
        matrix,
        shift,
        order,
        boundary,
        cval,
        prefilter=prefilter,
    )


def sample_into(lib, src, coords, order, boundary, cval, out, *, prefilter=False, work=None):
    _kind(src, types=_SELECT_TYPES)
    if type(out) is not np.ndarray or not 1 <= out.ndim <= 3 or not out.size:
        raise ValueError("Invalid sample output")
    _destination(out, out.shape, src.dtype)
    if (
        not isinstance(coords, (np.ndarray, list, tuple))
        or (isinstance(coords, np.ndarray) and not coords.ndim)
        or len(coords) != src.ndim
    ):
        raise ValueError("Expected one coordinate array per input axis")
    arrays = tuple(coords)
    if any(not _dense(a, np.float64) or a.shape != out.shape for a in arrays):
        raise ValueError("Expected matching Float64 coordinate arrays")
    plan = _Sampling(
        lib, src.shape, src.shape, src.dtype, order, boundary, cval, 3, prefilter=prefilter
    )
    return plan._run(src, out, (None,) * (3 - src.ndim) + arrays, work)


def float_bounds(lib, src):
    kind = _kind(src)
    if (
        kind not in ("f32", "f64")
        or not _dense(src, src.dtype)
        or not 1 <= src.ndim <= 4
        or not src.size
    ):
        raise ValueError("Expected a nonempty dense Float32 or Float64 array")
    result = (c.c_double * 4)()
    _check(getattr(lib, "cp_v1_float_bounds_" + kind)(*_span(src), result))
    return result[0], result[1], bool(result[2]), bool(result[3])


def shear_plan(lib, shape, dtype, shifts_zyx, order=1, boundary="nearest"):
    shape = _shape(shape, (3,))
    shifts = np.asarray(shifts_zyx)
    if (
        shifts.shape != (3, 3)
        or shifts.dtype.kind not in "iu"
        or np.any(shifts.diagonal())
        or any(abs(int(s)) > 2**52 for s in shifts.flat)
        or boundary != "nearest"
    ):
        raise ValueError("Expected a zero-diagonal integer shift matrix and nearest exterior")
    matrix = np.array(shifts, dtype=np.float64, order="C", copy=True)
    return _Sampling(lib, shape, shape, dtype, order, boundary, 0, 4, matrix)


class _FftOwner:
    """A local reference keeps the plan alive while CDLL releases the GIL."""

    def __init__(self, lib, shape, real):
        self.lib = lib
        self.ptr = c.c_void_p()
        counts = (c.c_uint64 * 3)()
        weakref.finalize(self, lib.cp_v1_fft_free, self.ptr)
        _check(lib.cp_v1_fft_plan(0 if real else 1, *shape, c.byref(self.ptr), counts))
        self.counts = tuple(counts)


class _FftPlan:
    def __init__(self, lib, shape, real):
        if not isinstance(real, bool):
            raise TypeError("real must be a Boolean")
        shape = _shape(shape)
        w = shape[-1]
        self._spatial = (shape, np.float32 if real else np.complex64)
        self._spectral = ((*shape[:-1], w // 2 + 1 if real else w), np.complex64)
        self._real = real
        self._owner = _FftOwner(lib, _trailing_shape(shape), real)

    def close(self):
        """Release the plan after any already-started calls return."""
        self._owner = None

    def _active(self):
        owner = self._owner
        if owner is None:
            raise RuntimeError("Closed FFT plan")
        return owner

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, *exc):
        self.close()

    def workspace_len(self, inverse=False, *, consume=False):
        """Return the number of float32 scratch elements required for the selected Fourier transform.

        Parameters
        ----------
        inverse : bool
            True selects normalized inverse execution.
        consume : bool
            True allows the real inverse to overwrite its packed input.

        Returns
        -------
        int
            Number of float32 elements for one execution.
        """
        if consume and not (inverse and self._real):
            raise ValueError("Only real inverse accepts consume")
        return self._active().counts[2 if consume else int(bool(inverse))]

    def _execute(self, op, src, out, work):
        owner = self._active()
        if op == 2 and not self._real:
            raise ValueError("Only real inverse accepts consume")
        shape, dtype = self._spectral if op else self._spatial
        if not _dense(src, dtype) or src.shape != shape or (op == 2 and not src.flags.writeable):
            raise ValueError("Invalid FFT input")
        _destination(out, *(self._spatial if op else self._spectral))
        tmp = _workspace(src, work, owner.counts[op], dtype=np.float32)
        _check(
            owner.lib.cp_v1_fft_execute(
                owner.ptr,
                op,
                src.ctypes.data,
                src.nbytes // 4,
                out.ctypes.data,
                out.nbytes // 4,
                tmp.ctypes.data,
                tmp.size,
            )
        )
        return out

    def _in_place(self, inverse, data, work):
        owner = self._active()
        if self._real:
            raise ValueError("In-place FFT requires a complex plan")
        _destination(data, *self._spectral)
        tmp = _workspace(data, work, owner.counts[inverse], dtype=np.float32)
        _check(
            owner.lib.cp_v1_fft_execute(
                owner.ptr,
                6 if inverse else 5,
                None,
                0,
                data.ctypes.data,
                data.nbytes // 4,
                tmp.ctypes.data,
                tmp.size,
            )
        )
        return data

    def forward_in_place(self, data, work=None):
        """Overwrite an exclusive complex volume with its full spectrum.

        Parameters
        ----------
        data : ndarray
            Writable complex64 array of the planned shape. The transform replaces its
            contents.
        work : ndarray
            Flat writable float32 storage of workspace_len(...) elements for this
            direction. Omit for automatic allocation.

        Returns
        -------
        ndarray
            The transformed input array.
        """
        return self._in_place(False, data, work)

    def inverse_in_place(self, data, work=None):
        """Overwrite an exclusive full complex spectrum with its normalized inverse.

        Parameters
        ----------
        data : ndarray
            Writable complex64 array of the planned shape. The transform replaces its
            contents.
        work : ndarray
            Flat writable float32 storage of workspace_len(...) elements for this
            direction. Omit for automatic allocation.

        Returns
        -------
        ndarray
            The transformed input array.
        """
        return self._in_place(True, data, work)

    def forward_into(self, src, out, work=None):
        """Write the unscaled spectrum and preserve src.

        Parameters
        ----------
        src : ndarray
            Input spatial array in float32 for real plans or complex64 for complex
            plans.
        out : ndarray
            Writable unshifted complex64 spectrum, packed along X for real plans.
        work : ndarray
            Flat writable float32 storage of workspace_len(...) elements for this
            direction. Omit for automatic allocation.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return self._execute(0, src, out, work)

    def inverse_into(self, src, out, work=None):
        """Write the normalized inverse and preserve the spectrum.

        Parameters
        ----------
        src : ndarray
            Input unshifted complex64 spectrum, packed along X for real plans.
        out : ndarray
            Writable spatial array in float32 for real plans or complex64 for complex
            plans.
        work : ndarray
            Flat writable float32 storage of workspace_len(...) elements for this
            direction. Omit for automatic allocation.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return self._execute(1, src, out, work)

    def inverse_consume(self, src, out, work=None):
        """Write the normalized real inverse using src as writable workspace.

        Parameters
        ----------
        src : ndarray
            Writable unshifted complex64 spectrum, packed along X for real plans.
        out : ndarray
            Writable spatial array in float32 for real plans or complex64 for complex
            plans.
        work : ndarray
            Flat writable float32 storage of workspace_len(...) elements for this
            direction. Omit for automatic allocation.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return self._execute(2, src, out, work)


def fft_plan(lib, shape, *, real=True):
    """Plan a real or complex transform over a complete YX or ZYX array."""
    return _FftPlan(lib, shape, real)


def _symmetric(lib, op, a, out, count, *args):
    if type(a) is np.ndarray and a.ndim == 4:
        a = tuple(a)
    if type(a) not in (tuple, list) or len(a) != 6 or not _volume(a[0], np.float32):
        raise ValueError("Expected six Float32 ZYX components")
    # Keep strong references to individual arrays through the GIL-free call.
    parts = tuple(a)
    shape = parts[0].shape
    if any(not _dense(v, np.float32) or v.shape != shape for v in parts):
        raise ValueError("Expected matching Float32 ZYX components")
    dst = _components(out, (count,), shape, np.float32)
    inputs = (c.c_void_p * 6)(*(v.ctypes.data for v in parts))
    outputs = (c.c_void_p * count)(*(v.ctypes.data for v in dst))
    _check(getattr(lib, "cp_v1_symmetric_" + op + "3_f32")(inputs, outputs, parts[0].size, *args))
    return out


def symmetric_eigenvalues3_into(lib, a, out):
    return _symmetric(lib, "eigenvalues", a, out, 3)


def symmetric_eigenvector3_into(lib, a, index, out):
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < 3:
        raise ValueError("Expected eigenvector index 0, 1 or 2")
    return _symmetric(lib, "eigenvector", a, out, 3, int(index))


def symmetric_eigensystem3_into(lib, a, out):
    return _symmetric(lib, "eigensystem", a, out, 12)


class _Op:
    RESIZE = 1
    MINIMUM = 2
    MAXIMUM = 3
    MEDIAN = 4
    GAUSSIAN = 5
    THRESHOLD = 6
    LABEL = 7
    CROP = 8
    AFFINE = 9
    CONVOLVE = 10
    CORRELATE = 11
    DERIVATIVE = 12
    SOBEL = 13
    GRADIENT = 14
    HESSIAN = 15
    LAPLACIAN = 16
    TENSOR = 17
    DISTANCE = 18
    EDIT = 19
    TENSOR_LENGTH = 20
    CONVOLVE_AXIS = 21
    ANALYSIS = 22
    GAUSSIAN_PARTIAL = 23
    MEDIAN_PROPAGATE = 24
    SOBEL2 = 25
    GRADIENT2 = 26
    HESSIAN2 = 27
    LAPLACIAN2 = 28
    TENSOR2 = 29
    TENSOR_LENGTH2 = 30
    DISTANCE2 = 31
    EDIT2 = 32
    STATIONARY2 = 33
    HESSIAN_AT2 = 34
    FAST2 = 35
    SCALE2 = 36
    FAST3 = 37
    SCALE3 = 38
    MAGNITUDE2 = 39
    SQUARED2 = 40
    DOT2 = 41
    PROJECT2 = 42
    HARRIS2 = 43
    FORSTNER2 = 44
    BOX = 45
    EDT2 = 46
    EDT3 = 47
    BOX2 = 48
    AFFINE2 = 49
    DISK = 50


# Private cp_region layout. Slab lengths count typed samples. All other
# lengths count bytes. The header and pins exist only for the native call.
class _Buffer(c.Structure):
    _fields_ = [("data", c.c_void_p), ("bytes", c.c_uint64)]


class _Slab(c.Structure):
    _fields_ = [("data", c.c_void_p), ("length", c.c_uint64), ("z", c.c_uint64)]


class _Region(c.Structure):
    u = c.c_uint64
    _fields_ = [
        ("shape", u * 3), ("kind", u), ("op", u), ("src", _Buffer),
        ("owners", c.POINTER(_Slab)), ("count", u), ("metadata", _Buffer),
        ("output", u * 3), ("z", u), ("dst", _Buffer * 6), ("work", _Buffer * 3),
        ("weights", _Buffer), ("arg", u * 3), ("real", c.c_double * 12),
    ]


_REGION_KIND = {np.dtype(t): i for i, t in enumerate(
    ("u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8", "u8", "i8", "?"), 1
)}


def _uint(n, bits=64):
    if (isinstance(n, bool) or not isinstance(n, (int, np.integer))
            or not 0 <= int(n) < 1 << bits):
        raise ValueError(f"Expected an unsigned {bits}-bit integer")
    return int(n)


def _buffer(a):
    return _Buffer(a.ctypes.data, a.nbytes)


def _region_result(lib, call):
    result = lib.cp_v1_region(c.byref(call))
    if result < 0:
        _check(-result)
    return result


def _tensor_args(sigma, rho):
    for scale in (sigma, rho):
        if not isinstance(scale, (tuple, list)) or len(scale) != 2:
            raise ValueError("Expected (sigma, radius) for each smoothing stage")
    return (_uint(sigma[1]), _uint(rho[1])), (float(sigma[0]), float(rho[0]))


def _rows(shape):
    return (shape[0], 1, shape[1]) if len(shape) == 2 else shape


def tensor_length(lib, shape, z, depth, sigma, rho):
    shape = _shape(shape)
    op = _Op.TENSOR_LENGTH2 if len(shape) == 2 else _Op.TENSOR_LENGTH
    shape = _rows(shape)
    args, real = _tensor_args(sigma, rho)
    call = _Region(shape=shape, kind=7, op=op, output=(_uint(depth), *shape[1:]), z=_uint(z))
    call.arg[:2], call.real[:2] = args, real
    return _region_result(lib, call)


def distance_lengths(lib, shape, depth, radius):
    triple = (c.c_uint64 * 3)()
    _check(lib.cp_v1_distance_scratch(*_rows(_shape(shape)), _uint(depth, 32),
                                      _uint(radius, 32), triple))
    return triple[0], triple[1] // 8


def _region(lib, src, op, z, out, *, output=None, arg=(), real=(), weights=None,
            work=(), components=1, threshold=None):
    """Check all current array metadata, then lend addresses for one call."""
    window = isinstance(src, _Window)
    if window:
        owners, first, shape = src._owners, src._first, _shape(src.shape)
    else:
        if type(src) is not np.ndarray:
            raise ValueError("Expected a YX or ZYX array")
        owners, first, shape = (src,), 0, src.shape
    rank = len(shape)
    if rank not in (2, 3):
        raise ValueError("Expected YX or ZYX input")
    if (op in (_Op.GRADIENT2, _Op.HESSIAN2, _Op.SOBEL2) and rank != 2
            or op in (_Op.GRADIENT, _Op.HESSIAN, _Op.SOBEL) and rank != 3):
        raise ValueError("Incorrect spatial rank")
    planar = {_Op.AFFINE: _Op.AFFINE2, _Op.BOX: _Op.BOX2, _Op.LAPLACIAN: _Op.LAPLACIAN2, _Op.TENSOR: _Op.TENSOR2,
              _Op.DISTANCE: _Op.DISTANCE2, _Op.EDIT: _Op.EDIT2}
    rows = rank == 2 and (window or op in planar or op in (_Op.GRADIENT2, _Op.HESSIAN2, _Op.SOBEL2))
    if rank == 2 and op in (_Op.TENSOR, _Op.HESSIAN2):
        components = 3
    if rank == 2 and window and op not in (_Op.LAPLACIAN, _Op.TENSOR, _Op.DISTANCE, _Op.EDIT, _Op.GRADIENT2, _Op.HESSIAN2, _Op.SOBEL2,
            _Op.LABEL, _Op.THRESHOLD, _Op.RESIZE, _Op.CROP):
        raise ValueError("Operation requires a complete YX image")
    layout = _rows if rows else _trailing_shape
    sample = owners[0]
    dtype = sample.dtype
    kind = _REGION_KIND.get(dtype)
    if dtype == np.bool_ and op in (_Op.THRESHOLD, _Op.LABEL, _Op.DISTANCE):
        kind = 1
    if not kind or (op in (_Op.AFFINE, _Op.DERIVATIVE, _Op.SOBEL, _Op.GRADIENT, _Op.HESSIAN, _Op.LAPLACIAN, _Op.TENSOR, _Op.GRADIENT2, _Op.HESSIAN2, _Op.SOBEL2) and kind != 7) or (
        op in (_Op.DISTANCE, _Op.EDIT) and kind != 1
    ):
        raise ValueError("Unsupported dtype for region operation")
    code = planar.get(op, op) if rank == 2 else op
    call = _Region(shape=layout(shape), kind=kind, op=code, z=_uint(z))
    if window:
        table = (_Slab * len(owners))()
        call.owners, call.count = table, len(owners)
        length = lib.cp_v1_region_bytes(len(owners))
        if length:
            metadata = (c.c_uint64 * ((length + 7) // 8))()
            call.metadata = _Buffer(c.addressof(metadata), length)
    for i, a in enumerate(owners):
        if not _dense(a, dtype) or not a.size or a.shape[1:] != shape[1:]:
            raise ValueError("Expected contiguous owners with matching trailing dimensions and dtype")
        if window:
            table[i] = _Slab(a.ctypes.data, a.size, _uint(first))
            first += a.shape[0]
        else:
            call.src = _buffer(a)
    outputs = (out,) if components == 1 else tuple(out)
    if len(outputs) != components:
        raise ValueError("Incorrect number of output components")
    result = dtype
    if op == _Op.THRESHOLD:
        result = np.bool_
        storage, level = _threshold_level(dtype, threshold)
        value = storage.type(level)
        arg = (int.from_bytes(value.tobytes(), "little"), 0)
    elif op == _Op.LABEL:
        result = np.int32 if math.prod(shape) < 2**31 - 2 else np.intp
        arg = (*arg, np.dtype(result).itemsize * 8)
    elif op == _Op.DISTANCE:
        result = np.float32
    if type(outputs[0]) is not np.ndarray or outputs[0].ndim != rank:
        raise ValueError("Expected a destination of matching rank")
    dims = outputs[0].shape
    if op in (_Op.CROP, _Op.AFFINE):
        output = (_uint(z + dims[0]), *dims[1:])
    domain = shape if output is None else _shape(output, (rank,))
    call.output[:] = layout(domain)
    if (dims[1:] != domain[1:] or (not window and dims != domain)
            or (op in (_Op.LABEL, _Op.EDIT) and dims != shape)):
        raise ValueError("Invalid output extent")
    for i, a in enumerate(outputs):
        _destination(a, dims, result)
        if a.ndim != rank or not a.size:
            raise ValueError("Expected nonempty destination of matching rank")
        call.dst[i] = _buffer(a)
    if weights is not None:
        if not _dense(weights, np.float64 if kind == 8 else np.float32) or weights.ndim != (1 if op == _Op.CONVOLVE_AXIS else rank):
            raise ValueError("Expected contiguous weights of the matching rank and precision")
        call.weights = _buffer(weights)
        if op != _Op.CONVOLVE_AXIS:
            arg = _trailing_shape(weights.shape)
    for i, a in enumerate(work):
        if a is not None:
            required = {
                _Op.LABEL: (np.uint32 if result == np.int32 else np.uint64,),
                _Op.DISTANCE: (np.float64, np.float64),
                _Op.EDIT: (np.uint32, np.uint32, np.uint64),
            }.get(op, (dtype,))[i]
            if not _dense(a, required) or a.ndim != 1 or not a.flags.writeable:
                raise ValueError("Expected writable flat scratch of the required dtype")
            call.work[i] = _buffer(a)
    if op in (_Op.DERIVATIVE, _Op.CONVOLVE_AXIS):
        arg = (rank - 1 - _uint(arg[0]), *arg[1:])
    if rank == 2 and op == _Op.CROP:
        arg = (arg[0], 0, arg[1]) if rows else (0, *arg)
    call.arg[:len(arg)] = tuple(_uint(a) for a in arg)
    call.real[:len(real)] = real
    count = _region_result(lib, call)
    return count if op == _Op.LABEL else out


def _affine_args(rows, background, rank=3):
    rows = tuple(tuple(row) for row in rows)
    if rank == 2:
        if len(rows) != 2 or any(len(row) != 3 for row in rows):
            raise ValueError("Expected two XY rows of three coefficients")
    elif len(rows) != 3 or any(len(row) != 4 for row in rows):
        raise ValueError("Expected three XYZ rows of four coefficients")
    bits = int.from_bytes(np.float32(background).tobytes(), "little")
    return (bits,), tuple(float(x) for row in rows for x in row)


def _offset(offset, rank=3):
    values = _integers(offset)
    if len(values) != rank:
        raise ValueError("Expected one offset per axis")
    return values


def _xy_rule(boundary):
    if boundary == "replicate":
        boundary = "nearest"
    return (("zero", "nearest", "reflect", "mirror", "periodic", "constant").index(boundary),)


class _Window:
    """Borrow consecutive YX strips or ZYX slabs with global Y or Z indices."""
    __slots__ = ("_lib", "_owners", "_first", "shape")

    def __init__(self, lib, shape, slabs, first_z):
        self._lib = lib
        self.shape = _shape(shape)
        self._first = _uint(first_z)
        if not isinstance(slabs, (tuple, list)) or not slabs:
            raise ValueError("Expected a nonempty sequence of YX strips or ZYX slabs")
        self._owners = tuple(slabs)
        if any(type(a) is not np.ndarray for a in self._owners):
            raise ValueError("Expected NumPy owners")

    def _stationary_support(self, z):
        depth, h, w = _shape(self.shape, (3,))
        z = _uint(z)
        if not 1 <= z <= depth - 3:
            raise ValueError("Expected a supported cell layer")
        first = self._first
        planes = []
        dtype = self._owners[0].dtype
        for slab in self._owners:
            if (not _volume(slab, dtype) or slab.shape[1:] != (h, w)
                    or first + slab.shape[0] > depth):
                raise ValueError("Invalid slab in stationary point window")
            lo = max(0, z - 1 - first)
            hi = min(slab.shape[0], z + 3 - first)
            planes.extend(slab[j] for j in range(lo, hi))
            first += slab.shape[0]
        if len(planes) != 4:
            raise ValueError("Missing stationary point halo")
        return planes, (depth, z)

    def extrema_into(self, z, out, first_cell=0):
        """Locate stationary points between planes z and z+1 using four borrowed planes.

        Parameters
        ----------
        z : int
            Global lower cell plane. The window must cover z−1 through z+2.
        out : ndarray
            Writable vector of at least six critical_point_dtype() records.
        first_cell : int
            Zero initially, then the continuation on this same layer.

        Returns
        -------
        tuple
            Number written and next cell, or None in the second slot when done.
        """
        planes, layer = self._stationary_support(z)
        return stationary(self._lib, planes, out, first_cell, layer=layer)

    def hessian_at(self, point):
        """Interpolate a Hessian using the same four planes as window.extrema_into.

        Parameters
        ----------
        point : sequence
            Global XYZ position. The owning cell starts at floor(Z), capped at depth−3.

        Returns
        -------
        ndarray
            Six float64 values in XX, XY, XZ, YY, YZ, ZZ order.
        """
        if len(point) != 3 or not math.isfinite(point[2]):
            raise ValueError("Expected finite XYZ coordinates")
        planes, layer = self._stationary_support(min(math.floor(point[2]), self.shape[0] - 3))
        return stationary(self._lib, planes, None, 0, layer=layer, point=point)

    def resize_into(self, output_shape, z, out, *, mode="linear"):
        """Resize using the logical output shape and first destination row or plane.

        Parameters
        ----------
        output_shape : tuple of int
            Full target YX or ZYX shape, including rows or planes outside this call.
        z : int
            First global row (YX) or plane (ZYX). The leading output extent sets the interval.
        out : ndarray
            Writable YX or ZYX result in the source dtype. Its shape selects the output
            extent.
        mode : str
            Choose "linear" or "nearest". Boolean images require nearest.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        if mode not in ("nearest", "linear"):
            raise ValueError("Expected nearest or linear")
        return _region(self._lib, self, _Op.RESIZE, z, out, output=output_shape, arg=(int(mode == "linear"),))

    def minimum_into(self, z, out):
        """Find each local minimum in the requested planes using a radius of one, reflected image edges and total floating-point order.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        out : ndarray
            Writable ZYX result in the source dtype. Its shape selects the output
            extent.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.MINIMUM, z, out)

    def maximum_into(self, z, out):
        """Find each local maximum in the requested planes using a radius of one, reflected image edges and total floating-point order.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        out : ndarray
            Writable ZYX result in the source dtype. Its shape selects the output
            extent.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.MAXIMUM, z, out)

    def median_into(self, z, radius, out, *, boundary="zero", cval=0, scratch=None):
        """Filter the requested planes by the neighborhood median, skipping axes of length one in the full volume and using total floating-point order.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        radius : int
            Nonnegative half width. Singleton axes contribute a single vote.
        out : ndarray
            Writable ZYX result in the source dtype. Its shape selects the output
            extent.
        boundary : str
            Use zero, reflect, mirror, nearest, periodic or constant. Periodic support across Z requires full depth.
        scratch : ndarray
            Flat array in the source dtype with at least (2*radius + 1)**k elements.
            Count k nonsingleton axes of the global shape. Omit to allocate.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        if type(boundary) is not str or boundary not in _MEDIAN_BOUNDARIES:
            raise ValueError("Invalid median boundary")
        r = _uint(radius, 32)
        src = self._owners[0]
        scratch = _workspace(src, scratch, (2*r + 1)**sum(n > 1 for n in self.shape))
        return _region(self._lib, self, _Op.MEDIAN, z, out, arg=(r, _MEDIAN_BOUNDARIES.index(boundary), _median_fill(boundary, cval, self._owners[0].dtype)), work=(scratch,))

    def gaussian_zyx_into(self, z, sigma, out, *, radius=None, scratch=None, boundary="zero", cval=0):
        """Smooth the requested planes along Z, Y and X, preserving the input dtype and using zero outside the image by default.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        sigma : float or tuple
            Scales in sample units. Zero skips the corresponding pass.
        out : ndarray
            Writable ZYX slab with the source dtype and full XY dimensions. Its depth
            selects how many consecutive planes to write.
        radius : int or tuple
            Half widths, defaulting to floor(4*sigma + 0.5).
        boundary : str
            Physical edge rule. Periodic support across Z requires full depth.
        scratch : ndarray
            Flat source-dtype workspace, one XY plane per active axis after the first.
            Omit to allocate.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        _, values, _, radii, _ = _gaussian_parameters(3, sigma, None, radius, 0)
        arg = (2**64 - 1,) * 3 if radii is None else tuple(radii)
        planes = max(0, sum(s > 0 for s in values) - 1)
        work = _workspace(self._owners[0], scratch, planes * math.prod(self.shape[1:]))
        return _region(self._lib, self, _Op.GAUSSIAN, z, out, arg=arg, real=(*values, *_boundary(boundary, cval)), work=(work,))

    def threshold_into(self, z, level, out):
        """Mark each sample in the requested planes as true when it exceeds the threshold.

        Parameters
        ----------
        z : int
            First global row (YX) or plane (ZYX). The leading output extent sets the interval.
        level : scalar
            Strict threshold in the source range. Use an integer for integer data.
            Equality produces false.
        out : ndarray
            Writable bool array for the requested interval.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.THRESHOLD, z, out, threshold=level)

    def label_into(self, connectivity, labels, parents):
        """Label the complete domain and return the component count.

        Parameters
        ----------
        connectivity : int
            Use 1 or 2 for four or eight neighbors in YX. In ZYX use 1, 2 or 3
            for 6, 18 or 26 neighbors.
        labels : ndarray
            Complete int32 domain, or intp at 2**31 - 2 samples and above. Background is
            zero.
        parents : ndarray
            Flat unsigned scratch matching the label width, sized with
            label_workspace_len.

        Returns
        -------
        int
            Number of foreground components. Label zero is background.
        """
        label_workspace_len(self.shape, connectivity)
        return _region(self._lib, self, _Op.LABEL, 0, labels, arg=(connectivity,), work=(parents,))

    def correlate_into(self, z, weights, out, *, boundary="zero", cval=0):
        """Apply the same stored-order weights and arithmetic as correlate_into.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        weights : ndarray
            Odd ZYX coefficient array in sampling order. The middle entry multiplies the
            center. Use float64 for float64 input and float32 otherwise.
        out : ndarray
            Writable ZYX result in the source dtype. Its shape selects the output
            extent.
        boundary : str, optional
            Choose zero (default), constant, reflect, mirror, nearest or periodic.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.CORRELATE, z, out, weights=weights, real=_kernel_edge(boundary, cval))

    def crop_into(self, z, offset, out):
        """Copy a box from a YX or ZYX offset into out.

        Parameters
        ----------
        z : int
            First global row (YX) or plane (ZYX). The leading output extent sets the interval.
        offset : tuple of int
            Nonnegative YX or ZYX coordinates of the crop origin in the source.
        out : ndarray
            Writable YX or ZYX result in the source dtype. Its shape selects the output
            extent.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.CROP, z, out, arg=_offset(offset, len(self.shape)))

    def affine_into(self, z, rows, background, out):
        """Sample Float32 with three inverse XYZ rows and constant background.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        rows : array-like
            Three rows of four coefficients mapping output XYZ to input XYZ, including
            translation.
        background : float
            Constant intensity used for points outside the sampling domain.
        out : ndarray
            Writable float32 volume. Its shape defines the output extent.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        args, real = _affine_args(rows, background)
        return _region(self._lib, self, _Op.AFFINE, z, out, arg=args, real=real)

    def convolve_into(self, z, weights, out, *, boundary="zero", cval=0):
        """Convolve with a centered 3D kernel and a selectable exterior.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        weights : ndarray
            Odd ZYX kernel. A weight at offset d multiplies the sample at p − d.
            Use float64 for float64 input and float32 otherwise.
        out : ndarray
            Writable ZYX result in the source dtype. Its shape selects the output
            extent.
        boundary : str, optional
            Choose zero (default), constant, reflect, mirror, nearest or periodic.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.CONVOLVE, z, out, weights=weights, real=_kernel_edge(boundary, cval))

    def derivative_into(self, z, axis, order, out):
        """Estimate a first through sixth partial derivative along Z, Y or X, using zero outside the volume.

        A rising unit ramp has first derivative +1 in the interior.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        axis : int
            Spatial axis, 0 for Z, 1 for Y or 2 for X.
        order : int
            Difference order, from 1 through 6.
        out : ndarray
            Writable ZYX result in the source dtype. Its shape selects the output
            extent.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.DERIVATIVE, z, out, arg=(axis, order))

    def sobel2_into(self, y, out):
        """Measure normalized Sobel magnitude on a plane with zero exterior.

        Parameters
        ----------
        y : int
            First output row in the complete image.
        out : ndarray
            Writable Float32 YX image.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.SOBEL2, y, out)

    def gradient2_into(self, y, out, *, boundary="zero", cval=0):
        """Compute centered first differences along X and Y.

        Parameters
        ----------
        y : int
            First output row in the complete image.
        out : tuple
            Disjoint Float32 destinations in X, Y order.
        boundary : str
            Physical extension rule. The default uses zero.
        cval : float
            Exterior sample for constant extension.

        Returns
        -------
        tuple
            The supplied destination.
        """
        return _region(self._lib, self, _Op.GRADIENT2, y, out, arg=_xy_rule(boundary), real=(cval,), components=2)

    def hessian2_into(self, y, out, *, boundary="zero", cval=0):
        """Compute centered second differences on an XY image.

        Parameters
        ----------
        y : int
            First output row in the complete image.
        out : tuple
            Disjoint Float32 destinations in XX, XY, YY order.
        boundary : str
            Physical extension rule. The default uses zero.
        cval : float
            Exterior sample for constant extension.

        Returns
        -------
        tuple
            The supplied destination.
        """
        return _region(self._lib, self, _Op.HESSIAN2, y, out, arg=_xy_rule(boundary), real=(cval,), components=3)

    def sobel3_into(self, z, out):
        """Measure edge strength with the 3D Sobel gradient using normalized smoothing weights and zero outside the volume.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        out : ndarray
            Writable ZYX result in the source dtype. Its shape selects the output
            extent.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.SOBEL, z, out)

    def gradient3_into(self, z, out, *, boundary="zero", cval=0):
        """Estimate how quickly intensity changes along X, Y and Z at each voxel.

        Each component uses (next - previous) / 2. A unit ramp along X
        gives an interior X component of +1.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        out : sequence of ndarray
            Three writable float32 fields in XYZ order.
        boundary : str
            Choose zero, constant, reflect, mirror, nearest or periodic for XY. The Z exterior remains zero.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        array or sequence
            The supplied component destinations.
        """
        return _region(self._lib, self, _Op.GRADIENT, z, out, arg=_xy_rule(boundary), real=(cval,), components=3)

    def hessian3_into(self, z, out, *, boundary="zero", cval=0):
        """Compute the symmetric matrix of second intensity derivatives at each voxel.

        XX, YY and ZZ measure curvature along each axis. XY, XZ and YZ
        measure how the slope along one axis changes along another.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        out : sequence of ndarray
            Six writable float32 fields in XX, XY, XZ, YY, YZ, ZZ order.
        boundary : str
            Choose zero, constant, reflect, mirror, nearest or periodic for XY. The Z exterior remains zero.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        array or sequence
            The supplied component destinations.
        """
        return _region(self._lib, self, _Op.HESSIAN, z, out, arg=_xy_rule(boundary), real=(cval,), components=6)

    def laplacian_into(self, z, out, *, boundary="zero", cval=0):
        """Compute the Laplacian by summing the three axial second derivatives. The boundary rule applies to XY.

        Parameters
        ----------
        z : int
            First global row (YX) or plane (ZYX). The leading output extent sets the interval.
        out : ndarray
            Writable YX or ZYX result in the source dtype. Its shape selects the output
            extent.
        boundary : str
            Choose zero, constant, reflect, mirror, nearest or periodic for XY. The Z exterior remains zero.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.LAPLACIAN, z, out, arg=_xy_rule(boundary), real=(cval,))

    def structure_tensor_into(self, z, sigma, rho, scratch, out):
        """Describe local image orientation using the six independent components of the structure tensor.

        Parameters
        ----------
        z : int
            First global row (YX) or plane (ZYX). The leading output extent sets the interval.
        sigma : tuple
            Initial Gaussian (standard deviation in pixels, integer radius).
        rho : tuple
            Integration Gaussian (standard deviation in pixels, integer radius).
        scratch : ndarray
            Flat writable float32 storage sized by structure_tensor_workspace_len for
            this interval.
        out : sequence of ndarray
            Writable float32 fields in XX, XY, YY order for YX or
            XX, XY, XZ, YY, YZ, ZZ order for volumes.

        Returns
        -------
        array or sequence
            The supplied component destinations.
        """
        args, real = _tensor_args(sigma, rho)
        return _region(self._lib, self, _Op.TENSOR, z, out, arg=args, real=real, work=(scratch,), components=6)

    def signed_distance_into(self, z, radius, field, line, out):
        """Measure distance to the opposite mask class within a band around the boundary, with negative values inside the foreground.

        Parameters
        ----------
        z : int
            First global row (YX) or plane (ZYX). The leading output extent sets the interval.
        radius : int
            Positive distance band radius in samples.
        field : ndarray
            Flat float64 buffer of the first length from signed_distance_workspace.
        line : ndarray
            Separate flat float64 buffer of the second length from
            signed_distance_workspace.
        out : ndarray
            Signed float32 distances in pixels. Foreground is negative and background
            is positive. Distances at or beyond the band radius are NaN.

        Returns
        -------
        ndarray
            The supplied destination.

        Notes
        -----
        Distances at or beyond the band radius are NaN. Only physical Z ends add implicit background.
        """
        return _region(self._lib, self, _Op.DISTANCE, z, out, arg=(_uint(radius, 32),), work=(field, line))

    def edit_into(self, limit, labels, parents, sizes, out, *, fill=0):
        """Clear small components or fill enclosed holes with a nonzero fill byte.

        Parameters
        ----------
        limit : int
            Inclusive maximum component size in voxels. Components use face
            connectivity.
        labels : ndarray
            Flat uint32 scratch, one label per voxel of the full domain.
        parents : ndarray
            Flat uint32 parent table sized by label_workspace_len.
        sizes : ndarray
            Flat uint64 counts with space for each parent entry, including background.
        out : ndarray
            Writable YX or ZYX result in the source dtype. Its shape selects the output
            extent.
        fill : int
            Zero removes foreground objects. Values 1 to 255 fill eligible background.
            The border closes YX holes. ZYX regions touching a face stay open.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.EDIT, 0, out, arg=(_uint(limit, 32), _uint(fill, 8)), work=(labels, parents, sizes))

    def convolve_axis_into(self, z, axis, taps, out, *, boundary="zero", cval=0):
        """Convolve along ZYX axis 0–2 with a selectable exterior.

        Parameters
        ----------
        z : int
            First global output plane. The destination depth determines the interval.
        axis : int
            Spatial axis, 0 for Z, 1 for Y or 2 for X.
        taps : ndarray
            Odd kernel reversed about its center for convolution. Use float64 for
            float64 input and float32 otherwise.
        out : ndarray
            Writable ZYX result in the source dtype. Its shape selects the output
            extent.
        boundary : str, optional
            Choose zero (default), constant, reflect, mirror, nearest or periodic.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _region(self._lib, self, _Op.CONVOLVE_AXIS, z, out, arg=(axis,), weights=taps, real=_kernel_edge(boundary, cval))


_CRITICAL = np.dtype([("position", "f8", 3), ("eigenvalues", "f8", 3),
                      ("kind", "u8")], align=True)


def _progress(progress):
    return progress[0], None if progress[1] == (1 << 64) - 1 else progress[1]


def stationary(lib, src, out, first, *, layer=None, point=None):
    if layer is None:
        _kind(src, masks=False)
        if src.ndim == 2:
            if not _dense(src, src.dtype) or not src.size:
                raise ValueError("Expected a contiguous plane")
            shape = _rows(src.shape)
            call = _Region(shape=shape, output=shape, kind=_REGION_KIND[src.dtype], src=_buffer(src))
            if point is not None:
                if len(point) != 2:
                    raise ValueError("Expected XY coordinates")
                result = np.empty(3, 'f8')
                call.op = _Op.HESSIAN_AT2
                call.real[:2] = point
                call.dst[0] = _buffer(result)
                _region_result(lib, call)
                return result
            if not _dense(out, _CRITICAL2) or out.ndim != 1 or not out.flags.writeable:
                raise ValueError("Expected writable planar critical point records")
            call.op = _Op.STATIONARY2
            return _batch(lib, call, first, out)
        if not _volume(src, src.dtype):
            raise ValueError("Expected a dense ZYX volume")
        arrays = (src,)
        shape = src.shape
        start = 0
    else:
        depth, z = layer
        arrays = src
        _kind(arrays[0], masks=False)
        shape = (depth, *arrays[0].shape)
        start = z - 1
    table = (_Slab * len(arrays))(*(
        _Slab(a.ctypes.data, a.size, start + i) for i, a in enumerate(arrays)
    ))
    progress = (c.c_uint64 * 2)()
    xyz = None
    if point is None:
        if not _dense(out, _CRITICAL) or out.ndim != 1 or not out.flags.writeable:
            raise ValueError("Expected a writable vector of critical point records")
    else:
        if len(point) != 3:
            raise ValueError("Expected XYZ coordinates")
        xyz = (c.c_double * 3)(*point)
        out = np.empty(6, dtype=np.float64)
    _check(lib.cp_v1_stationary(_REGION_KIND[arrays[0].dtype], *shape, table,
                                len(arrays), _uint(first), xyz, out.ctypes.data,
                                out.size, progress))
    return _progress(progress) if point is None else out


def _geometry_array(a, tail, *, write=False):
    if (not _dense(a, np.float64) or a.ndim != len(tail) + 1
            or a.shape[1:] != tail or (write and not a.flags.writeable)):
        raise ValueError(f"Expected contiguous float64 (N, {tail}) geometry")


def intersections(lib, mode, a, b, out, first):
    left, right, result = (((2, 2), (2, 2), (2,)),
                           ((2, 3), (3, 3), (3,)),
                           ((3, 3), (3, 3), (2, 3)))[mode - 1]
    _geometry_array(a, left)
    _geometry_array(b, right)
    _geometry_array(out, result, write=True)
    progress = (c.c_uint64 * 2)()
    _check(lib.cp_v1_intersections(mode, a.ctypes.data, len(a), b.ctypes.data,
                                   len(b), _uint(first), out.ctypes.data, len(out), progress))
    return _progress(progress)


def _spacing(spacing, dim):
    try:
        values = tuple(float(v) for v in spacing)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Expected finite positive sample spacing") from exc
    if len(values) != dim:
        raise ValueError(f"Expected {dim} Cartesian sample sizes")
    return values if dim == 3 else (*values, 1.)


def measure_geometry(lib, items, spacing, *, faces):
    vertices = 3 if faces else 2
    if (not _dense(items, np.float64) or items.ndim not in (2, 3)
            or items.shape[-2] != vertices or not vertices <= items.shape[-1] <= 3):
        raise ValueError("Expected contiguous Float64 segments or triangles")
    dim = items.shape[-1]
    count = 1 if items.ndim == 2 else len(items)
    result = c.c_double()
    args = (items.ctypes.data, count, *_spacing(spacing, dim), c.byref(result))
    if faces:
        _check(lib.cp_v1_surface_area(*args))
    else:
        _check(lib.cp_v1_length(dim, *args))
    return result.value


def volume(lib, mask, spacing):
    packed = type(mask) is PackedMask
    data = _words(mask) if packed else mask
    if (not packed and not (_volume(data, np.uint8) or _volume(data, np.bool_))) or data.ndim != 3:
        raise ValueError("Expected a ZYX Boolean, UInt8 or packed mask")
    result = c.c_double()
    _check(lib.cp_v1_binary_volume(packed, data.ctypes.data, data.size, *mask.shape,
                                   *_spacing(spacing, 3), c.byref(result)))
    return result.value


def _drawing_items(a, dim, writable=False):
    if type(a) is not np.ndarray or (writable and not a.flags.writeable):
        raise ValueError("Expected a writable array for sorting or a readable array for drawing")
    if dim == 3 and a.ndim == 1 and _dense(a, _CRITICAL):
        return 0, len(a)
    if _dense(a, np.float64):
        if a.shape == (dim,):
            return 1, 1
        if a.ndim == 2 and a.shape[1] == dim:
            return 1, len(a)
        if a.ndim == 3 and a.shape[2] == dim and 2 <= a.shape[1] <= dim:
            return a.shape[1], len(a)
    raise ValueError("Expected matching contiguous Float64 points, segments or XYZ triangles")


def draw_into(lib, primitives, value, out, origin):
    _kind(out, types=_SELECT_TYPES)
    if (out.ndim not in (2, 3) or not _dense(out, out.dtype)
            or not out.flags.writeable or not np.isscalar(value)):
        raise ValueError("Expected a scalar and a writable contiguous YX or ZYX image")
    vertices, n = _drawing_items(primitives, out.ndim)
    xyz = (0,) * out.ndim if origin is None else tuple(_uint(x) for x in origin)
    if len(xyz) != out.ndim:
        raise ValueError("Expected an XY or XYZ origin matching the image rank")
    shape = out.shape
    if out.ndim == 2:
        shape = (1, *shape)
        xyz = (*xyz, 0)
    ink = np.asarray(value, dtype=out.dtype)
    _check(lib.cp_v1_draw(out.ndim, vertices, primitives.ctypes.data, n, *shape,
                          *xyz, out.itemsize, ink.ctypes.data, out.ctypes.data, out.size))
    return out


def z_order(lib, primitives, sort):
    vertices, n = _drawing_items(primitives, 3, writable=sort)
    span = (c.c_int64 * 3)()
    _check(lib.cp_v1_z_order(vertices, primitives.ctypes.data, n, sort, span))
    return span[0], span[1], bool(span[2])


def transform_in_place(lib, vertices, rows):
    if (not _dense(vertices, np.float64) or not vertices.flags.writeable
            or vertices.ndim == 0 or vertices.shape[-1] not in (2, 3)):
        raise ValueError("Expected writable dense float64 XY or XYZ vertices")
    dim = vertices.shape[-1]
    if not _dense(rows, np.float64) or rows.shape != (dim, dim + 1):
        raise ValueError("Expected matching contiguous float64 affine rows")
    _check(lib.cp_v1_transform_points(dim, vertices.ctypes.data,
                                      vertices.size // dim, rows.ctypes.data, rows.size))
    return vertices


def matrix3(lib, data, op):
    if not _dense(data, np.float64) or data.shape not in ((6,), (3, 3)):
        raise ValueError("Expected a float64 upper triangle or 3 by 3 matrix")
    result = c.c_double()
    _check(lib.cp_v1_matrix3(data.ctypes.data, data.size, op, c.byref(result)))
    return result.value


_CRITICAL2 = np.dtype([("position", "f8", 2), ("eigenvalues", "f8", 2),
                       ("kind", "u8")], align=True)


def _batch(lib, call, first, out):
    next_cell = c.c_uint64()
    call.arg[0] = _uint(first)
    call.dst[0] = _buffer(out)
    call.dst[1] = _Buffer(c.addressof(next_cell), 8)
    return _progress((_region_result(lib, call), next_cell.value))


def peaks(lib, src, kind, threshold, first, out, scales=None):
    if not _dense(src, np.float32) or src.ndim not in (2, 3) or not src.size:
        raise ValueError("Expected a complete Float32 plane or volume")
    if not (_dense(out, np.uintp) and out.ndim == 2 and out.shape[1] == src.ndim
            and out.flags.writeable):
        raise ValueError("Expected writable (capacity, rank) uintp coordinates")
    shape = _rows(src.shape)
    call = _Region(shape=shape, output=shape, kind=7, src=_buffer(src))
    call.op = _Op.FAST2 if src.ndim == 2 else _Op.FAST3
    if scales is not None:
        call.op = _Op.SCALE2 if src.ndim == 2 else _Op.SCALE3
        for field, a in zip(("weights", "metadata"), scales):
            if a is not None:
                if not _dense(a, src.dtype) or a.shape != src.shape:
                    raise ValueError("Adjacent scales must match the source")
                setattr(call, field, _buffer(a))
    call.arg[1] = ("both", "maximum", "minimum").index(kind)
    call.real[0] = threshold
    return _batch(lib, call, first, out)


def _coefficients(values, n):
    if len(values) != n:
        raise ValueError("Invalid coefficient count")
    return tuple(map(float, values))


def _basis2(basis):
    if len(basis) != 2:
        raise ValueError("Expected two XY rows")
    return _coefficients(basis[0], 2) + _coefficients(basis[1], 2)


def fields2(lib, op, src, out, params=()):
    inputs = 3 if op in (_Op.HARRIS2, _Op.FORSTNER2) else 2
    if not isinstance(src, (tuple, list)) or len(src) != inputs:
        raise ValueError("Expected separate Float32 component arrays")
    if not _dense(src[0], np.float32) or not src[0].size:
        raise ValueError("Expected a nonempty dense Float32 component")
    shape = (1, 1, src[0].size)
    call = _Region(shape=shape, output=shape, kind=7, op=op)
    for name, a in zip(("src", "weights", "metadata"), src):
        if not _dense(a, np.float32) or a.shape != src[0].shape:
            raise ValueError("Incompatible components")
        setattr(call, name, _buffer(a))
    if op == _Op.PROJECT2 and (not isinstance(out, (tuple, list)) or len(out) != 2):
        raise ValueError("Expected two destinations")
    for i, a in enumerate(out if op == _Op.PROJECT2 else (out,)):
        _destination(a, src[0].shape, np.float32)
        call.dst[i] = _buffer(a)
    call.real[:len(params)] = params
    _region_result(lib, call)
    return out


def disk_into(lib, src, op, radius, out, approximate, scratch):
    _kind(src, masks=False)
    _validate(src, out, src.dtype)
    if src.ndim != 2 or op not in _OPERATIONS[1:] or not isinstance(approximate, bool):
        raise ValueError("Expected a YX disk operation")
    shape = _rows(src.shape)
    call = _Region(shape=shape, output=shape, kind=_REGION_KIND[src.dtype], op=_Op.DISK)
    call.arg[:] = (_OPERATIONS.index(op), _uint(radius, 32), 1)
    call.real[0] = int(approximate)
    work = _workspace(src, scratch, _region_result(lib, call))
    call.arg[2] = 0
    call.src = _buffer(src)
    call.dst[0] = _buffer(out)
    if work is not None:
        call.work[0] = _buffer(work)
    _region_result(lib, call)
    return out


def box_into(lib, src, radius, out, scratch, boundary, cval):
    _kind(src, masks=False)
    _validate(src, out, src.dtype)
    radii = tuple(_uint(r, 32) for r in _expand(radius, range(src.ndim), src.ndim, 0))
    radii = (0,) * (3 - src.ndim) + radii
    planes = 1 if src.ndim == 2 else 1 + min(src.shape[0], 2 * radii[0] + 1)
    work = _workspace(src, scratch, planes * math.prod(src.shape[-2:]))
    return _region(lib, src, _Op.BOX, 0, out, arg=radii,
                   real=_kernel_edge(boundary, cval), work=(work,))
