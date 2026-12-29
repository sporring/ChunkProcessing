"""Opt-in synchronous physical TIFF pages. Source builds require CHUNKPROCESSING_TIFF_LIB."""

import ctypes as c
import json
import mmap
import os
from functools import lru_cache
from pathlib import Path
from threading import RLock

import numpy as np

__version__ = "0.2.0.dev1"

_U, _Q, _P, _N = c.c_uint32, c.c_uint64, c.c_void_p, c.c_size_t
_TYPES = {
    (fmt, bits): np.dtype(kind + str(bits // 8))
    for fmt, kind in enumerate("uif", 1)
    for bits in (8, 16, 32, 64)
    if fmt != 3 or bits >= 32
}
_CODES = {v: k for k, v in _TYPES.items()}


def _fields(names, typ=_U):
    return [(name, typ) for name in names.split()]


class Layout(c.Structure):
    """Describe the dimensions and interleaved sample format of a TIFF page."""

    _fields_ = _fields("width height bits format channels")

    @property
    def shape(self):
        """Return the decoded shape in YX order for scalar pages or YXC order for multiple channels.
        """
        return (self.height, self.width) + ((self.channels,) if self.channels > 1 else ())

    @property
    def dtype(self):
        """Return the decoded NumPy sample type, or None for an unsupported layout.
        """
        return _TYPES.get((self.format, self.bits))


class _Resolution(c.Structure):
    _fields_ = _fields("xn xd yn yd unit")


class _Options(c.Structure):
    _fields_ = _fields("variant byteorder compression rows") + [
        ("resolution", _Resolution),
        ("deflate_level", _U),
    ]


class Finished(c.Structure):
    """Report the page count, file length and BigTIFF flag of a completed TIFF file."""

    _fields_ = _fields("pages bytes big", _Q)


class PageInfo(c.Structure):
    """Describe one physical TIFF page, its effective layout and the tags present in its image file directory."""

    _fields_ = (
        [("layout", Layout), ("_resolution", _Resolution)]
        + _fields(
            "big byteorder compression photometric planar orientation predictor rows tile_width tile_height flags status"
        )
        + _fields("bytes description_bytes encoded_max decoded_max", _Q)
        + _fields("spacing scale_x scale_y scale_z", c.c_double)
    )
    description = None

    @property
    def direct_candidate(self):
        """Indicate whether the page layout permits a direct read when the destination also meets the requirements.
        """
        return bool(self.flags & 64)

    @property
    def resolution(self):
        """Return the horizontal and vertical pixel densities and the TIFF unit code. Missing values are None.
        """
        r = self._resolution
        return (r.xn / r.xd if r.xd else None, r.yn / r.yd if r.yd else None, r.unit or None)

    @property
    def dtype(self):
        """Return the decoded NumPy sample type, or None for an unsupported layout.
        """
        return self.layout.dtype

    @property
    def shape(self):
        """Return the decoded shape in YX order for scalar pages or YXC order for multiple channels.
        """
        return self.layout.shape


@lru_cache(maxsize=1)
def _library():
    path = os.environ.get("CHUNKPROCESSING_TIFF_LIB")
    if path is None and __package__ == "chunkprocessing_tiff":
        from ._asset import LIBRARY

        path = LIBRARY
    if not path:
        raise OSError("Set CHUNKPROCESSING_TIFF_LIB to the matching native library")
    lib = c.CDLL(path)
    lib.cp_tiff_v1_error.restype = c.c_char_p
    for name, args in {
        "open": [c.c_char_p, _Q, _Q, _U, _P, _P],
        "close": [_P],
        "info": [_P, _Q, _P],
        "description": [_P, _Q, _P, _N],
        "read": [_P, _Q, Layout, _P, _N],
        "create": [c.c_char_p, _Options, _P],
        "create_direct": [c.c_char_p, _Options, _P],
        "write": [_P, Layout, _P, _N, c.c_char_p, _N],
        "finish": [_P, _P],
        "abort": [_P],
    }.items():
        getattr(lib, "cp_tiff_v1_" + name).argtypes = args
    return lib


def _check(code):
    if code:
        error = {
            1: ValueError,
            2: NotImplementedError,
            3: ValueError,
            5: FileExistsError,
            7: ValueError,
            8: RuntimeError,
        }.get(code, OSError)
        raise error(_library().cp_tiff_v1_error().decode("utf8", "replace"))


def _path(path):
    value = os.fspath(path)
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("Expected a nonempty Unicode path without NUL")
    return value.encode("utf8")


def _number(i, bits=32):
    if type(i) is not int or not 0 <= i < 1 << bits:
        raise ValueError("Invalid unsigned TIFF argument")
    return i


def _validate(a, write=False, source=None):
    if (
        type(a) not in (np.ndarray, np.memmap)
        or not a.size
        or a.dtype.metadata is not None
        or a.dtype not in _CODES
        or not a.flags.aligned
        or not a.flags.c_contiguous
        or min(a.strides, default=0) < 0
        or (write and not a.flags.writeable)
    ):
        raise ValueError("Expected aligned native contiguous TIFF storage")
    # Reject fabricated strides and views escaping the allocation.
    base = a
    while type(base.base) in (np.ndarray, np.memmap):
        base = base.base
    if not (base.flags.owndata or isinstance(base.base, mmap.mmap)):
        raise ValueError("Cannot establish TIFF backing allocation")
    if (
        source is not None
        and isinstance(base.base, mmap.mmap)
        and (
            not isinstance(base, np.memmap)
            or not base.filename
            or os.path.samefile(base.filename, source)
        )
    ):
        raise ValueError("TIFF destination must be independent of the source file")
    start = base.ctypes.data
    if not start <= a.ctypes.data <= start + base.nbytes - a.nbytes:
        raise ValueError("TIFF view outside allocation")


def _layout(a, write=False, source=None):
    _validate(a, write, source)
    if a.ndim not in (2, 3):
        raise ValueError("Expected a YX or YXC page")
    h, w = a.shape[:2]
    n = 1 if a.ndim == 2 else a.shape[2]
    fmt, bits = _CODES[a.dtype]
    if a.ndim == 3 and not ((n == 3 and (fmt, bits) == (1, 8)) or (n == 2 and fmt == 3)):
        raise ValueError("Expected RGB8 or two float samples")
    return Layout(_number(w), _number(h), bits, fmt, n)


class _Handle:
    _handle = None

    def _active(self):
        if not self._handle:
            raise ValueError("TIFF handle closed")
        return self._handle

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        if self._handle:
            self.close()

    def close(self):
        """Release the TIFF handle. Closing an unfinished writer removes its staging file and leaves any direct file in place."""
        with self._lock:
            if self._handle:
                handle, self._handle = self._handle, None
                _check(self._release(handle))


class TiffReader(_Handle):
    """Open one file without decoding. Indices address physical top-level IFDs.

    Parameters
    ----------
    path : path-like
        Local filesystem path.
    page_bytes : int
        Maximum decoded page length in bytes.
    block_bytes : int
        Maximum allowed block size in bytes.
    allow_tiles : bool
        Enable supported tiled pages as well as strips.
    """

    def __init__(self, path, *, page_bytes=1 << 30, block_bytes=64 << 20, allow_tiles=False):
        self._lock = RLock()
        self._lib = _library()
        self._release = self._lib.cp_tiff_v1_close
        self._source = os.path.abspath(os.fspath(path))
        handle, count = _P(), _Q()
        if type(allow_tiles) is not bool:
            raise ValueError("allow_tiles must be Boolean")
        _check(
            self._lib.cp_tiff_v1_open(
                _path(path),
                _number(page_bytes, 64),
                _number(block_bytes, 64),
                allow_tiles,
                c.byref(handle),
                c.byref(count),
            )
        )
        self._handle = handle
        self.page_count = count.value

    def page_info(self, index):
        """Inspect tags, read eligibility and block sizes without decoding.

        Parameters
        ----------
        index : int
            Zero-based physical page number in file order.

        Returns
        -------
        PageInfo
            Physical page metadata and eligibility for decoding.
        """
        with self._lock:
            p = PageInfo()
            _check(self._lib.cp_tiff_v1_info(self._active(), _number(index, 64), c.byref(p)))
            if p.flags & 8:
                buf = c.create_string_buffer(p.description_bytes)
                _check(self._lib.cp_tiff_v1_description(self._active(), index, buf, len(buf)))
                p.description = buf.raw.decode()
            return p

    def read_page_into(self, index, out):
        """Fill exactly one writable caller-owned YX or YXC page.

        Parameters
        ----------
        index : int
            Zero-based physical page number in file order.
        out : ndarray
            Exact writable result buffer in page order.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        layout = _layout(out, True, self._source)
        with self._lock:
            _check(
                self._lib.cp_tiff_v1_read(
                    self._active(), _number(index, 64), layout, out.ctypes.data, out.nbytes
                )
            )
        return out


class TiffWriter(_Handle):
    """Create a new TIFF or BigTIFF file without replacing an existing file. A successful context exit calls finish.

    Parameters
    ----------
    path : path-like
        Local filesystem path.
    variant : str
        Choose "auto", "classic" or "big" for the file format.
    byteorder : str
        Choose "native", "little" or "big" for file samples.
    compression : bool or str
        False or "none" for raw data, True or "deflate" for Deflate, or "lzw".
    rows_per_strip : int
        Strip height in rows. Zero selects a size automatically.
    resolution : tuple
        X and Y pixels per unit followed by the TIFF unit code.
    deflate_level : int
        Compression level 1 through 9, or zero for the codec default.
    direct : bool
        Write visibly to a new path. The caller must remove incomplete files on
        failure.

    Notes
    -----
    The default publishes a staged file at finish. Use direct=True only
    in a private directory. The file is visible immediately. The caller
    owns cleanup on all failures, including creation, abort and close.
    Neither mode replaces an existing path.

    Compression True selects Deflate. Set deflate_level from 1 through 9
    or leave zero for the codec default. Resolution is (x, y, TIFF unit).
    """

    def __init__(
        self,
        path,
        *,
        variant="auto",
        byteorder="native",
        compression=False,
        rows_per_strip=0,
        resolution=None,
        deflate_level=0,
        direct=False,
    ):
        if type(direct) is not bool:
            raise TypeError("direct must be a bool")
        self._lock = RLock()
        self._lib = _library()
        self._release = self._lib.cp_tiff_v1_abort
        if type(compression) not in (bool, str) or compression not in (
            True,
            False,
            "deflate",
            "none",
            "lzw",
        ):
            raise ValueError("Invalid TIFF compression")
        codec = {False: 1, True: 8, "none": 1, "deflate": 8, "lzw": 5}[compression]
        res = _Resolution()
        if resolution is not None:
            x, y, unit = resolution
            res = _Resolution(_number(x), 1, _number(y), 1, _number(unit))
        opts = _Options(
            ("auto", "classic", "big").index(variant),
            ("native", "little", "big").index(byteorder),
            codec,
            _number(rows_per_strip),
            res,
            _number(deflate_level),
        )
        handle = _P()
        create = self._lib.cp_tiff_v1_create_direct if direct else self._lib.cp_tiff_v1_create
        _check(create(_path(path), opts, c.byref(handle)))
        self._handle = handle

    def write_page(self, array, *, description=""):
        """Append one borrowed YX scalar, YXC RGB8 or two-float page.

        Parameters
        ----------
        array : ndarray
            Native-endian, contiguous samples in image order.
        description : str
            Text for the ImageDescription tag on this page.
        """
        with self._lock:
            try:
                layout = _layout(array)
                text = description.encode("ascii")
                _check(
                    self._lib.cp_tiff_v1_write(
                        self._active(), layout, array.ctypes.data, array.nbytes, text, len(text)
                    )
                )
            except BaseException:
                self.abort()
                raise

    def finish(self):
        """Finalize and close, installing staged files. Return page and byte counts."""
        with self._lock:
            result = Finished()
            handle, self._handle = self._active(), None
            _check(self._lib.cp_tiff_v1_finish(handle, c.byref(result)))
            return result

    abort = _Handle.close

    def __exit__(self, typ, *args):
        if typ is None and self._handle:
            self.finish()
        else:
            self.close()


def _check_description(p, count, index):
    # Reject known logical dimensions. Never build a series or reorder IFDs.
    text = (p.description or "").lstrip()
    if not text:
        return
    if text.startswith("ImageJ="):
        fields = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
        if (
            not index
            and fields.get("images", str(count)) == str(count)
            and fields.get("slices", str(count)) == str(count)
            and fields.get("channels", "1") == "1"
            and fields.get("frames", "1") == "1"
        ):
            return
    elif text.startswith("{"):
        try:
            meta = json.loads(text)
        except (ValueError, RecursionError) as err:
            raise NotImplementedError("Unrecognized TIFF description") from err
        if isinstance(meta, dict):
            shape = meta.get("shape")
            axes = meta.get("axes")
            if shape is None and axes is None:
                return
            if not index and (
                (shape == [count, *p.shape] and axes in (None, "ZYX"))
                or (count == 1 and shape == list(p.shape) and axes in (None, "YX"))
            ):
                return
    elif not text.startswith("<"):
        return
    raise NotImplementedError("Series metadata requires explicit page access or a series reader")


def _scalar(p):
    if p.status == 3:
        raise ValueError("TIFF exceeds configured limits")
    if p.status or p.layout.channels != 1 or p.flags & 48:
        raise NotImplementedError("Expected eligible full-resolution scalar pages")
    return p.shape, p.dtype


def _destination(shape, dtype, out):
    if out is None:
        return np.empty(shape, dtype)
    _validate(out, True)
    if out.shape != shape or out.dtype != dtype:
        raise ValueError("TIFF destination does not match")
    return out


def _singleton(shape):
    return json.dumps({"shape": [1, *shape], "chunkprocessing": 1})


def read_tiff(path, out=None, *, volume=None, **limits):
    """Read homogeneous physical scalar pages. No series selection or virtual mapping.

    Parameters
    ----------
    path : path-like
        Local filesystem path.
    out : ndarray
        Exact writable result buffer in page order. Omit to allocate.
    volume : bool or None
        Request a ZYX result even for a single page, or leave automatic shape
        detection enabled.
    limits : keyword arguments
        Reader limits accepted by TiffReader.

    Returns
    -------
    ndarray
        The supplied destination or a newly allocated result.
    """
    with TiffReader(path, **limits) as r:
        p = r.page_info(0)
        shape, dtype = _scalar(p)
        _check_description(p, r.page_count, 0)
        for i in range(1, r.page_count):
            page = r.page_info(i)
            if page.description != p.description:
                _check_description(page, r.page_count, i)
            if _scalar(page) != (shape, dtype):
                raise ValueError("Mixed TIFF pages require explicit page reads")
        if volume is None:
            volume = r.page_count > 1 or p.description == _singleton(shape)
        if type(volume) is not bool or (not volume and r.page_count != 1):
            raise ValueError("Invalid physical volume request")
        result = _destination((r.page_count, *shape) if volume else shape, dtype, out)
        for i in range(r.page_count):
            r.read_page_into(i, result[i] if volume else result)
        return result


def write_tiff(path, array, **options):
    """Write scalar YX or ZYX. See TiffWriter for direct=True and cleanup.

    Parameters
    ----------
    path : path-like
        Local filesystem path.
    array : ndarray
        Native-endian, contiguous samples in image order.
    options : keyword arguments
        File creation settings accepted by TiffWriter.

    Returns
    -------
    Finished
        Page count, final byte length and BigTIFF status.
    """
    _validate(array)
    if array.ndim not in (2, 3):
        raise ValueError("Expected YX or ZYX")
    with TiffWriter(path, **options) as w:
        if array.ndim == 2:
            w.write_page(array)
        else:
            desc = _singleton(array.shape[1:]) if len(array) == 1 else ""
            for page in array:
                w.write_page(page, description=desc)
        return w.finish()


def read_stack(paths, out=None, **limits):
    """Read one scalar plane per supplied path in caller order.

    Parameters
    ----------
    paths : sequence of paths
        One explicit filename per slice, in the intended order.
    out : ndarray
        Exact writable result buffer in page order. Omit to allocate.
    limits : keyword arguments
        Reader limits accepted by TiffReader.

    Returns
    -------
    ndarray
        The supplied destination or a newly allocated result.
    """
    if out is not None:
        # A destination mapped to a later input could corrupt it on the first write.
        for path in paths:
            _validate(out, True, path)
    result = None
    for i, path in enumerate(paths):
        with TiffReader(path, **limits) as r:
            if r.page_count != 1:
                raise ValueError("One page per file required")
            page = r.page_info(0)
            _check_description(page, 1, 0)
            shape, dtype = _scalar(page)
            if i == 0:
                result = _destination((len(paths), *shape), dtype, out)
            r.read_page_into(0, result[i])
    if result is None:
        raise ValueError("Empty TIFF stack")
    return result


def write_stack(paths, array, *, sliced_dim=0, **options):
    """Write one contiguous scalar plane to each explicit destination.

    Parameters
    ----------
    paths : sequence of paths
        One explicit filename per slice, in the intended order.
    array : ndarray
        Native-endian, contiguous samples in image order.
    sliced_dim : int
        Axis whose successive planes correspond to paths.
    options : keyword arguments
        File creation settings accepted by TiffWriter.

    Notes
    -----
    With direct=True, supply paths in a private directory and discard the
    directory on failure. The caller controls publication of the series.
    """
    _validate(array)
    if array.ndim != 3 or sliced_dim not in (0, 1, 2) or len(paths) != array.shape[sliced_dim]:
        raise ValueError("Expected one path per slice")

    # Every slice has identical strides and shape. This view never copies.
    def plane(i):
        index = [slice(None)] * 3
        index[sliced_dim] = i
        return array[tuple(index)]

    _layout(plane(0))
    names = set()
    for path in paths:
        name = Path(path).absolute()
        if name in names or name.exists():
            raise FileExistsError(name)
        names.add(name)
    for i, path in enumerate(paths):
        write_tiff(path, plane(i), **options)
