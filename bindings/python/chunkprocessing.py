"""Process NumPy arrays synchronously with the matching Rust library.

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
"""

import os
from functools import lru_cache
from threading import RLock

if __package__:
    from . import _native
else:
    import _native

__version__ = "0.2.0.dev1"

API_REVISION = _native.API_REVISION

__all__ = [
    "critical_point_dtype",
    "extrema_into",
    "hessian_at",
    "determinant",
    "trace",
    "length",
    "surface_area",
    "volume",
    "draw_into",
    "z_order",
    "sort_by_z_in_place",
    "transform_in_place",
    "intersect_lines_into",
    "intersect_line_surface_into",
    "intersect_surfaces_into",
    "window",
    "structure_tensor_workspace_len",
    "signed_distance_workspace",
    "crop_into",
    "cross3_into",
    "affine_into",
    "convolve_into",
    "convolve_axis_into",
    "derivative_into",
    "sobel2_into",
    "gradient2_into",
    "hessian2_into",
    "box_into",
    "magnitude2_into",
    "squared_magnitude2_into",
    "dot2_into",
    "project2_into",
    "harris_response2_into",
    "forstner_response2_into",
    "fast_extrema_into",
    "scale_extrema_into",
    "sobel3_into",
    "gradient3_into",
    "hessian3_into",
    "laplacian_into",
    "structure_tensor_into",
    "signed_distance_into",
    "edit_into",
    "API_REVISION",
    "BackendUnavailableError",
    "PackedMask",
    "pack_mask_into",
    "unpack_mask_into",
    "threshold_packed_into",
    "compare_packed_into",
    "packed_logic_into",
    "packed_not_into",
    "packed_count",
    "packed_zonohedral_into",
    "affine_plan",
    "boxes_into",
    "correlate_into",
    "edt_into",
    "fft_plan",
    "float_bounds",
    "gaussian_derivative_into",
    "gaussian_derivative_workspace_bytes",
    "gaussian_into",
    "gaussian_zyx_into",
    "gradient_into",
    "disk_into",
    "grey_plan",
    "hessian_into",
    "label_into",
    "label_workspace_len",
    "maximum_into",
    "median_into",
    "median_plan",
    "median_preferred_scratch_len",
    "minimum_into",
    "open_backend",
    "resize_into",
    "rotate_plan",
    "sample_into",
    "shear_plan",
    "sobel_magnitude_into",
    "stretch_into",
    "symmetric_eigensystem3_into",
    "symmetric_eigenvalues3_into",
    "symmetric_eigenvector3_into",
    "tensor_plan",
    "threshold_into",
    "validate_sampling_source",
    "zoom_plan",
]


class BackendUnavailableError(RuntimeError):
    """The selected numerical library could not be loaded or matched."""


_open_lock = RLock()


@lru_cache(maxsize=4)
def _open_matched(path):
    try:
        lib = _native.require_matched(path)
    except (OSError, AttributeError) as exc:
        raise BackendUnavailableError(
            f"Unavailable or incompatible numerical library {path!r} ({exc})"
        ) from exc
    return _Backend(lib)


def open_backend(path=None):
    """Select and validate a numerical library before supplying any arrays.

    Parameters
    ----------
    path : str or path-like, optional
        Explicit library file. If omitted, use the current CHUNKPROCESSING_LIB
        override or, if unset, the library shipped with the wheel.

    Returns
    -------
    backend
        Cached object with the same numerical methods and plans as this
        module. Retain it across calls. Its selection stays fixed even if the
        environment changes. Restart after replacing a binary in place.

    Raises
    ------
    BackendUnavailableError
        Missing library, wrong ABI, insufficient API revision or missing export. An invalid
        override never falls back to the bundled library.
    """
    if path is None:
        path = os.environ.get("CHUNKPROCESSING_LIB")
        if path is None and __package__ == "chunkprocessing":
            try:
                from ._asset import LIBRARY
            except ImportError as exc:
                raise BackendUnavailableError("Missing numerical wheel asset") from exc

            path = LIBRARY
    if path is None:
        raise BackendUnavailableError(
            "Set CHUNKPROCESSING_LIB or supply a library path"
        )
    path = os.fspath(path)
    if not isinstance(path, str) or not path or "\0" in path:
        raise BackendUnavailableError("Expected a nonempty library file path")
    # Keep the working directory in the key for relative overrides. Resolve
    # symlinks in the loader on cache misses only.
    if not os.path.isabs(path):
        path = os.path.abspath(path)
    # CDLL releases the GIL. Serialize first opens, never numerical work.
    with _open_lock:
        return _open_matched(path)


@lru_cache(maxsize=1)
def _library():
    return open_backend()._lib


PackedMask = _native.PackedMask


class _Operations:
    __slots__ = ()
    PackedMask = PackedMask

    def window(self, shape, slabs, *, first_z=0, first_y=None):
        """Borrow consecutive slabs as a single image window for operations that cross slab boundaries.

        Parameters
        ----------
        shape : tuple of int
            Complete logical dimensions in array order. Use ZYX for volumes.
        slabs : sequence of ndarray
            Consecutive full-width YX strips or full-XY ZYX slabs, including neighbors.
        first_z : int
            Global plane index at which the first ZYX slab begins.
        first_y : int, optional
            Global row at which the first YX strip begins. Defaults to zero.

        Returns
        -------
        Window
            Borrowed slabs with local methods accepting global output coordinates.

        Notes
        -----
        The window keeps owners alive for synchronous calls. Pass the global
        output Y for strips or Z for slabs to its local filter methods. Labeling and
        object edits require complete domain coverage.

        Examples
        --------
        >>> import chunkprocessing as cp
        >>> import numpy as np
        >>> planes = [np.full((1, 1, 1), v, np.uint16) for v in (2, 1, 9)]
        >>> window = cp.window((5, 1, 1), planes, first_z=1)
        >>> out = np.empty((1, 1, 1), np.uint16)
        >>> window.maximum_into(2, out).item()
        9
        """
        if first_y is not None and len(shape) != 2 or first_z and len(shape) != 3:
            raise ValueError("Use first_y for YX and first_z for ZYX")
        return _native._Window(self._lib, shape, slabs, first_z if first_y is None else first_y)

    def structure_tensor_workspace_len(self, shape, z, depth, sigma, rho):
        """Return the number of float32 scratch elements needed to compute the structure tensor for the requested rows or planes.

        Parameters
        ----------
        shape : tuple of int
            Complete logical dimensions in array order. Use YX for images and ZYX for volumes.
        z : int
            Zero-based global index of the first requested row or plane.
        depth : int
            Number of consecutive output rows or planes in this request.
        sigma : tuple
            Initial Gaussian (standard deviation in pixels, integer radius).
        rho : tuple
            Integration Gaussian (standard deviation in pixels, integer radius).

        Returns
        -------
        int
            Number of float32 elements in the scratch buffer.
        """
        return _native.tensor_length(self._lib, shape, z, depth, sigma, rho)

    def signed_distance_workspace(self, shape, depth, radius):
        """Return (field, line) lengths in Float64 elements for an output slab.

        Parameters
        ----------
        shape : tuple of int
            Complete logical dimensions in array order. Use YX for images and ZYX for volumes.
        depth : int
            Number of consecutive output rows or planes in this request.
        radius : int
            Positive distance band radius in samples.

        Returns
        -------
        tuple of int
            Field and line lengths in float64 elements, in that order.
        """
        return _native.distance_lengths(self._lib, shape, depth, radius)

    def crop_into(self, src, offset, out):
        """Copy a box from a YX or ZYX offset into out.

        Parameters
        ----------
        src : ndarray
            Aligned dense input in YX or ZYX order. Keep it unchanged throughout the call.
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
        return _native._region(self._lib, src, _native._Op.CROP, 0, out, arg=_native._offset(offset, src.ndim))

    def affine_into(self, src, rows, background, out):
        """Sample Float32 with an inverse XY or XYZ map and constant background.

        Parameters
        ----------
        src : ndarray
            Dense float32 image in YX or ZYX order.
        rows : array-like
            Two XY rows of three coefficients or three XYZ rows of four.
            These map output positions to input positions, including
            translation.
        background : float
            Constant intensity used for points outside the sampling domain.
        out : ndarray
            Writable float32 array. Its shape defines the output extent.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        args, real = _native._affine_args(rows, background, src.ndim)
        return _native._region(self._lib, src, _native._Op.AFFINE, 0, out, arg=args, real=real)

    def convolve_axis_into(self, src, axis, taps, out, *, boundary="zero", cval=0):
        """Convolve along a YX or ZYX axis with a selectable exterior.

        Parameters
        ----------
        src : ndarray
            Aligned dense input in YX or ZYX order. Keep it unchanged throughout the call.
        axis : int
            Zero-based array axis in YX or ZYX order.
        taps : ndarray
            Odd kernel reversed about its center for convolution. Use float64 for
            float64 input and float32 otherwise.
        out : ndarray
            Writable output matching the source shape and dtype. Use disjoint storage.
        boundary : str, optional
            Choose zero (default), constant, reflect, mirror, nearest or periodic.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native._region(self._lib, src, _native._Op.CONVOLVE_AXIS, 0, out, arg=(axis,), weights=taps, real=_native._kernel_edge(boundary, cval))

    def convolve_into(self, src, weights, out, *, boundary="zero", cval=0):
        """Convolve with a centered YX or ZYX kernel and a selectable exterior.

        Parameters
        ----------
        src : ndarray
            Aligned dense input in YX or ZYX order. Keep it unchanged throughout the call.
        weights : ndarray
            Odd YX or ZYX kernel. A weight at offset d multiplies the sample at p − d.
            Use float64 for float64 input and float32 otherwise.
        out : ndarray
            Writable output matching the source shape and dtype. Use disjoint storage.
        boundary : str, optional
            Choose zero (default), constant, reflect, mirror, nearest or periodic.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native._region(self._lib, src, _native._Op.CONVOLVE, 0, out, weights=weights, real=_native._kernel_edge(boundary, cval))

    def derivative_into(self, src, axis, order, out):
        """Estimate a first through sixth partial derivative along one axis with zero exterior.

        A rising unit ramp has first derivative +1 in the interior.

        Parameters
        ----------
        src : ndarray
            Dense float32 image in YX or ZYX order.
        axis : int
            Zero-based array axis in YX or ZYX order.
        order : int
            Difference order, from 1 through 6.
        out : ndarray
            Writable output matching the source shape and dtype. Use disjoint storage.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native._region(self._lib, src, _native._Op.DERIVATIVE, 0, out, arg=(axis, order))

    def sobel2_into(self, src, out):
        """Measure normalized Sobel magnitude on a plane with zero exterior.

        Parameters
        ----------
        src : ndarray
            Complete Float32 YX image.
        out : ndarray
            Writable Float32 YX image.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native._region(self._lib, src, _native._Op.SOBEL2, 0, out)

    def gradient2_into(self, src, out, *, boundary="zero", cval=0):
        """Compute centered first differences along X and Y.

        Parameters
        ----------
        src : ndarray
            Complete Float32 YX image.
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
        return _native._region(self._lib, src, _native._Op.GRADIENT2, 0, out, arg=_native._xy_rule(boundary), real=(cval,), components=2)

    def hessian2_into(self, src, out, *, boundary="zero", cval=0):
        """Compute centered second differences on an XY image.

        Parameters
        ----------
        src : ndarray
            Complete Float32 YX image.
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
        return _native._region(self._lib, src, _native._Op.HESSIAN2, 0, out, arg=_native._xy_rule(boundary), real=(cval,), components=3)

    def box_into(self, src, radius, out, *, boundary="zero", cval=0, scratch=None):
        """Average a rectangular neighborhood with separable uniform weights.

        Parameters
        ----------
        src : ndarray
            Contiguous YX or ZYX image of a supported real dtype.
        radius : int or tuple
            Half-width per axis in array order. A scalar applies to all axes.
        out : ndarray
            Matching writable image.
        boundary : str
            Physical extension rule. The default uses zero.
        cval : float
            Exterior sample for constant extension.
        scratch : ndarray or None
            Writable flat scratch in the source dtype. Reserve one plane for YX
            and 1 + min(depth, 2 * radius_z + 1) planes for ZYX.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native.box_into(self._lib, src, radius, out, scratch, boundary, cval)

    def magnitude2_into(self, src, out):
        """Measure Euclidean lengths of XY vectors.

        Parameters
        ----------
        src : tuple
            Matching Float32 arrays in X, Y order.
        out : ndarray
            Matching writable Float32 destination.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native.fields2(self._lib, _native._Op.MAGNITUDE2, src, out, ())

    def squared_magnitude2_into(self, src, out):
        """Compute squared XY lengths without a square root.

        Parameters
        ----------
        src : tuple
            Matching Float32 arrays in X, Y order.
        out : ndarray
            Matching writable Float32 destination.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native.fields2(self._lib, _native._Op.SQUARED2, src, out, ())

    def dot2_into(self, src, reference, out):
        """Take the dot product of each XY vector with a fixed vector.

        Parameters
        ----------
        src : tuple
            Matching Float32 arrays in X, Y order.
        reference : pair
            Constant X and Y components.
        out : ndarray
            Matching writable Float32 destination.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native.fields2(self._lib, _native._Op.DOT2, src, out, _native._coefficients(reference, 2))

    def project2_into(self, src, basis, out):
        """Project each XY vector onto two basis rows.

        Parameters
        ----------
        src : tuple
            Matching Float32 arrays in X, Y order.
        basis : array-like
            Two XY rows of two projection coefficients.
        out : tuple
            Two independent writable Float32 arrays in XY order.

        Returns
        -------
        tuple
            The supplied destination.
        """
        return _native.fields2(self._lib, _native._Op.PROJECT2, src, out, _native._basis2(basis))

    def harris_response2_into(self, src, k, out):
        """Compute determinant minus k times the squared trace.

        Parameters
        ----------
        src : tuple
            Matching Float32 arrays in XX, XY, YY order.
        k : float
            Finite Harris penalty coefficient.
        out : ndarray
            Matching writable Float32 destination.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native.fields2(self._lib, _native._Op.HARRIS2, src, out, (k,))

    def forstner_response2_into(self, src, out):
        """Compute determinant over trace, returning zero for trace at most 1e-12.

        Parameters
        ----------
        src : tuple
            Matching Float32 arrays in XX, XY, YY order.
        out : ndarray
            Matching writable Float32 destination.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native.fields2(self._lib, _native._Op.FORSTNER2, src, out, ())

    def fast_extrema_into(self, src, kind, threshold, out, first_cell=0):
        """Find strict grid extrema away from the outer border.

        Parameters
        ----------
        src : ndarray
            Complete Float32 YX or ZYX response image.
        kind : str
            Select maximum, minimum or both.
        threshold : float
            Contrast threshold for the selected extrema.
        out : ndarray
            Writable uintp array of shape (capacity, rank). Results are XY or XYZ.
        first_cell : int
            Resume at this scan index. Start with zero.

        Returns
        -------
        tuple
            Written count and next cell, or None for the next cell on completion.
        """
        return _native.peaks(self._lib, src, kind, threshold, first_cell, out)

    def scale_extrema_into(self, src, lower, upper, threshold, out, first_cell=0):
        """Find strict peaks and troughs across space and neighboring scales.

        Parameters
        ----------
        src : ndarray
            Complete Float32 YX or ZYX response image.
        lower : ndarray or None
            Matching Float32 response at the previous scale.
        upper : ndarray or None
            Matching Float32 response at the next scale.
        threshold : float
            Contrast threshold for the selected extrema.
        out : ndarray
            Writable uintp array of shape (capacity, rank). Results are XY or XYZ.
        first_cell : int
            Resume at this scan index. Start with zero.

        Returns
        -------
        tuple
            Written count and next cell, or None for the next cell on completion.
        """
        return _native.peaks(self._lib, src, "both", threshold, first_cell, out, (lower, upper))

    def sobel3_into(self, src, out):
        """Measure edge strength with the 3D Sobel gradient using normalized smoothing weights and zero outside the volume.

        Parameters
        ----------
        src : ndarray
            Dense float32 volume in ZYX order.
        out : ndarray
            Writable output matching the source shape and dtype. Use disjoint storage.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native._region(self._lib, src, _native._Op.SOBEL, 0, out)

    def gradient3_into(self, src, out, *, boundary="zero", cval=0):
        """Estimate how quickly intensity changes along X, Y and Z at each voxel.

        Each component uses (next - previous) / 2. A unit ramp along X
        gives an interior X component of +1.

        Parameters
        ----------
        src : ndarray
            Dense float32 volume in ZYX order.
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
        return _native._region(self._lib, src, _native._Op.GRADIENT, 0, out, arg=_native._xy_rule(boundary), real=(cval,), components=3)

    def hessian3_into(self, src, out, *, boundary="zero", cval=0):
        """Compute the symmetric matrix of second intensity derivatives at each voxel.

        XX, YY and ZZ measure curvature along each axis. XY, XZ and YZ
        measure how the slope along one axis changes along another.

        Parameters
        ----------
        src : ndarray
            Dense float32 volume in ZYX order.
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
        return _native._region(self._lib, src, _native._Op.HESSIAN, 0, out, arg=_native._xy_rule(boundary), real=(cval,), components=6)

    def laplacian_into(self, src, out, *, boundary="zero", cval=0):
        """Compute the Laplacian by summing the three axial second derivatives. The boundary rule applies to XY.

        Parameters
        ----------
        src : ndarray
            Dense float32 image in YX or ZYX order.
        out : ndarray
            Writable output matching the source shape and dtype. Use disjoint storage.
        boundary : str
            Choose zero, constant, reflect, mirror, nearest or periodic for XY. The Z exterior remains zero.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native._region(self._lib, src, _native._Op.LAPLACIAN, 0, out, arg=_native._xy_rule(boundary), real=(cval,))

    def structure_tensor_into(self, src, sigma, rho, scratch, out):
        """Describe local image orientation using the independent components of the structure tensor.

        Parameters
        ----------
        src : ndarray
            Dense float32 image in YX or ZYX order.
        sigma : tuple
            Initial Gaussian (standard deviation in pixels, integer radius).
        rho : tuple
            Integration Gaussian (standard deviation in pixels, integer radius).
        scratch : ndarray
            Flat writable float32 storage sized by structure_tensor_workspace_len for
            this interval.
        out : sequence of ndarray
            Writable float32 fields in XX, XY, YY order for YX images or
            XX, XY, XZ, YY, YZ, ZZ order for volumes.

        Returns
        -------
        array or sequence
            The supplied component destinations.
        """
        args, real = _native._tensor_args(sigma, rho)
        return _native._region(self._lib, src, _native._Op.TENSOR, 0, out, arg=args, real=real, work=(scratch,), components=6)

    def signed_distance_into(self, src, radius, field, line, out):
        """Measure distance to the opposite mask class within a band around the boundary, with negative values inside the foreground.

        Parameters
        ----------
        src : ndarray
            Dense uint8 or bool mask. Nonzero means foreground.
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
        A YX image has no implicit background. A volume has background at
        the physical Z ends. Supply real neighbors across internal seams.
        """
        return _native._region(self._lib, src, _native._Op.DISTANCE, 0, out, arg=(_native._uint(radius, 32),), work=(field, line))

    def edit_into(self, src, limit, labels, parents, sizes, out, *, fill=0):
        """Clear small components or fill enclosed holes with a nonzero fill byte.

        Parameters
        ----------
        src : ndarray
            Complete uint8 mask. Nonzero means foreground.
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
            Writable output matching the source shape and dtype. Use disjoint storage.
        fill : int
            Zero removes foreground objects. Values 1 to 255 fill eligible background.
            The border closes YX holes. ZYX regions touching a face stay open.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native._region(self._lib, src, _native._Op.EDIT, 0, out, arg=(_native._uint(limit, 32), _native._uint(fill, 8)), work=(labels, parents, sizes))

    @staticmethod
    def validate_sampling_source(src):
        """Check storage before reading a YX or ZYX sampling source.

        Parameters
        ----------
        src : ndarray
            Borrowed YX or ZYX array, optionally a supported positive-stride NumPy view.

        Returns
        -------
        ndarray
            The validated input object.

        Notes
        -----
        Return src by identity or raise ValueError. Accept the dtypes and
        layouts of order-zero point sampling, including read-only sources.
        No pixels are read or copied. Sampling still checks order, boundary,
        output, workspace and aliasing at execution.
        """
        return _native.validate_sampling_source(src)

    def median_preferred_scratch_len(self, shape, dtype, radius):
        """Return the preferred flat workspace length for median_into.

        Parameters
        ----------
        shape : tuple of int
            Positive YX or ZYX dimensions.
        dtype : numpy.dtype
            Native input dtype.
        radius : int
            Nonnegative median radius.

        Returns
        -------
        int
            Input elements per concurrent call. For uint8 and uint16 inputs
            with three nonsingleton axes, supplying this many enables rolling
            histograms at radii 2 and 3. Other cases return the minimum.

        Notes
        -----
        A flat buffer can be reused without clearing. The returned length
        applies to median_into. For median_plan use plan.workspace(shape).
        """
        return _native.median_preferred_scratch_len(self._lib, shape, dtype, radius)

    def median_into(
        self, src, radius, out, *, boundary="zero", cval=0, scratch=None, policy="total"
    ):
        """Replace each voxel with the median of an odd neighborhood that skips singleton axes.

        Parameters
        ----------
        src : ndarray
            Nonempty YX image or ZYX volume. Numeric and Boolean samples are supported.
        radius : int
            Nonnegative radius. Width is 2*radius + 1.
        out : ndarray
            Writable destination with the input shape and dtype.
        boundary : str, optional
            Choose zero (default), reflect, mirror, nearest, periodic or constant. Constant uses cval.
        scratch : ndarray, optional
            Flat writable workspace in the source dtype, disjoint from src
            and out. The minimum is width**k elements, where k counts axes
            longer than one. Omit for minimum allocation. If the preferred
            length is available, the kernel may overwrite that entire prefix.
            Pass only the minimum slice to preserve the rest of a larger array.
        policy : {"total", "propagate"}, optional
            Floats use total order by default. Only floating inputs accept
            "propagate", which returns NaN for any NaN in the neighborhood.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray
            The supplied output array.

        Notes
        -----
        Rank the whole neighborhood together. A length-one axis contributes
        one position. For a YX image or explicit footprint use median_plan.

        Examples
        --------
        >>> import chunkprocessing as cp
        >>> import numpy as np
        >>> src = np.arange(125, dtype=np.uint16).reshape(5, 5, 5)
        >>> n = cp.median_preferred_scratch_len(src.shape, src.dtype, 2)
        >>> work = np.empty(n, dtype=src.dtype)
        >>> dst = cp.median_into(src, 2, np.empty_like(src), scratch=work)
        >>> int(dst[2, 2, 2]), int(dst[0, 0, 0])
        (62, 0)
        """
        return _native.median_into(
            self._lib, src, radius, out, boundary=boundary, cval=cval, scratch=scratch, policy=policy
        )

    def resize_into(self, src, out, *, mode="linear"):
        """Resize to out.shape using endpoint linear or nearest sampling.

        Parameters
        ----------
        src : ndarray
            Nonempty YX image or ZYX volume. Numeric and Boolean samples are supported.
        out : ndarray
            YX or ZYX destination of the same dtype. Its shape defines the resize.
        mode : {"linear", "nearest"}, optional
            Default is linear. Boolean data requires nearest.

        Returns
        -------
        ndarray
            The supplied output array.
        """
        return _native.resize_into(self._lib, src, out, mode=mode)

    def gaussian_derivative_workspace_bytes(
        self, shape, dtype, sigma, *, order, axes=None, radius=None, boundary="zero"
    ):
        """Return scratch bytes for matching integer Gaussian derivatives.

        Parameters
        ----------
        shape : tuple of int
            Complete logical dimensions in array order. Use ZYX for volumes.
        dtype : dtype-like
            Source sample type.
        sigma : float or tuple
            Scales in sample units. Zero skips the corresponding pass.
        order : int or tuple
            Orders 0 to 6 in pass order, including at least one derivative.
        axes : tuple of int
            Distinct axes in pass order. By default use all axes.
        radius : int or tuple
            Half widths, defaulting to floor(4*sigma + 0.5).
        boundary : str or tuple
            Extension per selected axis. Choose zero (default), constant, reflect,
            mirror, nearest or periodic.

        Returns
        -------
        int
            Number of bytes. Divide by eight to allocate float64 elements.

        Notes
        -----
        Use the shape and dtype of the source and the same filter parameters
        as gaussian_derivative_into. Allocate a flat native float64 workspace
        of this many bytes divided by eight. Includes taps and rolling storage.
        """
        return _native.gaussian_derivative_workspace_bytes(
            self._lib,
            shape,
            dtype,
            sigma,
            order=order,
            axes=axes,
            radius=radius,
            boundary=boundary,
        )

    def gaussian_derivative_into(
        self,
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
        """Write Gaussian derivatives of orders 0–6 in selected axis order.

        Parameters
        ----------
        src : ndarray
            Nonempty numeric YX or ZYX array.
        sigma : float or tuple of float
            Nonnegative Gaussian scales in samples. Zero skips the corresponding axis.
        out : ndarray
            Same shape. Match the input type or use float32 or float64 for integer input.
        order : int or tuple of int
            Orders 0 to 6 in axes order, including at least one derivative.
        axes : tuple of int, optional
            Distinct axes in pass order. Negative indices count from the end. Default is
            all axes.
        radius : int or tuple of int, optional
            Nonnegative support radius per selected axis. Default is floor(4*sigma +
            0.5).
        boundary : str or tuple of str, optional
            Reflect, mirror, nearest, periodic, zero or constant in lowercase, once or per
            selected axis.
        cval : scalar, optional
            Exterior value for constant boundaries.
        scratch : ndarray, optional
            For floating output, max(src.shape) output elements. For matching
            integers, supply gaussian_derivative_workspace_bytes(...) // 8 float64
            elements. Allocate automatically if omitted.

        Returns
        -------
        ndarray
            The supplied output array.

        Notes
        -----
        Integer results round once to nearest even with saturation. Floating
        outputs store in destination precision after each axis. A zero
        scale skips even a requested derivative. For a single first partial
        in increasing axis order, gaussian_into uses the same coefficients
        with up to two temporary XY planes. This call needs only one
        longest line for floating output.
        """
        return _native.gaussian_derivative_into(
            self._lib,
            src,
            sigma,
            out,
            order=order,
            axes=axes,
            radius=radius,
            boundary=boundary,
            cval=cval,
            scratch=scratch,
        )

    def gaussian_zyx_into(
        self,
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
        policy="standard",
    ):
        """Smooth selected axes or compute one floating first partial with order.

        Parameters
        ----------
        src : ndarray
            Nonempty numeric YX or ZYX array.
        sigma : float or tuple of float
            Nonnegative Gaussian scales in samples. Zero skips the corresponding axis.
        out : ndarray
            Same shape and dtype, or float32 or float64 for integer input with at least
            one positive smoothing scale.
        order : int or tuple of int, optional
            Zero smooths. For one first partial specify a single 1 and otherwise zeros.
            First partials require matching floats, increasing axes and a single boundary rule.
        radius : int or tuple of int, optional
            Nonnegative support radius per selected axis. Default is floor(4*sigma +
            0.5).
        scratch : ndarray, optional
            Flat output-typed scratch. For mixed types, reordered axes or per-axis rules
            use max(src.shape) elements. Otherwise use H*W*max(0, number of positive
            scales - 1). Allocated if omitted.
        boundary : str or tuple of str, optional
            Reflect, mirror, nearest, periodic, zero or constant in lowercase, once or per
            selected axis. The default is zero. Reflect repeats the edge sample.
            Use nearest to replicate the edge or constant with cval for a fixed exterior.
        cval : scalar, optional
            Exterior value for constant boundaries.
        axes : tuple of int, optional
            Distinct axes in pass order. Negative indices count from the end. Default is
            all axes.

        policy : {"standard", "propagate", "auto"}, optional
            For matching floats select propagate to omit zero taps and propagate
            active NaNs and infinity signs. Auto uses standard smoothing unless
            samples or constant padding contain negative zero, nonfinite samples
            or magnitudes above one quarter of the Float64 maximum. Padding
            must be finite. Auto and propagate require order zero.

        Returns
        -------
        ndarray
            The supplied output array.

        Notes
        -----
        Also exported as gaussian_into. Values are stored in the destination dtype
        between separable passes. Matching integer smoothing uses Float64
        sums and truncates toward zero after each pass. Choose a floating
        output to retain fractional values. Changing boundary leaves the support
        and axis order unchanged. Float64 propagation preserves finite constants
        and local bounds without a preliminary scan. Standard smoothing can round
        a finite constant by a few last bits. Auto decides once for the whole
        array with at most one bounds scan. Use an explicit policy if processing
        independent regions must give the same rounding throughout.
        """
        return _native.gaussian_zyx_into(
            self._lib,
            src,
            sigma,
            out,
            order=order,
            radius=radius,
            scratch=scratch,
            boundary=boundary,
            cval=cval,
            axes=axes,
            policy=policy,
        )

    def pack_mask_into(self, src, out):
        """Pack a dense NumPy bool array into out. Any nonzero byte means true.

        Parameters
        ----------
        src : ndarray
            Dense Boolean input, with X on the last axis.
        out : PackedMask
            Writable packed rows with the same logical shape.

        Returns
        -------
        PackedMask
            The supplied packed destination.
        """
        return _native.pack_mask_into(self._lib, src, out)

    def unpack_mask_into(self, src, out):
        """Write canonical 0/1 bytes to a matching NumPy bool array.

        Parameters
        ----------
        src : PackedMask
            Borrowed input with zero high padding.
        out : ndarray
            Writable bool pixels with the unpacked shape.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        return _native.unpack_mask_into(self._lib, src, out)

    def threshold_packed_into(self, src, level, out):
        """Write the strict UInt16 comparison src > level into a PackedMask.

        Parameters
        ----------
        src : ndarray
            Dense uint16 source.
        level : int
            Strict threshold in the source range. Equality produces false.
        out : PackedMask
            Writable packed rows with the same logical shape.

        Returns
        -------
        PackedMask
            The supplied packed destination.
        """
        return _native.threshold_packed_into(self._lib, src, level, out)

    def compare_packed_into(self, a, b, op, out):
        """Compare UInt16 arrays into a PackedMask using eq, ne, lt, le, gt or ge.

        Parameters
        ----------
        a : ndarray
            Dense uint16 left operand.
        b : ndarray
            Dense uint16 right operand.
        op : str
            Pairwise relation, one of eq, ne, lt, le, gt or ge.
        out : PackedMask
            Writable packed rows with the same logical shape.

        Returns
        -------
        PackedMask
            The supplied packed destination.
        """
        return _native.compare_packed_into(self._lib, a, b, op, out)

    def packed_logic_into(self, a, b, op, out):
        """Combine PackedMask inputs using and, or, xor or difference (a AND NOT b).

        Parameters
        ----------
        a : PackedMask
            Borrowed left operand with zero high padding.
        b : PackedMask
            Borrowed right operand with zero high padding.
        op : str
            One of and, or, xor or difference. Difference keeps bits in a that are
            absent from b.
        out : PackedMask
            Writable packed rows with the same logical shape.

        Returns
        -------
        PackedMask
            The supplied packed destination.
        """
        return _native.packed_logic_into(self._lib, a, b, op, out)

    def packed_not_into(self, src, out):
        """Complement a PackedMask and clear high padding in each output row.

        Parameters
        ----------
        src : PackedMask
            Borrowed input with zero high padding.
        out : PackedMask
            Writable packed rows with the same logical shape.

        Returns
        -------
        PackedMask
            The supplied packed destination.
        """
        return _native.packed_not_into(self._lib, src, out)

    def packed_zonohedral_into(self, src, op, radius, out, *, scratch=None):
        """Apply a directional approximation of a disk in YX or a ball in ZYX.

        Parameters
        ----------
        src : PackedMask
            Borrowed input with zero high padding.
        op : str
            One of dilate, erode, open or close. Each directional pass uses zero
            exterior.
        radius : int
            Radius from 0 to 32. Zero copies the input.
        out : PackedMask
            Writable packed rows with the same logical shape.
        scratch : PackedMask
            Separate mask of matching shape. Required for positive radius.

        Returns
        -------
        PackedMask
            The supplied packed destination.

        Notes
        -----
        Select dilate, erode, open or close. Use zero exterior at each
        directional pass. Erosion reflects the dilation offsets and reverses
        the pass order. For radii 1–32 supply a separate PackedMask
        scratch volume of the same shape. Radius zero copies without scratch.
        Return out. For arbitrary footprints use grey_plan on dense arrays.
        """
        return _native.packed_zonohedral_into(self._lib, src, op, radius, out, scratch)

    def packed_count(self, src):
        """Return the exact number of foreground pixels in a PackedMask.

        Parameters
        ----------
        src : PackedMask
            Borrowed input with zero high padding.

        Returns
        -------
        int
            Number of set pixels, excluding padding.
        """
        return _native.packed_count(self._lib, src)

    def stretch_into(self, src, in_lo, in_hi, out_lo, out_hi, out):
        """Stretch intensities directly into a possibly different numeric dtype.

        Parameters
        ----------
        src : ndarray
            Nonempty dense numeric input of rank 1 to 4.
        in_lo : float
            Finite lower input clipping point.
        in_hi : float
            Finite upper input clipping point, strictly greater than in_lo.
        out_lo : float
            Output endpoint at and below in_lo.
        out_hi : float
            Output endpoint at and above in_hi. Smaller values invert the contrast.
        out : ndarray
            Same shape in the chosen result dtype, disjoint from the source.

        Returns
        -------
        ndarray
            The supplied destination.

        Notes
        -----
        Supply matching nonempty dense arrays of rank 1–4. The finite input
        bounds must increase. Output bounds may coincide or decrease. Samples
        outside the window map to the corresponding endpoint. Use Float64
        arithmetic for Int32, UInt32 or Float64 on either side, Float32
        otherwise. Integer stores round to nearest even and saturate, with
        NaN mapping to zero. Floating outputs preserve NaN. Rounding just once
        can give a different result from stretching into an integer temporary
        and converting that temporary to a second type.

        Examples
        --------
        >>> import chunkprocessing as cp
        >>> import numpy as np
        >>> x = np.array([-1, 0, 0.5, 1, 2], dtype=np.float32)
        >>> out = np.empty(x.shape, dtype=np.uint8)
        >>> cp.stretch_into(x, 0, 1, 255, 0, out).tolist()
        [255, 255, 128, 0, 0]
        """
        return _native.stretch_into(self._lib, src, in_lo, in_hi, out_lo, out_hi, out)

    def critical_point_dtype(self, rank=3):
        """Describe a record containing position, descending eigenvalues and kind.

        Parameters
        ----------
        rank : int
            Use 2 for XY and 3 for XYZ.

        Returns
        -------
        dtype
            Aligned NumPy record dtype for extrema_into.
        """
        if rank not in (2, 3):
            raise ValueError("Expected rank 2 or 3")
        return _native._CRITICAL2 if rank == 2 else _native._CRITICAL

    def extrema_into(self, src, out, first_cell=0):
        """Find simultaneous zeros of centered partials and classify their Hessians.

        Parameters
        ----------
        src : ndarray
            Finite contiguous YX or ZYX field, 8–32 bit integers or float32/64.
            Cells require a one-sample halo. Flat regions are skipped.
        out : ndarray
            Writable vector of critical_point_dtype(src.ndim) records, with room for
            at least two records in 2D and six in 3D.
            Use the written prefix. Discard failed batches.
        first_cell : int
            Start at zero and pass the previous continuation to resume.

        Returns
        -------
        tuple
            Number written and next cell, or None in the second slot when done.
        """
        return _native.stationary(self._lib, src, out, first_cell)

    def hessian_at(self, src, point):
        """Interpolate the centered Hessian at a fractional XY or XYZ position.

        Parameters
        ----------
        src : ndarray
            Dense scalar YX or ZYX image with at least four samples per axis.
        point : sequence
            XY or XYZ coordinates in the closed interval [1, length − 2] on each axis.

        Returns
        -------
        ndarray
            Float64 entries in XX, XY, YY or XX, XY, XZ, YY, YZ, ZZ order.
        """
        return _native.stationary(self._lib, src, None, 0, point=point)

    def determinant(self, matrix):
        """Compute the signed volume scale of a real 3×3 linear map.

        Parameters
        ----------
        matrix : ndarray
            Dense float64 (3,3) matrix or six symmetric upper triangle entries.

        Returns
        -------
        float
            Determinant computed by cofactor expansion.
        """
        return _native.matrix3(self._lib, matrix, 1)

    def trace(self, matrix):
        """Sum the diagonal of a matrix, giving the Laplacian for a Hessian.

        Parameters
        ----------
        matrix : ndarray
            Dense float64 (3,3) matrix or six symmetric upper triangle entries.

        Returns
        -------
        float
            Sum of the three diagonal entries.
        """
        return _native.matrix3(self._lib, matrix, 2)

    def length(self, lines, spacing):
        """Measure the physical length of a line or a batch of explicit segments.

        Parameters
        ----------
        lines : ndarray
            Contiguous float64 endpoints of shape (2,D) or (N,2,D), D = 2 or 3.
            Disconnected segments remain separate. No implicit closing edge.
        spacing : sequence of float
            Positive finite sample sizes in XY or XYZ order.

        Returns
        -------
        float
            Sum of Euclidean lengths in the spacing unit. Empty batches give zero.
        """
        return _native.measure_geometry(self._lib, lines, spacing, faces=False)

    def surface_area(self, triangles, spacing):
        """Measure the physical area of one triangle or a mesh without adding boundary caps.

        Parameters
        ----------
        triangles : ndarray
            Contiguous float64 XYZ vertices of shape (3,3) or (N,3,3).
        spacing : sequence of float
            Positive finite voxel sizes in XYZ order.

        Returns
        -------
        float
            Sum of unsigned areas in squared spacing units. Collapsed faces contribute zero.
        """
        return _native.measure_geometry(self._lib, triangles, spacing, faces=True)

    def volume(self, mask, spacing):
        """Measure the foreground volume of a binary image without unpacking it.

        Parameters
        ----------
        mask : ndarray or PackedMask
            ZYX Boolean or uint8 C-contiguous array, or a three-dimensional
            packed mask. Every nonzero byte contributes one complete voxel.
        spacing : sequence of float
            Positive finite voxel sizes in XYZ order.

        Returns
        -------
        float
            Foreground voxel count times voxel size in cubic spacing units.
        """
        return _native.volume(self._lib, mask, spacing)

    def draw_into(self, primitives, value, out, *, origin=None):
        """Set all pixels or voxels touched by points, segments or surface triangles.

        Parameters
        ----------
        primitives : ndarray
            Contiguous float64 XY or XYZ geometry in any order. For D coordinates
            use (D,) or (N,D) for points, (N,2,D) for segments and (N,3,3) for
            XYZ triangles. Also accepts the written prefix from extrema_into.
        value : scalar
            Replacement value converted once to the destination dtype.
        out : ndarray
            Initialized writable C-contiguous YX or ZYX array, disjoint from
            primitives. Supports bool, 8–64 bit integers and float32 or float64.
        origin : tuple of int, optional
            Nonnegative global XY or XYZ index of the first sample. Defaults
            to zero. Use depth one and a Z origin for a plane from a volume.

        Returns
        -------
        ndarray
            The supplied image. Shared boundaries mark all incident cells.
            Uncovered samples and the interior of a closed mesh are preserved.
        """
        return _native.draw_into(self._lib, primitives, value, out, origin)

    def z_order(self, primitives):
        """Check the plane range and order of a batch without sorting it.

        Parameters
        ----------
        primitives : ndarray
            XYZ points, segments, triangles or stationary records as in draw_into.

        Returns
        -------
        tuple
            First plane, exclusive end plane and whether first touched planes
            are nondecreasing. Bounds may be negative. Empty input gives (0, 0, True).
        """
        return _native.z_order(self._lib, primitives, False)

    def sort_by_z_in_place(self, primitives):
        """Order whole XYZ records by first touched plane without allocating a copy.

        Parameters
        ----------
        primitives : ndarray
            Writable geometry accepted by z_order. Already ordered batches remain
            unchanged. Otherwise tied records may change order.

        Returns
        -------
        tuple
            First plane, exclusive end plane and True. Drawing accepts unsorted
            batches directly, including those from individual detection layers.
        """
        return _native.z_order(self._lib, primitives, True)

    def transform_in_place(self, vertices, rows):
        """Apply a Cartesian affine map to points, segments or faces in place.

        Parameters
        ----------
        vertices : ndarray
            Exclusive contiguous float64 (...,2) XY or (...,3) XYZ vertices.
        rows : ndarray
            Disjoint float64 affine rows of shape (2,3) or (3,4), translation last.

        Returns
        -------
        ndarray
            The supplied vertices with each position transformed once.
        """
        return _native.transform_in_place(self._lib, vertices, rows)

    def intersect_lines_into(self, a, b, out, first_pair=0):
        """Find transverse crossings of two XY segment lists.

        Parameters
        ----------
        a : ndarray
            Contiguous float64 (N,2,2) segments.
        b : ndarray
            Contiguous float64 (M,2,2) segments.
        out : ndarray
            Nonempty writable float64 (K,2) points, disjoint from both inputs.
            Shared endpoints or edges can produce repeated hits.
        first_pair : int
            Zero or the previous continuation in left-major order.

        Returns
        -------
        tuple
            Written prefix length and next pair, or None in the second slot when done.
        """
        return _native.intersections(self._lib, 1, a, b, out, first_pair)

    def intersect_line_surface_into(self, a, b, out, first_pair=0):
        """Find transverse hits of XYZ segments on a triangular surface.

        Parameters
        ----------
        a : ndarray
            Contiguous float64 (N,2,3) segments.
        b : ndarray
            Contiguous float64 (M,3,3) triangles.
        out : ndarray
            Nonempty writable float64 (K,3) points, disjoint from both inputs.
            Shared endpoints or edges can produce repeated hits.
        first_pair : int
            Zero or the previous continuation in left-major order.

        Returns
        -------
        tuple
            Written prefix length and next pair, or None in the second slot when done.
        """
        return _native.intersections(self._lib, 2, a, b, out, first_pair)

    def intersect_surfaces_into(self, a, b, out, first_pair=0):
        """Find positive-length intersections of nonparallel triangular faces.

        Parameters
        ----------
        a : ndarray
            Contiguous float64 (N,3,3) triangles.
        b : ndarray
            Contiguous float64 (M,3,3) triangles.
        out : ndarray
            Nonempty writable float64 (K,2,3) segments, disjoint from both inputs.
            Shared endpoints or edges can produce repeated hits.
        first_pair : int
            Zero or the previous continuation in left-major order.

        Returns
        -------
        tuple
            Written prefix length and next pair, or None in the second slot when done.
        """
        return _native.intersections(self._lib, 3, a, b, out, first_pair)

    def cross3_into(self, a, b, out):
        """Compute the right-handed cross product of two vector fields at each position and return out.

        Parameters
        ----------
        a : sequence or ndarray
            Left XYZ field.
        b : sequence or ndarray
            Right XYZ field.
        out : sequence or ndarray
            Three exclusive result components in XYZ order.

        Returns
        -------
        array or sequence
            The supplied component destinations.

        Notes
        -----
        Each argument is a triple of dense arrays or a leading three-channel
        array. All nine components have matching rank 1–4 shapes and one
        Float32 or Float64 dtype. Products round before subtraction.
        Writable components must be disjoint from all other components.
        """
        return _native.cross3_into(self._lib, a, b, out)

    def threshold_into(self, src, level, out):
        """Write strict src > level into a Boolean array of rank 1–4.

        Parameters
        ----------
        src : ndarray
            Rank 1 to 4, numeric or Boolean.
        level : scalar
            Finite threshold in the source range. Use an integer for integer data.
            For 64-bit integer inputs, Boolean and floating levels are rejected.
        out : ndarray of bool
            Same shape as src. Equality gives False.

        Returns
        -------
        ndarray
            The supplied output array.

        Examples
        --------
        >>> import chunkprocessing as cp
        >>> import numpy as np
        >>> x = np.array([4, 5, 6], dtype=np.uint16)
        >>> cp.threshold_into(x, 5, np.empty(x.shape, dtype=bool)).tolist()
        [False, False, True]
        """
        return _native.threshold_into(self._lib, src, level, out)

    def maximum_into(self, src, out, *, policy="total"):
        """Replace each voxel with the largest value in a centered 3×3 or 3×3×3 neighborhood with reflected edges.

        Parameters
        ----------
        src : ndarray
            Nonempty YX image or ZYX volume. Numeric and Boolean samples are supported.
        out : ndarray
            Writable destination with the input shape and dtype.

        policy : {"total", "propagate"}, optional
            For floats select total ordering or propagate any active NaN.
            Propagation requires a flat footprint.

        Returns
        -------
        ndarray
            The supplied output array.

        Notes
        -----
        Each result uses radius one on all three axes. No image scratch is needed.
        """
        return _native.maximum_into(self._lib, src, out, policy=policy)

    def minimum_into(self, src, out, *, policy="total"):
        """Replace each voxel with the smallest value in a centered 3×3 or 3×3×3 neighborhood with reflected edges.

        Parameters
        ----------
        src : ndarray
            Nonempty YX image or ZYX volume. Numeric and Boolean samples are supported.
        out : ndarray
            Writable destination with the input shape and dtype.

        policy : {"total", "propagate"}, optional
            For floats select total ordering or propagate any active NaN.
            Propagation requires a flat footprint.

        Returns
        -------
        ndarray
            The supplied output array.

        Notes
        -----
        Each result uses radius one on all three axes. No image scratch is needed.
        """
        return _native.minimum_into(self._lib, src, out, policy=policy)

    def correlate_into(self, src, weights, out, *, boundary="zero", cval=0):
        """Cross-correlate using samples at p + d for weights at offset d.

        Parameters
        ----------
        src : ndarray
            YX image or ZYX volume with 8-, 16- or 32-bit integers, float32 or float64.
        weights : ndarray
            Finite odd-sized YX or ZYX kernel in stored order, with no axis reversal. Use
            float64 for float64 input and float32 otherwise.
        out : ndarray
            Writable destination with the input shape and dtype.
        boundary : str, optional
            Choose zero (default), constant, reflect, mirror, nearest or periodic.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray
            The supplied output array.

        Notes
        -----
        Use an asymmetric kernel to distinguish this operation from flipped convolution.
        The accumulator precision matches convolve_into.
        """
        return _native.correlate_into(self._lib, src, weights, out, boundary=boundary, cval=cval)

    gaussian_into = gaussian_zyx_into

    def median_plan(
        self,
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
        """Prepare a median filter for a box or Boolean footprint, selecting the upper middle sample for even counts.

        Parameters
        ----------
        dtype : dtype-like
            Source sample type.
        size : int or tuple of int, optional
            Positive widths on the selected axes.
        footprint : ndarray of bool, optional
            Active votes on the selected axes. At least one entry must be true.
        origin : int or tuple of int, optional
            Anchor offset from floor(size/2) on each selected axis.
        boundary : str, optional
            Physical border rule. Choose reflect (repeat endpoints), mirror, nearest,
            periodic, zero or constant.
        cval : scalar, optional
            Exterior value for constant boundaries.
        axes : tuple of int, optional
            Distinct axes in pass order. Negative indices count from the end. Default is
            all axes.

        policy : {"total", "propagate"}, optional
            For floats select total ordering or propagate any active NaN.
            Propagation requires a flat footprint.

        Returns
        -------
        neighborhood plan
            Call apply_into(src, out, work=None) on YX or ZYX arrays. workspace(shape)
            counts flat workspace_dtype elements. workspace_bytes(shape) gives bytes.
            The plan allocates scratch when omitted.

        Notes
        -----
        Use one of size or footprint. Each selected footprint entry contributes, even on
        singleton axes. For integer rank filters a float32 or float64 output converts
        only the selected value.

        Examples
        --------
        >>> import chunkprocessing as cp
        >>> import numpy as np
        >>> a = np.arange(9, dtype=np.int16).reshape(3, 3)
        >>> plan = cp.median_plan(a.dtype, size=3)
        >>> work = np.empty(plan.workspace(a.shape), plan.workspace_dtype)
        >>> int(plan.apply_into(a, np.empty_like(a), work)[1, 1])
        4
        """
        return _native.median_plan(
            self._lib,
            dtype,
            size,
            footprint,
            origin,
            boundary,
            cval,
            axes=axes,
            policy=policy,
        )

    def disk_into(self, src, op, radius, out, *, approximate=False, scratch=None):
        """Filter a YX image with a disk centered at each pixel and zero exterior.

        Parameters
        ----------
        src : ndarray
            Dense scalar image in YX order.
        op : str
            Select minimum, maximum, dilation, opening, closing, white_tophat
            or black_tophat.
        radius : int
            Disk radius in pixels.
        out : ndarray
            Disjoint writable image matching src.
        approximate : bool
            Use the line-pass approximation instead of the Euclidean disk.
        scratch : ndarray, optional
            Disjoint flat buffer of the same dtype. Omit to allocate the
            required storage for this call.

        Returns
        -------
        ndarray
            The supplied output array.
        """
        return _native.disk_into(self._lib, src, op, radius, out, approximate, scratch)

    def grey_plan(
        self,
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
        """Prepare a reusable neighborhood filter for local extrema or grayscale morphology.

        Parameters
        ----------
        kind : str
            Choose minimum, maximum, erosion, dilation, opening, closing, white_tophat
            or black_tophat.
        dtype : dtype-like
            Source sample type.
        footprint : ndarray of bool, optional
            Active votes on the selected axes. At least one entry must be true.
        origin : int or tuple of int, optional
            Anchor offset from floor(size/2) on each selected axis.
        boundary : str or tuple of str, optional
            Reflect, mirror, nearest, periodic, zero or constant in lowercase. Rectangular extrema
            also accept one boundary per selected axis.
        cval : scalar, optional
            Exterior value for constant boundaries.
        size : int or tuple of int, optional
            Positive widths on the selected axes.
        axes : tuple of int, optional
            Distinct axes in pass order. Negative indices count from the end. Default is
            all axes.
        structure : ndarray, optional
            Non-flat heights for morphology. With no footprint, the whole structure is
            active.
        arithmetic : {"typed", "wide"}, optional
            Wide uses int64 scratch for integer non-flat morphology and saturates once
            at the final write.

        policy : {"total", "propagate"}, optional
            For floats select total ordering or propagate any active NaN.
            Propagation requires a flat footprint.

        Returns
        -------
        neighborhood plan
            Call apply_into(src, out, work=None) on YX or ZYX arrays. workspace(shape)
            counts flat workspace_dtype elements. workspace_bytes(shape) gives bytes.
            The plan allocates scratch when omitted.

        Notes
        -----
        Supply size, footprint or a structure. Integer minimum and maximum can write
        float32 or float64. Dilation reverses the footprint offsets.
        """
        return _native.grey_plan(
            self._lib,
            kind,
            dtype,
            footprint,
            origin,
            boundary,
            cval,
            size=size,
            axes=axes,
            structure=structure,
            arithmetic=arithmetic,
            policy=policy,
        )

    def sobel_magnitude_into(self, src, out, work=None, *, directional="wrap"):
        """Measure edge strength in an image or volume using unnormalized Sobel weights and reflected boundaries.

        Parameters
        ----------
        src : ndarray
            Nonempty numeric YX or ZYX array.
        out : ndarray
            Same shape. Preserve floating dtype. For 8-, 16- or 32-bit integers use
            float16, float32 or float64 respectively.
        work : ndarray, optional
            No scratch required. Leave unset.
        directional : {"wrap", "wide"}, optional
            Integer arithmetic wraps at the input width by default. Use "wide"
            for integer images to preserve signed differences and sum squares
            exactly before taking the square root. Floating inputs use "wrap"
            with ordinary floating-point arithmetic.

        Returns
        -------
        ndarray
            The supplied output array.

        Notes
        -----
        No normalization. An interior unit ramp gives magnitude 8 in YX or 32 in ZYX.
        """
        return _native.sobel_magnitude_into(
            self._lib, src, out, work, directional=directional
        )

    def gradient_into(self, src, sigma, out, *, method, boundary="zero", cval=0, work=None):
        """Estimate the rate of change of image intensity along Z, Y and X at each voxel.

        The centered methods smooth first and then take finite differences.
        The gaussian method uses derivatives of the Gaussian kernel.

        Parameters
        ----------
        src : ndarray
            ZYX float32 or float64 volume.
        sigma : float
            Nonnegative smoothing scale in voxels.
        out : ndarray or sequence
            Source-typed volumes in Z, Y, X order, separate or stacked on a leading
            axis.
        method : str
            Use centered for three-point differences, centered4 for five points or
            gaussian for sampled derivatives with positive sigma.
        boundary : str, optional
            Choose zero, constant, reflect, mirror, nearest or periodic.
        work : ndarray, optional
            Flat source-typed scratch, allocated if omitted. Use five XY planes for
            centered differences, two for gaussian or 7*H*W + 12*(H+W) samples for
            centered4.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray or sequence
            The supplied component storage.
        """
        return _native.gradient_into(
            self._lib, src, sigma, out, method=method, boundary=boundary, cval=cval, work=work
        )

    def hessian_into(self, src, sigma, out, *, boundary="zero", cval=0, work=None):
        """Compute the Hessian of the smoothed image at each voxel.

        The six independent second derivatives describe curvature along
        each axis and how the slope along one axis changes along another.
        All six use the same smoothed image.

        Parameters
        ----------
        src : ndarray
            ZYX float32 or float64 volume.
        sigma : float
            Nonnegative smoothing scale in voxels.
        out : ndarray or sequence
            Source-typed volumes in ZZ, ZY, ZX, YY, YX, XX order, separate or stacked on
            a leading axis.
        boundary : str, optional
            Choose zero, constant, reflect, mirror, nearest or periodic.
        work : ndarray, optional
            Five flat XY planes in the input dtype. Allocated if omitted.
        cval : scalar, optional
            Exterior sample for constant extension. Defaults to zero.

        Returns
        -------
        ndarray or sequence
            The supplied component storage.
        """
        return _native.hessian_into(self._lib, src, sigma, out, boundary=boundary, cval=cval, work=work)

    def tensor_plan(self, dtype, sigma, rho, *, vectors="largest", method="centered4"):
        """Estimate local orientation from the eigenvectors of a 3D structure tensor.

        Parameters
        ----------
        dtype : dtype-like
            float32 or float64.
        sigma : float
            Nonnegative smoothing scale in voxels.
        rho : float
            Nonnegative integration scale in voxels.
        vectors : {"largest", "middle", "smallest", "full"}, optional
            Select the direction of greatest variation (default), intermediate
            variation, least variation or all three. The largest often gives a
            surface normal and the smallest can follow a fiber. A repeated
            eigenvalue has no unique direction.
        method : str, optional
            Use centered for three-point differences, centered4 for five points or
            gaussian for sampled derivatives with positive sigma.

        Returns
        -------
        tensor plan
            Call apply_into(src, values, vectors, work=None) on ZYX volumes.
            workspace(shape) counts source-typed elements. Descending eigenvalues
            have shape (3, Z, Y, X). One XYZ direction has the same shape.
            With vectors="full", supply (3, 3, Z, Y, X) in eigenvalue then XYZ order.
        """
        return _native.tensor_plan(self._lib, dtype, sigma, rho, vectors=vectors, method=method)

    def label_workspace_len(self, shape_zyx, connectivity):
        """Return the number of parent entries needed to label connected components in the complete image.

        Parameters
        ----------
        shape_zyx : tuple of int
            Positive YX or ZYX dimensions.
        connectivity : int
            1 or 2 in YX for 4 or 8 neighbors. In ZYX, 1, 2 or 3 for 6, 18 or 26
            neighbors.

        Returns
        -------
        int
            ceil(number of samples / 2) + 1 unsigned parent entries.
        """
        return _native.label_workspace_len(shape_zyx, connectivity)

    def label_into(self, src, connectivity, labels, parents):
        """Write compact YX or ZYX labels and return the component count.

        Parameters
        ----------
        src : ndarray
            YX or ZYX numeric or Boolean input. Nonzero samples are foreground.
        connectivity : int
            1 or 2 in YX for 4 or 8 neighbors. In ZYX, 1, 2 or 3 for 6, 18 or 26
            neighbors.
        labels : ndarray
            Same shape, int32 below 2**31 - 2 samples and intp otherwise. Zero is
            background.
        parents : ndarray
            Flat uint32 or uintp scratch matching the label width. Size with
            label_workspace_len.

        Returns
        -------
        int
            Number of components, numbered from one by first occurrence.
        """
        return _native.label_into(self._lib, src, connectivity, labels, parents)

    def boxes_into(self, labels, max_label, starts, stops, present):
        """Write half-open YX or ZYX bounds and presence for IDs 1 through max_label.

        Parameters
        ----------
        labels : ndarray
            YX or ZYX int32 or intp labels.
        max_label : int
            Largest positive ID to include.
        starts : ndarray
            Inclusive intp coordinates of shape (max_label, labels.ndim).
        stops : ndarray
            Exclusive intp coordinates with the same shape as starts.
        present : ndarray
            Boolean flags of length max_label. Row i describes ID i+1.

        Returns
        -------
        tuple
            The supplied starts, stops and present arrays. Absent IDs have zero bounds.
        """
        return _native.boxes_into(self._lib, labels, max_label, starts, stops, present)

    def edt_into(self, mask, distances, work=None):
        """Compute the exact Euclidean distance from each pixel or voxel to the nearest zero on a unit grid.

        Parameters
        ----------
        mask : ndarray
            Numeric or Boolean YX or ZYX array.
        distances : ndarray
            Writable float64 array matching the input shape.
        work : ndarray, optional
            Flat float64 scratch with 3*max(mask.shape) elements. Allocated if omitted.

        Returns
        -------
        ndarray
            The supplied distances. With no zeros the virtual zero lies at (-1, 0) in YX
            or (-1, 0, 0) in ZYX.
        """
        return _native.edt_into(self._lib, mask, distances, work)

    def zoom_plan(
        self,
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
        """Plan endpoint or pixel-center resampling.

        Parameters
        ----------
        input_shape : tuple of int
            Positive YX or ZYX input dimensions.
        output_shape : tuple of int
            Positive destination dimensions in the same axis order.
        dtype : dtype-like
            Source sample type.
        order : int, optional
            0 for nearest, 1 for linear, or 2 to 5 with prefilter enabled. Masks require
            0.
        boundary : str, optional
            Choose constant outside the center domain, grid-constant for individual
            exterior taps, or nearest to clamp taps.
        cval : scalar, optional
            Exterior value for constant boundaries.
        grid_mode : bool, optional
            Map pixel centers across the full extent. False aligns endpoints.
        prefilter : bool, optional
            Enable spline coefficient generation for orders 2 to 5. Requires one float64
            field, padded by 12 per side except in constant boundary.

        Returns
        -------
        sampling plan
            Sources may have positive strides into same-type NumPy storage.
            Destination and workspace must remain C-contiguous.
            Use output_shape and apply_into(src, out, work=None). Source and output have
            the planned dtype. workspace() counts float64 coefficients. Omit work for
            orders 0 and 1.

        Notes
        -----
        Integer samples are rounded once, with half ties away from zero, then saturated.
        """
        return _native.zoom_plan(
            self._lib,
            input_shape,
            output_shape,
            dtype,
            order,
            boundary,
            cval,
            grid_mode,
            prefilter=prefilter,
        )

    def affine_plan(
        self,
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
        """Plan inverse affine mapping in array-axis order.

        Parameters
        ----------
        input_shape : tuple of int
            Positive YX or ZYX input dimensions.
        output_shape : tuple of int
            Positive destination dimensions in the same axis order.
        dtype : dtype-like
            Source sample type.
        matrix : array_like
            Square inverse coordinate matrix in array order.
        offset : array_like
            One additive input-coordinate offset per axis.
        order : int, optional
            0 for nearest, 1 for linear, or 2 to 5 with prefilter enabled. Masks require
            0.
        boundary : str, optional
            Choose constant outside the center domain, grid-constant for individual
            exterior taps, or nearest to clamp taps.
        cval : scalar, optional
            Exterior value for constant boundaries.
        prefilter : bool, optional
            Enable spline coefficient generation for orders 2 to 5. Requires one float64
            field, padded by 12 per side except in constant boundary.

        Returns
        -------
        sampling plan
            Sources may have positive strides into same-type NumPy storage.
            Destination and workspace must remain C-contiguous.
            Use output_shape and apply_into(src, out, work=None). Source and output have
            the planned dtype. workspace() counts float64 coefficients. Omit work for
            orders 0 and 1.

        Notes
        -----
        Integer samples are rounded once, with half ties away from zero, then saturated.
        """
        return _native.affine_plan(
            self._lib,
            input_shape,
            output_shape,
            dtype,
            matrix,
            offset,
            order,
            boundary,
            cval,
            prefilter=prefilter,
        )

    def rotate_plan(
        self,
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
        """Plan a centered rotation in degrees with optional expansion.

        Parameters
        ----------
        input_shape : tuple of int
            Positive YX or ZYX input dimensions.
        dtype : dtype-like
            Source sample type.
        angle : float
            Angle in degrees about the image center.
        axes : pair of int, optional
            Rotation plane. Defaults to axes 1 and 0.
        reshape : bool, optional
            Expand to contain the rotated image.
        order : int, optional
            0 for nearest, 1 for linear, or 2 to 5 with prefilter enabled. Masks require
            0.
        boundary : str, optional
            Choose constant outside the center domain, grid-constant for individual
            exterior taps, or nearest to clamp taps.
        cval : scalar, optional
            Exterior value for constant boundaries.
        prefilter : bool, optional
            Enable spline coefficient generation for orders 2 to 5. Requires one float64
            field, padded by 12 per side except in constant boundary.

        Returns
        -------
        sampling plan
            Sources may have positive strides into same-type NumPy storage.
            Destination and workspace must remain C-contiguous.
            Use output_shape and apply_into(src, out, work=None). Source and output have
            the planned dtype. workspace() counts float64 coefficients. Omit work for
            orders 0 and 1.

        Notes
        -----
        Integer samples are rounded once, with half ties away from zero, then saturated.
        """
        return _native.rotate_plan(
            self._lib,
            input_shape,
            dtype,
            angle,
            axes,
            reshape,
            order,
            boundary,
            cval,
            prefilter=prefilter,
        )

    def sample_into(
        self, src, coords, order, boundary, cval, out, *, prefilter=False, work=None
    ):
        """Interpolate at borrowed Float64 array coordinates.

        Parameters
        ----------
        src : ndarray
            YX or ZYX samples. Positive strides into same-type contiguous NumPy
            owners are supported, including individual channels and transposes.
            The reachable span including gaps must be disjoint from writable arrays.
        coords : sequence of ndarrays or ndarray
            One finite float64 field per source axis in array order. Each field has the
            output shape. A leading axis can stack the fields.
        order : int
            0 for nearest, 1 for linear, or 2 to 5 with prefilter enabled. Masks require
            0.
        boundary : str
            Choose constant outside the center domain, grid-constant for individual
            exterior taps, or nearest to clamp taps.
        cval : scalar, optional
            Exterior value for constant boundaries.
        out : ndarray
            Rank 1 to 3 destination of the source dtype.
        prefilter : bool, optional
            Enable spline coefficient generation for orders 2 to 5. Requires one float64
            field, padded by 12 per side except in constant boundary.
        work : ndarray, optional
            Flat float64 coefficient workspace for prefiltering. Allocate product(n +
            2*p) elements with p=0 for constant and 12 otherwise. Omission allocates it
            internally.

        Returns
        -------
        ndarray
            The supplied output array.

        Notes
        -----
        Integer samples are rounded once, with half ties away from zero, then saturated.
        For int64 and uint64, use order 0 or 1, constant or nearest boundary, cval=0
        and prefilter=False. Selected values and knots retain all 64 bits.
        Linear interpolation rounds the exact result for the given coordinates.
        """
        return _native.sample_into(
            self._lib,
            src,
            coords,
            order,
            boundary,
            cval,
            out,
            prefilter=prefilter,
            work=work,
        )

    def shear_plan(self, shape, dtype, shifts_zyx, order=1, boundary="nearest"):
        """Shear a volume using the same coordinate arithmetic as affine_plan.

        Parameters
        ----------
        shape : tuple of int
            Positive YX or ZYX dimensions.
        dtype : dtype-like
            Source sample type.
        shifts_zyx : array_like
            Integer 3 by 3 shifts with zero diagonal. Entry (i, j) adds an
            offset to source coordinate i that varies from minus to plus
            the given shift along axis j. A singleton uses the minus value.
        order : int, optional
            0 for nearest or 1 for linear. Boolean requires 0.
        boundary : str, optional
            Clamp exterior taps.

        Returns
        -------
        sampling plan
            Sources may have positive strides into same-type NumPy storage.
            Destination and workspace must remain C-contiguous.
            Use output_shape and apply_into(src, out, work=None). Source and output have
            the planned dtype. workspace() counts float64 coefficients. Omit work for
            orders 0 and 1.

        Notes
        -----
        Integer samples are rounded once, with half ties away from zero, then saturated.
        """
        return _native.shear_plan(self._lib, shape, dtype, shifts_zyx, order, boundary)

    def float_bounds(self, src):
        """Return finite minimum, maximum, nonfinite and negative-zero flags.

        Parameters
        ----------
        src : ndarray
            Rank 1 to 4 float32 or float64 array.

        Returns
        -------
        tuple
            Finite minimum, finite maximum, nonfinite flag and negative-zero flag. Both
            extrema are NaN if no finite samples exist.
        """
        return _native.float_bounds(self._lib, src)

    def fft_plan(self, shape, *, real=True):
        """Plan an unshifted, single-precision XY or XYZ FFT and its normalized inverse.

        Parameters
        ----------
        shape : tuple of int
            Original YX or ZYX shape, including for inverse calls.
        real : bool, default True
            Transform float32 to complex64 with width // 2 + 1 bins along X.
            False uses complex64 with the full shape in both directions.
            Each native-endian complex64 sample stores real then imaginary
            float32. The C-contiguous X axis has one pair per frequency bin.

        Returns
        -------
        plan
            Context manager with forward_into(src, out, work=None) and
            inverse_into(src, out, work=None). Both preserve src and return out.
            For real plans, inverse_consume instead overwrites a writable packed
            spectrum, saving one spectrum of scratch. Supply a Hermitian-compatible
            spectrum to either real inverse. For complex plans, forward_in_place
            and inverse_in_place take one writable complex64 array and optional
            work, returning the same array. The optional work array is flat float32
            with at least workspace_len(inverse=False, consume=False) elements
            for the chosen direction. Use separate buffers per simultaneous call.
            Use a with block or close() to release native tables.

        Examples
        --------
        >>> import chunkprocessing as cp
        >>> import numpy as np
        >>> x = np.ones((2, 3, 5), np.float32)
        >>> f = np.empty((2, 3, 3), np.complex64)
        >>> with cp.fft_plan(x.shape) as plan:
        ...     _ = plan.forward_into(x, f)
        ...     y = plan.inverse_consume(f, np.empty_like(x))
        >>> np.allclose(x, y)
        True
        """
        return _native.fft_plan(self._lib, shape, real=real)

    def symmetric_eigenvalues3_into(self, a, out):
        """Write three descending algebraic eigenvalues for each symmetric matrix.

        Parameters
        ----------
        a : sequence of ndarray
            Six float32 fields in XX, XY, XZ, YY, YZ, ZZ order.
        out : sequence of ndarray
            Three disjoint float32 arrays for descending eigenvalues.

        Returns
        -------
        array or sequence
            The supplied component destinations.

        Notes
        -----
        Use the same input convention as symmetric_eigensystem3_into. Supply
        three exclusive Float32 ZYX outputs. Return out. Nonfinite inputs
        yield NaNs for the affected voxel.
        """
        return _native.symmetric_eigenvalues3_into(self._lib, a, out)

    def symmetric_eigenvector3_into(self, a, index, out):
        """Find the unit eigenvector for the selected eigenvalue of each symmetric matrix and return its XYZ components in out.

        Parameters
        ----------
        a : sequence of ndarray
            Six float32 fields in XX, XY, XZ, YY, YZ, ZZ order.
        index : int
            Zero for the largest eigenvalue, one for the middle or two for the smallest.
        out : sequence of ndarray
            Three disjoint float32 arrays for the X, Y and Z components.

        Returns
        -------
        array or sequence
            The supplied component destinations.

        Notes
        -----
        Use the same inputs as symmetric_eigensystem3_into. Index 0 selects
        the largest eigenvalue, 1 the middle and 2 the smallest. Supply three
        exclusive Float32 ZYX outputs. Nonfinite matrices yield NaNs.
        """
        return _native.symmetric_eigenvector3_into(self._lib, a, index, out)

    def symmetric_eigensystem3_into(self, a, out):
        """Solve independent real symmetric matrices using Float64 arithmetic.

        Parameters
        ----------
        a : sequence of arrays or ndarray
            Six dense Float32 ZYX arrays in XX, XY, XZ, YY, YZ, ZZ order, or
            one (6, D, H, W) array. Pass hessian3_into output directly.
            For hessian_into output, unpack zz, zy, zx, yy, yx, xx and
            pass (xx, yx, zx, yy, zy, zz).
        out : sequence of arrays or ndarray
            Twelve disjoint writable Float32 components. Three descending
            algebraic eigenvalues followed by their three unit XYZ vectors.
            The largest absolute vector component is positive, with XYZ ties.

        Returns
        -------
        out
            Caller storage. Nonfinite inputs yield NaNs at that sample.
            Compare repeated eigenspaces by their projection matrices.
        """
        return _native.symmetric_eigensystem3_into(self._lib, a, out)


class _Backend(_Operations):
    __slots__ = ("_lib",)

    def __init__(self, lib):
        self._lib = lib


class _Default(_Operations):
    __slots__ = ()

    @property
    def _lib(self):
        return _library()


# Share signatures and documentation while keeping import lazy. Only the
# module-level functions use the first successful default selection.
_default = _Default()
affine_plan = _default.affine_plan
boxes_into = _default.boxes_into
correlate_into = _default.correlate_into
edt_into = _default.edt_into
fft_plan = _default.fft_plan
float_bounds = _default.float_bounds
gaussian_derivative_into = _default.gaussian_derivative_into
gaussian_derivative_workspace_bytes = _default.gaussian_derivative_workspace_bytes
gaussian_into = _default.gaussian_into
gaussian_zyx_into = _default.gaussian_zyx_into
gradient_into = _default.gradient_into
disk_into = _default.disk_into
grey_plan = _default.grey_plan
hessian_into = _default.hessian_into
label_into = _default.label_into
label_workspace_len = _default.label_workspace_len
maximum_into = _default.maximum_into
median_into = _default.median_into
median_plan = _default.median_plan
median_preferred_scratch_len = _default.median_preferred_scratch_len
minimum_into = _default.minimum_into
resize_into = _default.resize_into
rotate_plan = _default.rotate_plan
sample_into = _default.sample_into
shear_plan = _default.shear_plan
sobel_magnitude_into = _default.sobel_magnitude_into
symmetric_eigensystem3_into = _default.symmetric_eigensystem3_into
symmetric_eigenvalues3_into = _default.symmetric_eigenvalues3_into
symmetric_eigenvector3_into = _default.symmetric_eigenvector3_into
tensor_plan = _default.tensor_plan
pack_mask_into = _default.pack_mask_into
unpack_mask_into = _default.unpack_mask_into
threshold_packed_into = _default.threshold_packed_into
compare_packed_into = _default.compare_packed_into
packed_logic_into = _default.packed_logic_into
packed_not_into = _default.packed_not_into
packed_count = _default.packed_count
packed_zonohedral_into = _default.packed_zonohedral_into
stretch_into = _default.stretch_into
cross3_into = _default.cross3_into
threshold_into = _default.threshold_into
validate_sampling_source = _default.validate_sampling_source
zoom_plan = _default.zoom_plan
window = _default.window
structure_tensor_workspace_len = _default.structure_tensor_workspace_len
signed_distance_workspace = _default.signed_distance_workspace
crop_into = _default.crop_into
affine_into = _default.affine_into
convolve_into = _default.convolve_into
derivative_into = _default.derivative_into
sobel3_into = _default.sobel3_into
gradient3_into = _default.gradient3_into
hessian3_into = _default.hessian3_into
laplacian_into = _default.laplacian_into
structure_tensor_into = _default.structure_tensor_into
signed_distance_into = _default.signed_distance_into
edit_into = _default.edit_into
convolve_axis_into = _default.convolve_axis_into
critical_point_dtype = _default.critical_point_dtype
extrema_into = _default.extrema_into
hessian_at = _default.hessian_at
determinant = _default.determinant
trace = _default.trace
length = _default.length
surface_area = _default.surface_area
volume = _default.volume
draw_into = _default.draw_into
z_order = _default.z_order
sort_by_z_in_place = _default.sort_by_z_in_place
transform_in_place = _default.transform_in_place
intersect_lines_into = _default.intersect_lines_into
intersect_line_surface_into = _default.intersect_line_surface_into
intersect_surfaces_into = _default.intersect_surfaces_into

sobel2_into = _default.sobel2_into
gradient2_into = _default.gradient2_into
hessian2_into = _default.hessian2_into
box_into = _default.box_into
magnitude2_into = _default.magnitude2_into
squared_magnitude2_into = _default.squared_magnitude2_into
dot2_into = _default.dot2_into
project2_into = _default.project2_into
harris_response2_into = _default.harris_response2_into
forstner_response2_into = _default.forstner_response2_into
fast_extrema_into = _default.fast_extrema_into
scale_extrema_into = _default.scale_extrema_into
