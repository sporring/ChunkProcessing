//! Low-level, synchronous image processing on borrowed buffers.
//!
//! A [View] borrows one buffer for reading. A [ViewMut] borrows one for
//! writing. Use the short names for complete views. For example, call
//! [Gaussian::convolve] on a [View] or [Gaussian::convolve_windowed] on a [Window].
//! [Window::slabs] accepts a list
//! of consecutive allocations and [Window::grid] accepts a local table of
//! subvolumes. A [Window] distinguishes the global domain from the data
//! available for this call. Place the [ViewMut] at the global origin
//! of the output region. The caller retains the data and schedules calls.
//!
//! [Point2] and [Point3] name coordinates returned by [geometry].
//! [Vector2] and [Vector3] group independent XY and XYZ components for [linear_algebra].
//! See [color] for RGB channels and [types] for complex samples used by [fft].
//!
//! # Choosing a kernel
//!
//! - Use [View::clamp_into] to limit intensities and [View::stretch_into] to map a range and convert samples.
//! - Use [View::compare_into] for a complete image or [Window::compare_into] for a region.
//! - Use [morphology] for balls, rectangles, sparse footprints and extrema.
//!   For a radius of one, see [maximum_into] and [minimum_into].
//! - Use [convolve_into] for a complete YX or ZYX image, [convolve_windowed_into] for a window, [convolve_plane_into] for a
//!   borrowed [PlaneWindow] or [convolve_axis_plane_into] for one axis.
//!   For sampling-order coefficients use [correlate_into] or [correlate_windowed_into].
//!   See [ConvolutionSample] for weights and accumulator precision.
//! - Use [Gaussian::new] for separable smoothing or [median::median_into] for
//!   a median filter. Whole-image calls manage temporary storage. To reuse it,
//!   call [Gaussian::convolve_with_workspace] or [median::median_with_workspace_into].
//! - Use [derivatives] for gradients, Hessians and Sobel. Use [resampling] for resizing,
//!   coordinate maps, affine transforms and splines.
//! - Use [structure_tensor_into] for one structure tensor field or reuse
//!   [StructureTensor] and its scratch across calls.
//! - For a [SymmetricMatrix3], choose [SymmetricMatrix3::eigenvalues_into],
//!   [SymmetricMatrix3::eigenvector_into] or [SymmetricMatrix3::eigen_into]
//!   according to the outputs you need.
//! - For ordered replay, call [statistics::HistogramView::prepare_equalization] once and
//!   reuse the prefix with [statistics::HistogramView::equalize_prepared_dense_into].
//! - Enable the `fft` feature for `fft::forward_real_into` and other dense
//!   transforms. Use `fft::Plan` for repeated calls or separate axis passes.
//! - [morphology::label_into], [fft] and [StructureTensor] include algorithms with larger working
//!   sets. Review the individual operation before splitting the input.
//!
//! # A neighborhood across a seam
//!
//! A destination view selects the region to emit. Both input allocations
//! stay borrowed for the synchronous call, including at the seam.
//! ```
//! use chunkprocessing::{maximum_windowed_into, ImageError, Shape, View, ViewMut, Window};
//! # fn main() -> Result<(), ImageError> {
//! let parts = [
//!     View::new(&[1, 4, 2], Shape::new([3])?)?,
//!     View::new(&[9, 3], Shape::new([2])?)?.at([3])?,
//! ];
//! let src = Window::slabs(Shape::new([5])?, 0, &parts)?;
//! let mut result = [0; 2];
//! maximum_windowed_into(src, [true], ViewMut::new(&mut result, Shape::new([2])?)?.at([2])?)?;
//! assert_eq!(result, [9, 9]); // true
//! # Ok(())
//! # }
//! ```
#![forbid(unsafe_code)]

// CPU tuning: keep the original expression on other targets. On x86-64
// the closure must inline into its target context, including the hot loop.
// Eligibility is a compile-time type property, never a scan of the data.
macro_rules! cpu_kernel {
    ($dispatch:ident, $eligible:expr, $body:expr) => {{
        #[cfg(all(target_arch = "x86_64", feature = "cpu-dispatch"))]
        {
            if $eligible {
                chunkprocessing_cpu::$dispatch(
                    #[inline(always)]
                    || $body,
                )
            } else {
                $body
            }
        }
        #[cfg(not(all(target_arch = "x86_64", feature = "cpu-dispatch")))]
        {
            $body
        }
    }};
}

pub mod color;
pub mod convolution;
pub mod derivatives;
pub mod fft;
pub mod geometry;
pub mod linear_algebra;
pub mod median;
pub mod morphology;
pub mod noise;
pub mod registration;
pub mod resampling;
pub mod statistics;
pub mod types;

use types::{binary, region, view, wide};
pub use types::{
    Affine2, Affine3, BinaryPlaneWindow, BinaryView, BinaryViewMut, Boundary, Comparison, Curve,
    Halo, ImageError, Line, Matrix2, Matrix3, OrderedSample, PlaneWindow, Point2, Point3,
    RankOutput, Region, Scalar, Shape, SurfaceMesh, SymmetricMatrix2, SymmetricMatrix3, Triangle,
    Vector2, Vector3, View, ViewMut, Window,
};

pub use convolution::{
    convolve_axis_into, convolve_axis_plane_into, convolve_axis_windowed_into, convolve_into,
    convolve_plane_into, convolve_windowed_into, convolve_xy_plane_into, correlate_into,
    correlate_wide_into, correlate_wide_windowed_into, correlate_windowed_into, gaussian_into,
    gaussian_windowed_into, Axis, ConvolutionSample, Gaussian, GaussianNumerics, GaussianPass,
    GaussianSupport, Kernel, PassOrder, Precision, Rounding,
};
pub use derivatives::{structure_tensor_into, structure_tensor_windowed_into, StructureTensor};
pub use morphology::{
    extrema_output_into, extrema_output_windowed_into, maximum_into, maximum_windowed_into,
    minimum_into, minimum_windowed_into, Ball, BallPass, BinaryDifference, BinaryFilter, BinaryOp,
};
