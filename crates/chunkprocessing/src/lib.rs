//! Low-level, synchronous image processing on borrowed buffers.
//!
//! A [View] borrows one buffer for reading. A [ViewMut] borrows one for
//! writing. Use the short names for complete views. For example, call
//! [Gaussian::apply] on a [View] or [Gaussian::apply_windowed] on a [Window].
//! [Window::slabs] accepts a list
//! of consecutive allocations and [Window::grid] accepts a local table of
//! subvolumes. A [Window] distinguishes the global domain from the data
//! available for this call. Place the [ViewMut] at the global origin
//! of the output region. The caller retains the data and schedules calls.
//!
//! # Choosing a kernel
//!
//! - Use [threshold_into] for a complete view or [threshold_windowed_into] for a region.
//! - Use [maximum_into], [minimum_into] and [filters] for local operations.
//! - Use [convolve_into] for a volume, [convolve_windowed_into] for a window, [convolve_plane_into] for a
//!   borrowed [PlaneWindow] or [convolve_axis_plane_into] for one axis.
//!   See [ConvolutionSample] for weights and accumulator precision.
//! - Choose [GaussianMode] explicitly for [gaussian_into]. Query
//!   [Gaussian::workspace_len] or [filters::median_scratch_len_for] before
//!   renting scratch. Both return element counts.
//! - [array_filters] and [sampling] provide dense array operations.
//! - Use [structure_tensor_into] for one structure tensor field or reuse
//!   [StructureTensor] and its scratch across calls.
//! - For a [SymmetricMatrix3], choose [tensor::symmetric_eigenvalues3_into],
//!   [tensor::symmetric_eigenvector3_into] or [tensor::symmetric_eigensystem3_into]
//!   according to the outputs you need.
//! - For ordered replay, call [equalization::prepare_equalization] once and
//!   reuse the prefix with [equalization::equalize_prepared_dense_into].
//! - Enable the `fft` feature for `fft::forward_real_into` and other dense
//!   transforms. Use `fft::Plan` for repeated calls or separate axis passes.
//! - [objects], [spectra] and [tensor] include algorithms with larger working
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
//!     View::new(&[1, 4, 2], [3])?,
//!     View::new(&[9, 3], [2])?.at([3])?,
//! ];
//! let src = Window::slabs(Shape::new([5])?, 0, &parts)?;
//! let mut result = [0; 2];
//! maximum_windowed_into(src, [true], ViewMut::new(&mut result, [2])?.at([2])?)?;
//! assert_eq!(result, [9, 9]);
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

pub mod array_filters;
mod axis;
mod binary;
mod binary_morphology;
pub mod components;
mod convolution;
pub mod equalization;
#[cfg(feature = "fft")]
pub mod fft;
pub mod filters;
mod gaussian;
pub mod geometry;
pub mod intensity;
pub mod keypoints;
pub mod noise;
pub mod objects;
mod plane_window;
pub mod reductions;
pub use plane_window::PlaneWindow;
mod region;
pub mod registration;
pub mod sampling;
mod scalar;
pub use scalar::{OrderedSample, RankStorage, Scalar};
mod wide;
pub use wide::Integer64;
pub mod spectra;
pub mod tensor;
mod volume;
pub use tensor::{
    structure_tensor_into, structure_tensor_windowed_into, StructureTensor, SymmetricMatrix3,
};
pub use volume::{
    convolve_axis_into, convolve_into, correlate_wide_into, extrema_output_into, gaussian_into,
    maximum_into, minimum_into, threshold_into,
};
mod threshold;
mod view;
mod window;

pub use axis::{
    axis_input_range, convolve_axis_plane_into, convolve_xy_plane_into, Axis, PlaneBoundary,
    MAX_AXIS_TAPS,
};
pub use binary::{BinaryView, BinaryViewMut};
pub use binary_morphology::{
    Ball, BallPass, BinaryContrast, BinaryFilter, BinaryOp, MorphologyError,
};
pub use convolution::{
    convolve_axis_windowed_into, convolve_plane_into, convolve_windowed_into,
    correlate_wide_windowed_into, ConvolutionError, ConvolutionSample,
};
pub use gaussian::{gaussian_windowed_into, Gaussian, GaussianMode, GaussianPass};
pub use region::{Boundary, Halo, ImageError, Region, Shape};
pub use threshold::Comparison;
pub use view::{View, ViewMut};
pub use window::{
    extrema_output_windowed_into, maximum_windowed_into, minimum_windowed_into,
    threshold_windowed_into, Window,
};

fn filled<T: Clone>(n: usize, value: T) -> region::Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| ImageError::Workspace)?;
    v.resize(n, value);
    Ok(v)
}
