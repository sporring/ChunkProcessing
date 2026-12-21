//! Experimental borrowed-buffer CPU operations. No FFI or commitment to a public ABI.
//!
//! A destination view selects the region to emit. Both input allocations
//! stay borrowed for the synchronous call, including at the seam.
//! ```
//! use chunkprocessing::{maximum_into, ImageError, ImageView, ImageViewMut, Shape, Window};
//! # fn main() -> Result<(), ImageError> {
//! let parts = [
//!     ImageView::new(&[1, 4, 2], [3])?,
//!     ImageView::new(&[9, 3], [2])?.at([3])?,
//! ];
//! let src = Window::slabs(Shape::new([5])?, 0, &parts)?;
//! let mut result = [0; 2];
//! maximum_into(src, [true], ImageViewMut::new(&mut result, [2])?.at([2])?)?;
//! assert_eq!(result, [9, 9]);
//! # Ok(())
//! # }
//! ```
#![forbid(unsafe_code)]

pub mod array_filters;
mod axis;
mod binary_morphology;
pub mod components;
mod convolution;
pub mod equalization;
pub mod filters;
mod gaussian;
pub mod geometry;
pub mod intensity;
pub mod keypoints;
pub mod noise;
pub mod objects;
pub mod reductions;
mod region;
pub mod registration;
pub mod sampling;
mod scalar;
pub use scalar::{RankStorage, Scalar};
pub mod spectra;
pub mod tensor;
mod threshold;
mod view;
mod window;

pub use axis::{
    axis_input_range, convolve_axis_plane_into, convolve_xy_plane_into, Axis, PlaneBoundary,
    MAX_AXIS_TAPS,
};
pub use binary_morphology::{
    binary_branches, binary_lines, binary_plan, BinaryContrast, BinaryFilter, BinaryLine, BinaryOp,
    MorphologyError,
};
pub use convolution::{
    convolve_f32_plane_into, convolve_integer_plane_into, convolve_into, convolve_u16_plane_into,
    correlate_wide_into, ConvolutionError,
};
pub use gaussian::{Gaussian, GaussianMode, GaussianPass};
pub use region::{Boundary, Halo, ImageError, Region, Shape};
pub use threshold::{threshold_into, Comparison, LengthMismatch};
pub use view::{ImageView, ImageViewMut};
pub use window::{extrema_output_into, maximum_into, minimum_into, threshold_window_into, Window};

fn filled<T: Clone>(n: usize, value: T) -> region::Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| ImageError::Workspace)?;
    v.resize(n, value);
    Ok(v)
}
