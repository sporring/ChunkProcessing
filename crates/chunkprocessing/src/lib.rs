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

mod binary_morphology;
mod convolution;
mod gaussian;
mod region;
mod threshold;
mod view;
mod window;

pub use binary_morphology::{binary_lines, BinaryLine, BinaryOp, MorphologyError};
pub use convolution::{
    convolve_f32_plane_into, convolve_into, convolve_u16_plane_into, ConvolutionError,
};
pub use gaussian::{Gaussian, GaussianMode};
pub use region::{Boundary, Halo, ImageError, Region, Shape};
pub use threshold::{threshold_into, Comparison, LengthMismatch};
pub use view::{ImageView, ImageViewMut};
pub use window::{maximum_into, threshold_window_into, Window};
