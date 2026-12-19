//! Experimental borrowed-buffer CPU operations. No FFI or commitment to a public ABI.
#![forbid(unsafe_code)]

mod binary_morphology;
mod convolution;
mod threshold;
pub use binary_morphology::{binary_lines, BinaryLine, BinaryOp, MorphologyError};
pub use convolution::{convolve_f32_plane_into, ConvolutionError};
pub use threshold::{threshold_into, Comparison, LengthMismatch};
