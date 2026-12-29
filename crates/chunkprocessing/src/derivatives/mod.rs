//! Differential operators for whole images, borrowed windows and individual planes.
//!
//! Use [`partial_into`] or [`partial_windowed_into`] for a partial derivative
//! along one axis with zero exterior.
//!
//! Use [`Operator`] to prepare a gradient, Hessian or structure tensor
//! eigensystem for a dense image. Its derivatives follow ZYX array order and
//! use nearest-edge extension. Direct stencils such as [`gradient_into`]
//! and [`hessian_into`] use Cartesian component order and explicit plane boundaries.
//!
//! Use [`structure_tensor_into`] for the six matrix fields or [`StructureTensor`]
//! to reuse coefficients and workspace across windows.
//!
//! Use [`gaussian_partial_into`] for a first partial or [`GaussianDerivative`]
//! to specify orders on several axes. These share the smoothing kernels
//! used by [`crate::convolution::Gaussian`].
mod centered4;
mod dense;
pub(super) mod finite_difference;
mod gaussian_derivative;
mod gaussian_integer_derivative;
pub(crate) mod sobel;
mod structure_tensor;

pub use crate::convolution::gaussian_options::GaussianDerivative;
pub use crate::types::scalar::OperatorSample;
pub use dense::{Kind, Method, Operator};
pub use finite_difference::{
    gradient_into, gradient_plane_into, gradient_plane_with_boundary_into, gradient_windowed_into,
    hessian_into, hessian_plane_into, hessian_plane_with_boundary_into, hessian_windowed_into,
    laplacian_into, laplacian_plane_into, laplacian_plane_with_boundary_into,
    laplacian_windowed_into, partial_into, partial_windowed_into,
};
pub use gaussian_derivative::{gaussian_derivative_into, gaussian_partial_into};
pub use gaussian_integer_derivative::{
    gaussian_derivative_workspace_bytes, gaussian_integer_derivative_into,
};
pub use sobel::{
    sobel_into, sobel_magnitude_into, sobel_wide_into, sobel_windowed_into, SobelSample, WideSobel,
};
pub use structure_tensor::{
    structure_tensor_into, structure_tensor_windowed_into, StructureTensor,
};
