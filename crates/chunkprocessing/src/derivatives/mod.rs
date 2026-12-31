//! Differential operators for whole images, borrowed windows and individual planes.
//!
//! Use [`partial_into`] or [`partial_windowed_into`] for a partial derivative
//! along one axis with zero exterior. Use [`Partial`] to reuse a stencil or select boundaries.
//!
//! Use [`Operator`] to prepare a gradient, Hessian or structure tensor
//! eigensystem for a dense image. Its derivatives follow ZYX array order and
//! use nearest-edge extension. Direct stencils such as [`gradient_into`]
//! and [`hessian_into`] use Cartesian component order and explicit plane boundaries.
//!
//! Use [`structure_tensor_into`] for three XY or six XYZ matrix fields or [`StructureTensor`]
//! to reuse coefficients and workspace across windows. Score a tensor with
//! [harris_response2_into] or [forstner_response2_into] in 2D and
//! [harris_response3_into] or [forstner_response3_into] in 3D. Score a 3D Hessian with
//! [hessian_response3_into]. Select extrema in the score field with [crate::geometry].
//!
//! Use [`GaussianPartial`] for first, higher or mixed partials of a Gaussian.
//! The filter shares the smoothing kernels of [`crate::convolution::Gaussian`].
mod centered4;
mod dense;
pub(super) mod finite_difference;
mod gaussian_derivative;
mod gaussian_integer_derivative;
mod response;
pub(crate) mod sobel;
mod spatial;
mod structure_tensor;
pub use spatial::{GradientField, Spatial, SymmetricField};

pub use crate::types::scalar::OperatorSample;
pub use dense::{Kind, Method, Operator};
pub use finite_difference::{
    gradient_into, gradient_plane_into, gradient_plane_with_boundary_into, gradient_windowed_into,
    hessian_into, hessian_plane_into, hessian_plane_with_boundary_into, hessian_windowed_into,
    laplacian_into, laplacian_plane_into, laplacian_plane_with_boundary_into,
    laplacian_windowed_into, partial_into, partial_windowed_into, Partial,
};
pub use gaussian_derivative::GaussianPartial;
pub use response::{
    forstner_response2_into, forstner_response3_into, harris_response2_into, harris_response3_into,
    hessian_response3_into, HessianResponse,
};
pub use sobel::{
    sobel_into, sobel_magnitude_into, sobel_wide_into, sobel_windowed_into, SobelSample, WideSobel,
};
pub use structure_tensor::{
    structure_tensor_into, structure_tensor_windowed_into, StructureTensor,
};
