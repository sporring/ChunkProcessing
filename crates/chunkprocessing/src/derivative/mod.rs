//! Derivatives for whole arrays, borrowed windows and individual planes.
//! Dense plans use ZYX order and nearest-edge extension. The finite
//! difference entry points retain their own axis and boundary conventions.
mod centered4;
mod dense;
pub(super) mod finite_difference;
pub(crate) mod sobel;

pub use dense::{Analysis, AnalysisSample, Kind, Method};
pub use finite_difference::{
    derivative_into, derivative_windowed_into, gradient_into, gradient_plane_into,
    gradient_plane_with_boundary_into, gradient_windowed_into, hessian_into, hessian_plane_into,
    hessian_plane_with_boundary_into, hessian_windowed_into, laplacian_into, laplacian_plane_into,
    laplacian_plane_with_boundary_into, laplacian_windowed_into,
};
pub use sobel::{
    sobel_into, sobel_magnitude_into, sobel_saturating_into, sobel_wide_into, sobel_windowed_into,
    SobelSample, WideSobel,
};
