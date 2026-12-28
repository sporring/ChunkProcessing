//! Spatial filters. Axis indices use ZYX order.
//! Use [Mode] for dense boundary rules. [Gaussian] and [Convolution] also
//! accept borrowed windows and caller-owned scratch. For structuring elements
//! and footprint ranks, see [crate::morphology].
use crate::{region::Result, Shape};

pub mod convolution;
pub mod derivative;
pub mod gaussian;
pub mod median;

pub use boundary::Mode;
pub use convolution::Convolution;
pub use derivative::{
    sobel_into, sobel_magnitude_into, sobel_saturating_into, sobel_wide_into, sobel_windowed_into,
    SobelSample, WideSobel,
};
pub use derivative::{Analysis, AnalysisSample, Kind, Method};
pub use gaussian::{
    box_filter, gaussian_derivative_into, gaussian_derivative_workspace_bytes,
    gaussian_integer_derivative_into, gaussian_into, gaussian_lines_into, gaussian_partial_into,
    gaussian_propagate_into, gaussian_windowed_into, gaussian_with_boundary_into, Derivative,
    Gaussian, GaussianOptions, GaussianPass, GaussianSupport, PassOrder, Precision, Rounding,
};

pub use derivative::{
    derivative_into, derivative_windowed_into, gradient_into, gradient_plane_into,
    gradient_plane_with_boundary_into, gradient_windowed_into, hessian_into, hessian_plane_into,
    hessian_plane_with_boundary_into, hessian_windowed_into, laplacian_into, laplacian_plane_into,
    laplacian_plane_with_boundary_into, laplacian_windowed_into,
};
pub use median::{
    median_into, median_output_into, median_output_windowed_into, median_plane_into,
    median_preferred_scratch_len, median_scratch_len, median_scratch_len_for, median_windowed_into,
    median_with_boundary_into, median_with_boundary_windowed_into, MedianOutput, MedianSample,
};

pub(crate) fn dimensions(shape: Shape<3>) -> Result<[usize; 3]> {
    shape.elements()?;
    Ok(shape.extents().map(|n| n as usize))
}

pub(crate) mod boundary {
    /// How to read samples outside the physical array.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum Mode {
        /// Reflect and repeat the edge sample.
        Reflect,
        /// Reflect about the edge sample without repeating it.
        Mirror,
        /// Clamp each coordinate to the nearest valid index.
        Nearest,
        /// Repeat periodically along this axis.
        Wrap,
        /// Supply the configured constant for exterior samples.
        Constant,
    }

    impl Mode {
        #[inline]
        pub(crate) fn shift(self, p: usize, delta: i64, len: usize) -> Option<usize> {
            if let Some(q) = isize::try_from(delta)
                .ok()
                .and_then(|d| p.checked_add_signed(d))
                .filter(|&q| q < len)
            {
                return Some(q);
            }
            let q = p as i128 + delta as i128;
            let n = len as i128;
            Some(match self {
                Self::Constant => return None,
                Self::Nearest => q.clamp(0, n - 1),
                Self::Wrap => q.rem_euclid(n),
                Self::Mirror if len == 1 => 0,
                Self::Reflect | Self::Mirror => {
                    let period = 2 * (n - i128::from(self == Self::Mirror));
                    let i = q.rem_euclid(period);
                    i.min(period - i - i128::from(self == Self::Reflect))
                }
            } as usize)
        }
    }
}
