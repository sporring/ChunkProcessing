//! Shared storage, coordinates, vector and matrix fields, complex samples and scalar policies.
//!
//! Work directly on [View] and [BinaryView] for pointwise operations.
//! Use [View::clamp_into] to limit intensities or [View::stretch_into] to
//! rescale and convert them. [BinaryView::stretch_into] assigns numeric
//! intensities to background and foreground without expanding a packed mask.
mod affine;
mod arithmetic;
pub(crate) mod binary;
mod boundary;
mod complex;
mod conversion;
mod line;
mod mask;
mod matrix;
mod plane_window;
mod point;
mod pointwise;
pub(crate) mod region;
pub(crate) mod scalar;
mod symmetric_matrix;
mod threshold;
mod transform;
mod triangle;
mod vector;
pub(crate) mod view;
pub(crate) mod wide;
mod window;

pub use affine::{Affine2, Affine3};
#[doc(hidden)]
pub use binary::Mask;
pub use binary::{BinaryView, BinaryViewMut, ComparisonOperand};
pub use boundary::Boundary;
pub use complex::{
    complex_from_cartesian_into, complex_from_polar_into, Complex, Complex32, Complex64,
};
pub use conversion::SaturatingFrom;
pub use line::{Curve, Line};
pub use matrix::{Matrix2, Matrix3};
pub(crate) use plane_window::BinaryPlanes;
pub use plane_window::{BinaryPlaneWindow, PlaneWindow};
pub use point::{Point2, Point3};
pub use pointwise::{Arithmetic, Comparison, Logic, Operand, Unary};
pub use region::{Halo, ImageError, Region, Shape};
pub use scalar::{OrderedSample, RankOutput, Scalar};
pub(crate) use scalar::{Round, Store};
pub use symmetric_matrix::{SymmetricMatrix2, SymmetricMatrix3};
pub use triangle::{SurfaceMesh, Triangle};
pub(crate) use vector::check_lengths;
pub use vector::{Vector2, Vector3};
pub use view::{View, ViewMut};
pub use window::Window;

// Reserve before initializing so an unrepresentable or unavailable workspace
// is reported to the caller before any element is written.
pub(crate) fn filled<T: Clone>(n: usize, value: T) -> region::Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| ImageError::Workspace)?;
    v.resize(n, value);
    Ok(v)
}
