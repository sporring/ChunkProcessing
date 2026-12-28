//! Shared storage, coordinates, vector and matrix fields, complex samples and scalar policies.
pub(crate) mod binary;
mod boundary;
mod complex;
mod plane_window;
pub(crate) mod region;
mod scalar;
mod symmetric_matrix;
mod vector;
pub(crate) mod view;
pub(crate) mod wide;
mod window;

pub use binary::{BinaryView, BinaryViewMut};
pub use boundary::Mode;
pub use complex::Complex;
#[cfg(feature = "fft")]
pub use complex::Complex32;
pub use plane_window::PlaneWindow;
pub use region::{Boundary, Halo, ImageError, Region, Shape};
pub use scalar::{OrderedSample, RankStorage, Scalar};
pub use symmetric_matrix::SymmetricMatrix3;
pub(crate) use vector::check_lengths;
pub use vector::Vector3;
pub use view::{View, ViewMut};
pub use wide::Integer64;
pub use window::Window;

// Reserve before initializing so an unrepresentable or unavailable workspace
// is reported to the caller before any element is written.
pub(crate) fn filled<T: Clone>(n: usize, value: T) -> region::Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| ImageError::Workspace)?;
    v.resize(n, value);
    Ok(v)
}
