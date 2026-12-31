//! Map global output coordinates into borrowed input regions.
//!
//! [resize_into] and [resize_windowed_into] align endpoints. For explicit
//! XY spacing use [resample_plane_into] or [resize_pair_into]. Use [resample_into]
//! with a [Mapping] and [Options] to choose coordinates and exterior rules.
//! [Spline] prefilters and evaluates higher-order interpolation.
//!
//! Dense sampling takes contiguous zero-origin views in array-axis order.
//! [resample_strided_into] accepts explicit extents and pitches for
//! interleaved source channels.
mod affine;
mod coordinates;
mod crop;
mod integer64;
mod interpolation;
mod resize;
mod spline;

pub use affine::{
    affine_into, affine_plane_into, affine_windowed_into, euler_plane_into, EulerPlane,
};
pub use coordinates::{
    float_bounds, resample_into, resample_strided_into, Exterior, FloatSample, Mapping, Options,
    SamplingPixel,
};
pub use crop::{crop_into, crop_windowed_into};
pub use interpolation::Interpolation;
pub use resize::{resample_plane_into, resize_into, resize_pair_into, resize_windowed_into};
pub use spline::Spline;

pub(crate) mod hessian;
