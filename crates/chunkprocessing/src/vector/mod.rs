//! Packed RGB and independently owned components, in spatial sample order.
use crate::{region::Result, ImageError};

pub mod linear_algebra;
pub mod rgb;

pub use linear_algebra::{
    angle_into, cross_into, dot_into, magnitude_into, outer_product3_into, project_into,
    squared_magnitude_into,
};
pub use rgb::{join_rgb_into, map_rgb_into, rgb_scale_into, split_rgb_into};

pub(crate) fn check_lengths<const N: usize>(expected: usize, lengths: [usize; N]) -> Result<()> {
    if lengths == [expected; N] {
        Ok(())
    } else {
        Err(ImageError::Buffer)
    }
}
