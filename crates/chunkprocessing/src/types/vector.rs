use super::{region::Result, ImageError};

/// Components in Cartesian order `[x, y, z]`, independent of spatial indexing.
///
/// For a gradient field, pass `[dx, dy, dz]`. Use the same `[z, y, x]`
/// index in each component volume to read the vector at one voxel.
///
/// Use `Vector3<f32>` for one vector, `Vector3<&[f32]>` for three borrowed
/// component buffers or `Vector3<ViewMut<f32, 3>>` for a gradient destination.
/// This is an array. The kernel checks the lengths or positions of the
/// components, which can come from independent allocations.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{linear_algebra::magnitude_into, Vector3};
/// let field: Vector3<&[f32]> = [&[3., 0.], &[4., 0.], &[0., 2.]];
/// let mut lengths = [0.; 2];
/// magnitude_into(field, &mut lengths)?;
/// assert_eq!(lengths, [5., 2.]);
/// # Ok(())
/// # }
/// ```
pub type Vector3<C> = [C; 3];

pub(crate) fn check_lengths<const N: usize>(expected: usize, lengths: [usize; N]) -> Result<()> {
    if lengths == [expected; N] {
        Ok(())
    } else {
        Err(ImageError::Buffer)
    }
}
