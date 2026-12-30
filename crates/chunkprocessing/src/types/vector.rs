use super::{region::Result, ImageError};

/// Components in Cartesian order `[x, y, z]`, independent of spatial indexing.
///
/// For a gradient field, pass `Vector3([dx, dy, dz])`. Use the same `[z, y, x]`
/// index in each component volume to read the vector at one voxel.
///
/// Use `Vector3<f32>` for one vector, `Vector3<&[f32]>` for three borrowed
/// component buffers or `Vector3<ViewMut<f32, 3>>` for a gradient destination.
/// The wrapper has the same layout as its array. The kernel checks the lengths or positions of the
/// components, which can come from independent allocations.
///
/// Call [Self::as_slices] to get a borrowed field. Magnitudes, angles, projection
/// and products with a fixed reference operate on `Vector3<&[f32]>`.
/// [Self::cross_fields_into] also supports two Float64 fields.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::Vector3;
/// let field = Vector3([[3., 0.], [4., 0.], [0., 2.]]);
/// let mut lengths = [0.; 2];
/// field.as_slices().magnitude_into(&mut lengths)?;
/// assert_eq!(lengths, [5., 2.]); // true
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Vector3<C>(pub [C; 3]);

impl<C> Vector3<C> {
    /// Borrow the X, Y and Z component buffers without copying any samples.
    pub fn as_slices<T>(&self) -> Vector3<&[T]>
    where
        C: AsRef<[T]>,
    {
        Vector3(self.0.each_ref().map(AsRef::as_ref))
    }

    /// Lend the three component buffers to a kernel as independent writable slices.
    pub fn as_mut_slices<T>(&mut self) -> Vector3<&mut [T]>
    where
        C: AsMut<[T]>,
    {
        Vector3(self.0.each_mut().map(AsMut::as_mut))
    }
}
impl<C> From<Vector3<C>> for [C; 3] {
    fn from(v: Vector3<C>) -> Self {
        v.0
    }
}

pub(crate) fn check_lengths<const N: usize>(expected: usize, lengths: [usize; N]) -> Result<()> {
    if lengths == [expected; N] {
        Ok(())
    } else {
        Err(ImageError::Buffer)
    }
}
