/// Six independent entries of a symmetric 3 × 3 matrix or field of matrices.
///
/// Used for structure tensors, Hessians and general symmetric eigensystems.
///
/// The matrix rows are `[xx, xy, xz]`, `[xy, yy, yz]` and `[xz, yz, zz]`.
/// Each field can hold a scalar, a slice or a positioned [view](crate::ViewMut).
/// Kernels validate component lengths or regions before writing.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{linear_algebra::outer_product3_into, SymmetricMatrix3};
/// use chunkprocessing::keypoints::{tensor_response3_into, TensorResponse};
///
/// let mut t = SymmetricMatrix3 {
///     xx: [0.; 2], xy: [0.; 2], xz: [0.; 2],
///     yy: [0.; 2], yz: [0.; 2], zz: [0.; 2],
/// };
/// outer_product3_into([&[2., 1.], &[-3., 0.], &[5., 1.]], t.as_mut_slices())?;
/// assert_eq!(t.yz, [-15., 0.]);
/// let mut score = [0.; 2];
/// tensor_response3_into(t.as_slices(), TensorResponse::Forstner, &mut score)?;
/// assert_eq!(score, [0., 0.]); // Rank-one matrices have zero determinant.
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymmetricMatrix3<C> {
    /// X diagonal.
    pub xx: C,
    /// XY and YX.
    pub xy: C,
    /// XZ and ZX.
    pub xz: C,
    /// Y diagonal.
    pub yy: C,
    /// YZ and ZY.
    pub yz: C,
    /// Z diagonal.
    pub zz: C,
}

impl<C> SymmetricMatrix3<C> {
    /// Move components from an array ordered XX, XY, XZ, YY, YZ, ZZ.
    ///
    /// # Arguments
    ///
    /// * `[xx, xy, xz, yy, yz, zz]` — Unique upper triangle in row order. The lower triangle is
    ///   implied.
    pub fn from_upper_triangle([xx, xy, xz, yy, yz, zz]: [C; 6]) -> Self {
        Self {
            xx,
            xy,
            xz,
            yy,
            yz,
            zz,
        }
    }

    /// Move components into an array ordered XX, XY, XZ, YY, YZ, ZZ.
    pub fn into_upper_triangle(self) -> [C; 6] {
        [self.xx, self.xy, self.xz, self.yy, self.yz, self.zz]
    }

    /// Borrow each component as a read-only slice without copying samples.
    pub fn as_slices<T>(&self) -> SymmetricMatrix3<&[T]>
    where
        C: AsRef<[T]>,
    {
        SymmetricMatrix3 {
            xx: self.xx.as_ref(),
            xy: self.xy.as_ref(),
            xz: self.xz.as_ref(),
            yy: self.yy.as_ref(),
            yz: self.yz.as_ref(),
            zz: self.zz.as_ref(),
        }
    }

    /// Reborrow all six components for writing without copying samples.
    pub fn as_mut_slices<T>(&mut self) -> SymmetricMatrix3<&mut [T]>
    where
        C: AsMut<[T]>,
    {
        SymmetricMatrix3 {
            xx: self.xx.as_mut(),
            xy: self.xy.as_mut(),
            xz: self.xz.as_mut(),
            yy: self.yy.as_mut(),
            yz: self.yz.as_mut(),
            zz: self.zz.as_mut(),
        }
    }
}
