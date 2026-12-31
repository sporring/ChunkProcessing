use super::{SymmetricMatrix2, SymmetricMatrix3};

/// Three XYZ rows of a general 3×3 matrix or field of matrices.
/// Row i determines output component i when multiplying a column vector.
/// The array can hold numbers or nine independently borrowed slices.
/// Use [Self::trace] or [Self::determinant] for scalar entries. Their
/// `_into` forms take a field and fill a caller-owned slice of results.
/// A [SymmetricMatrix3] can be expanded with `Matrix3::from(symmetric)`.
///
/// ```
/// use chunkprocessing::{linear_algebra::Transform, Matrix3, Point3};
/// let rotation = Matrix3([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]);
/// let mut point = Point3 { x: 2., y: 1., z: 3. };
/// point.transform_in_place(rotation);
/// assert_eq!(point.xyz(), [-1., 2., 3.]); // true
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Matrix3<C>(pub [[C; 3]; 3]);

impl<C> std::ops::Index<usize> for Matrix3<C> {
    type Output = [C; 3];
    fn index(&self, row: usize) -> &Self::Output {
        &self.0[row]
    }
}

impl<T: Copy> From<SymmetricMatrix3<T>> for Matrix3<T> {
    fn from(m: SymmetricMatrix3<T>) -> Self {
        let [a, b, c, d, e, f] = m.into_array();
        Self([[a, b, c], [b, d, e], [c, e, f]])
    }
}

/// Two XY rows of a general 2×2 matrix. Each row gives one output
/// coordinate of a linear map. Use four borrowed slices for a matrix field.
///
/// ```
/// use chunkprocessing::{linear_algebra::Transform, Matrix2, Point2};
/// let rotation = Matrix2([[0., -1.], [1., 0.]]);
/// let mut p = Point2 { x: 2., y: 1. };
/// p.transform_in_place(rotation.with_translation([3., 0.]));
/// assert_eq!(p.xy(), [2., 2.]); // true
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Matrix2<C>(pub [[C; 2]; 2]);

impl<C> std::ops::Index<usize> for Matrix2<C> {
    type Output = [C; 2];
    fn index(&self, row: usize) -> &Self::Output {
        &self.0[row]
    }
}

impl<T: Copy> From<SymmetricMatrix2<T>> for Matrix2<T> {
    fn from(m: SymmetricMatrix2<T>) -> Self {
        let [a, b, c] = m.into_array();
        Self([[a, b], [b, c]])
    }
}
