/// A symmetric 3 × 3 matrix uses Cartesian XYZ order for rows and columns.
/// It stores just the upper triangle, so `xy` also gives the value at `yx`.
///
/// `C` is the type of each component, such as `xx` or `xy`. For one
/// matrix, `C` can be a single number such as `f64`.
///
/// ```
/// use chunkprocessing::SymmetricMatrix3;
///
/// // One real matrix with rows [4, 1, 2], [1, 5, 3] and [2, 3, 6].
/// let matrix = SymmetricMatrix3::<f64> {
///     xx: 4., xy: 1., xz: 2.,
///             yy: 5., yz: 3.,
///                     zz: 6.,
/// };
/// assert_eq!(matrix.into_array(), [4., 1., 2., 5., 3., 6.]);
/// ```
///
/// For a field of matrices, `C` can be a buffer such as `Vec<f32>`.
/// Each buffer holds one component across all voxels. For example,
/// `xy[i]` is the XY entry of the matrix at voxel `i`. Component
/// volumes share the same `[z, y, x]` spatial indexing. Use
/// [Self::as_slices] or [Self::as_mut_slices] to lend the six buffers
/// to a kernel without copying them.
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
    /// Build a symmetric matrix from its upper triangle, read row by row.
    ///
    /// # Arguments
    ///
    /// * `entries` — Six components in the order `[xx, xy, xz, yy, yz, zz]`.
    ///   Symmetry supplies the remaining three entries.
    ///
    /// ```
    /// use chunkprocessing::SymmetricMatrix3;
    ///
    /// let matrix = SymmetricMatrix3::from_array([4., 1., 2., 5., 3., 6.]);
    /// assert_eq!(matrix.yz, 3.);
    /// ```
    pub fn from_array(entries: [C; 6]) -> Self {
        let [xx, xy, xz, yy, yz, zz] = entries;
        Self {
            xx,
            xy,
            xz,
            yy,
            yz,
            zz,
        }
    }

    /// Return the upper triangle in the order `[xx, xy, xz, yy, yz, zz]`.
    /// This reverses [Self::from_array] without copying borrowed samples.
    pub fn into_array(self) -> [C; 6] {
        [self.xx, self.xy, self.xz, self.yy, self.yz, self.zz]
    }

    /// Return a matrix field that borrows all six component buffers for reading.
    ///
    /// A Rust slice `&[T]` gives access to a contiguous sequence of samples
    /// and its length. Here `C` is the buffer type and `T` is the type of one
    /// sample. The bound `C: AsRef<[T]>` means the buffer can provide such a
    /// slice. This lets one kernel read arrays, vectors and existing slices
    /// without allocating or copying samples.
    ///
    /// ```
    /// use chunkprocessing::SymmetricMatrix3;
    ///
    /// const VOXELS: usize = 2;
    /// let mut field = SymmetricMatrix3::from_array([[0.0f32; VOXELS]; 6]);
    /// field.xy = [1., 3.];
    /// let input = field.as_slices(); // C is [f32; VOXELS], T is f32.
    /// let xy: &[f32] = input.xy;
    /// assert_eq!(xy, &[1., 3.]);
    /// assert_eq!(xy.as_ptr(), field.xy.as_ptr());
    /// ```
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

    /// Return a matrix field that borrows all six component buffers for writing.
    ///
    /// `C: AsMut<[T]>` means each buffer of type `C` can provide an exclusive
    /// slice `&mut [T]` of samples of type `T`. A kernel writes directly into
    /// the original buffers. Once the writable borrow ends, you can read the
    /// results through [Self::as_slices] without allocating or copying samples.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{linear_algebra::outer_product3_into, SymmetricMatrix3};
    /// use chunkprocessing::keypoints::{tensor_response3_into, TensorResponse};
    ///
    /// // Two voxels, each with its own XYZ vector and resulting matrix.
    /// const VOXELS: usize = 2;
    /// let mut t = SymmetricMatrix3 {
    ///     xx: [0.; VOXELS], xy: [0.; VOXELS], xz: [0.; VOXELS],
    ///     yy: [0.; VOXELS], yz: [0.; VOXELS], zz: [0.; VOXELS],
    /// };
    /// let output: SymmetricMatrix3<&mut [f32]> = t.as_mut_slices();
    /// outer_product3_into([&[2., 1.], &[-3., 0.], &[5., 1.]], output)?;
    /// assert_eq!(t.yz, [-15., 0.]);
    /// let mut score = [0.; VOXELS];
    /// tensor_response3_into(t.as_slices(), TensorResponse::Forstner, &mut score)?;
    /// assert_eq!(score, [0., 0.]); // Rank-one matrices have zero determinant.
    /// # Ok(())
    /// # }
    /// ```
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
