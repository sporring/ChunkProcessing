use super::{check_lengths, Matrix3, Result, SymmetricMatrix3};
use crate::{Matrix2, SymmetricMatrix2};

impl<T: Copy + Into<f64>> Matrix2<T> {
    /// Compute the signed area scale in Float64, assuming representable products.
    pub fn determinant(self) -> f64 {
        let [[a, b], [c, d]] = self.0.map(|row| row.map(Into::into));
        a * d - b * c
    }

    /// Sum the X and Y diagonal entries in Float64.
    pub fn trace(self) -> f64 {
        self[0][0].into() + self[1][1].into()
    }
}

impl<T: Copy + Into<f64>> Matrix3<T> {
    /// Compute the signed volume scale of a Cartesian map in Float64.
    /// The cofactor expansion assumes representable products and sums.
    #[inline]
    pub fn determinant(self) -> f64 {
        let [[a, b, c], [d, e, f], [g, h, i]] = self.0.map(|r| r.map(Into::into));
        c.mul_add(
            d * h - e * g,
            (-b).mul_add(d * i - f * g, a * (e * i - f * h)),
        )
    }

    /// Sum the three diagonal entries in Float64.
    #[inline]
    pub fn trace(self) -> f64 {
        (self[0][0].into() + self[1][1].into()) + self[2][2].into()
    }
}

// Keep field validation and traversal identical across dimensions.
// Only the diagonal is read when computing the trace.
macro_rules! measurements {
    ($matrix:ident, $symmetric:ident, $n:literal) => {
        impl<T: Copy + Into<f64>> $symmetric<T> {
            /// Compute the signed determinant of one symmetric matrix in Float64.
            #[inline]
            pub fn determinant(self) -> f64 {
                $matrix::from(self).determinant()
            }

            /// Sum the diagonal entries in Float64. For a Hessian this is the Laplacian.
            #[inline]
            pub fn trace(self) -> f64 {
                $matrix::from(self).trace()
            }
        }

        impl<T: Copy + Into<f64>> $matrix<&[T]> {
            fn validate(self, n: usize) -> Result<()> {
                for row in self.0 {
                    check_lengths(n, row.map(<[T]>::len))?;
                }
                Ok(())
            }

            /// Write one signed determinant per matrix without a temporary field.
            ///
            /// * `dst` — One Float64 per position. All component slices must match its length.
            pub fn determinant_into(self, dst: &mut [f64]) -> Result<()> {
                self.validate(dst.len())?;
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = $matrix(self.0.map(|row| row.map(|s| s[i]))).determinant();
                }
                Ok(())
            }

            /// Sum the diagonals across a field of matrices.
            ///
            /// * `dst` — One Float64 per position. All component slices must match its length.
            pub fn trace_into(self, dst: &mut [f64]) -> Result<()> {
                self.validate(dst.len())?;
                for (i, d) in dst.iter_mut().enumerate() {
                    let mut sum: f64 = self[0][0][i].into();
                    for j in 1..$n {
                        sum += self[j][j][i].into();
                    }
                    *d = sum;
                }
                Ok(())
            }
        }

        impl<T: Copy + Into<f64>> $symmetric<&[T]> {
            /// Write one signed determinant per symmetric matrix.
            ///
            /// * `dst` — One Float64 per position. All component slices must match its length.
            pub fn determinant_into(self, dst: &mut [f64]) -> Result<()> {
                $matrix::from(self).determinant_into(dst)
            }

            /// Write the trace at each position, for example to recover the Laplacian from Hessians.
            ///
            /// * `dst` — One Float64 per position. All component slices must match its length.
            pub fn trace_into(self, dst: &mut [f64]) -> Result<()> {
                $matrix::from(self).trace_into(dst)
            }
        }
    };
}
measurements!(Matrix2, SymmetricMatrix2, 2);
measurements!(Matrix3, SymmetricMatrix3, 3);
