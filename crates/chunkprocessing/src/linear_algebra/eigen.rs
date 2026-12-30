use crate::{region::Result, ImageError, Matrix2, Matrix3, SymmetricMatrix2, SymmetricMatrix3};

impl SymmetricMatrix3<f64> {
    /// Compute eigenvalues and eigenvectors of a real symmetric three-by-three matrix.
    ///
    /// Return eigenvalues in descending algebraic order and their corresponding
    /// unit eigenvectors as rows. The direction within a repeated eigenspace
    /// is not unique. Nonfinite entries return [ImageError::Kernel]. For many
    /// independent Float32 samples use [SymmetricMatrix3::eigen_into].
    pub fn eigen(self) -> Result<([f64; 3], Matrix3<f64>)> {
        solve3(self.into_array(), |x| x.hypot(1.)).map(|(values, rows)| (values, Matrix3(rows)))
    }
}

// The critical-point classifier needs only the eigenvalues.
pub(crate) fn eigenvalues3(matrix: SymmetricMatrix3<f64>) -> Result<[f64; 3]> {
    let [a, b, c, d, e, f] = matrix.into_array();
    let mut values = [0.; 3];
    jacobi::<false>(
        &mut [a, b, c, b, d, e, c, e, f],
        &mut values,
        &mut [],
        |x| x.hypot(1.),
    )?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(ImageError::Kernel);
    }
    Ok(values)
}

// CPU numerics: the dense tensor and batched 3x3 paths use this specialization.
// After scaling a 3x3 matrix, |a_ii| <= 3 under orthogonal rotations.
// The off-diagonal cutoff bounds |tau| below 4e15, and |t| <= 1.
// Thus neither norm needs the overflow handling of a general hypot.
pub(crate) fn dense_eigen3(matrix: [f64; 6]) -> Result<([f64; 3], [[f64; 3]; 3])> {
    solve3(matrix, |x| x.mul_add(x, 1.).sqrt())
}

fn solve3(
    [a, b, c, d, e, f]: [f64; 6],
    norm: impl Fn(f64) -> f64,
) -> Result<([f64; 3], [[f64; 3]; 3])> {
    let mut values = [0.; 3];
    let mut vectors = [[0.; 3]; 3];
    jacobi::<true>(
        &mut [a, b, c, b, d, e, c, e, f],
        &mut values,
        vectors.as_flattened_mut(),
        norm,
    )?;
    Ok((values, vectors))
}

// Cyclic symmetric Jacobi rotations. Rotate eigenvector rows in place.
#[inline]
pub(super) fn jacobi<const VECTORS: bool>(
    a: &mut [f64],
    values: &mut [f64],
    rows: &mut [f64],
    norm: impl Fn(f64) -> f64,
) -> Result<()> {
    let n = values.len();
    if a.iter().any(|x| !x.is_finite()) {
        return Err(ImageError::Kernel);
    }
    let scale = a.iter().fold(0f64, |m, v| m.max(v.abs()));
    if scale > 0. {
        for x in &mut *a {
            *x /= scale;
        }
    }
    if VECTORS {
        rows.fill(0.);
        for i in 0..n {
            rows[i * n + i] = 1.;
        }
    }
    for _ in 0..64 {
        let mut done = true;
        for i in 0..n {
            for j in i + 1..n {
                let b = a[i * n + j];
                if b.abs() <= 4. * f64::EPSILON {
                    continue;
                }
                done = false;
                let tau = (a[j * n + j] - a[i * n + i]) / (2. * b);
                let t = tau.signum() / (tau.abs() + norm(tau));
                let c = 1. / norm(t);
                let s = t * c;
                let rotate = |x, y| (c * x - s * y, s * x + c * y);
                for k in 0..n {
                    let (p, q) = (i * n + k, j * n + k);
                    if VECTORS {
                        (rows[p], rows[q]) = rotate(rows[p], rows[q]);
                    }
                    if k == i || k == j {
                        continue;
                    }
                    (a[p], a[q]) = rotate(a[p], a[q]);
                    a[k * n + i] = a[p];
                    a[k * n + j] = a[q];
                }
                a[i * n + i] -= t * b;
                a[j * n + j] += t * b;
                a[i * n + j] = 0.;
                a[j * n + i] = 0.;
            }
        }
        if done {
            for i in 0..n {
                values[i] = a[i * n + i] * scale;
            }
            for i in 0..n {
                for j in i + 1..n {
                    if values[j] > values[i] {
                        values.swap(i, j);
                        if VECTORS {
                            for k in 0..n {
                                rows.swap(i * n + k, j * n + k);
                            }
                        }
                    }
                }
            }
            return Ok(());
        }
    }
    Err(ImageError::Kernel)
}

impl SymmetricMatrix2<f64> {
    /// Diagonalize one finite XY matrix. Return descending eigenvalues and
    /// matching unit directions as rows. Equal roots use the X and Y axes.
    pub fn eigen(self) -> Result<([f64; 2], Matrix2<f64>)> {
        self.solve::<true>()
    }

    pub(super) fn solve<const VECTORS: bool>(self) -> Result<([f64; 2], Matrix2<f64>)> {
        let mut values = [0.; 2];
        let mut vectors = [[0.; 2]; 2];
        jacobi::<VECTORS>(
            &mut [self.xx, self.xy, self.xy, self.yy],
            &mut values,
            vectors.as_flattened_mut(),
            |x| x.hypot(1.),
        )?;
        Ok((values, Matrix2(vectors)))
    }
}
