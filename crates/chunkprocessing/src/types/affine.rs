use super::{region::Result, ImageError, Matrix2, Matrix3, SymmetricMatrix2, SymmetricMatrix3};
use std::array::from_fn;

/// A planar affine map. Apply the linear matrix to an XY point, then add the translation.
/// Scale, shear, rotate and mirror about the origin. Use [Self::then]
/// to combine maps in the order you want them applied.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{Affine2, Point2};
/// let shear = Affine2::shear([[0., 0.5], [0., 0.]])?;
/// let map = shear.then(Affine2::translate([3., 0.]));
/// assert_eq!(map.transform(Point2::from([1., 2.])).xy(), [5., 2.]); // true
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine2 {
    /// Linear part in XY row order.
    pub linear: Matrix2<f64>,
    /// Horizontal and vertical offsets.
    pub translation: [f64; 2],
}

/// A spatial affine map. Apply the linear matrix to an XYZ point, then add the translation.
/// Scale, shear, rotate and mirror about the origin. Use [Self::then]
/// to combine maps before transforming points or resampling an image.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{Affine3, Point3};
/// let map = Affine3::scale([2., 1., 1.]).then(Affine3::translate([1., 0., -2.]));
/// let p = Point3::from([3.,1.,5.]);
/// let q = map.transform(p);
/// assert_eq!(q.xyz(), [7.,1.,3.]); // true
/// assert_eq!(map.inverse()?.transform(q), p); // true
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine3 {
    /// Linear part in XYZ row order.
    pub linear: Matrix3<f64>,
    /// X, Y and Z offsets.
    pub translation: [f64; 3],
}

// Scale first so a finite direction can be squared without overflowing
// or losing all components to underflow.
fn direction<const N: usize>(v: [f64; N]) -> Result<([f64; N], f64)> {
    let scale = v.into_iter().map(f64::abs).fold(0., f64::max);
    if scale == 0. || !v.into_iter().all(f64::is_finite) {
        return Err(ImageError::Kernel);
    }
    let u = v.map(|x| x / scale);
    Ok((u, u.iter().map(|x| x * x).sum()))
}

fn rotation(radians: f64) -> Result<(f64, f64)> {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    // Keep exact grid rotations exact. Never snap a nearby angle.
    let a = radians.abs();
    if !radians.is_finite() {
        Err(ImageError::Kernel)
    } else if a == FRAC_PI_2 {
        Ok((radians.signum(), 0.))
    } else if a == PI {
        Ok((0., -1.))
    } else if a == 3. * FRAC_PI_2 {
        Ok((-radians.signum(), 0.))
    } else if a == TAU {
        Ok((0., 1.))
    } else {
        Ok(radians.sin_cos())
    }
}

impl Affine2 {
    /// Rotate about the origin by `radians`. A positive quarter turn takes
    /// positive X to positive Y. Reject nonfinite angles.
    pub fn rotate(radians: f64) -> Result<Self> {
        let (s, c) = rotation(radians)?;
        Ok(Matrix2([[c, -s], [s, c]]).into())
    }
}

impl Affine3 {
    /// Rotate about a line through the origin using the right-hand rule.
    /// Supply a finite nonzero XYZ `axis` of any length and a finite angle
    /// in radians. A positive quarter turn about Z takes X to Y.
    pub fn rotate(axis: impl Into<[f64; 3]>, radians: f64) -> Result<Self> {
        let (v, norm2) = direction(axis.into())?;
        let length = norm2.sqrt();
        let [x, y, z] = v.map(|a| a / length);
        let (s, c) = rotation(radians)?;
        // Rodrigues' formula. Avoid cancellation in 1 - cos for small angles.
        let t = if c > 0. { s * s / (1. + c) } else { 1. - c };
        Ok(Matrix3([
            [c + t * x * x, t * x * y - s * z, t * x * z + s * y],
            [t * y * x + s * z, c + t * y * y, t * y * z - s * x],
            [t * z * x - s * y, t * z * y + s * x, c + t * z * z],
        ])
        .into())
    }
}

macro_rules! affine {
    ($map:ident,$matrix:ident,$symmetric:ident,$n:literal,$cols:literal) => {
        impl $map {
            /// Add one finite offset per Cartesian coordinate.
            pub fn translate(offset: [f64; $n]) -> Self {
                let mut map = Self::scale([1.; $n]);
                map.translation = offset;
                map
            }

            /// Scale each Cartesian coordinate about the origin by its finite
            /// factor. Negative values reverse the axis. Zero prevents inversion.
            pub fn scale(factors: [f64; $n]) -> Self {
                let mut rows = [[0.; $n]; $n];
                for (i, factor) in factors.into_iter().enumerate() {
                    rows[i][i] = factor;
                }
                $matrix(rows).into()
            }

            /// Add multiples of the other coordinates, measured from the origin.
            /// Entry `slopes[i][j]` adds that multiple of input j to output i. Supply
            /// finite slopes with zero diagonal. Multiple simultaneous shears
            /// can give a singular map.
            pub fn shear(mut slopes: [[f64; $n]; $n]) -> Result<Self> {
                for (i, row) in slopes.iter_mut().enumerate() {
                    if row[i] != 0. || !row.iter().all(|v| v.is_finite()) {
                        return Err(ImageError::Kernel);
                    }
                    row[i] = 1.;
                }
                Ok($matrix(slopes).into())
            }

            /// Reflect in the line (2D) or plane (3D) through the origin
            /// perpendicular to `normal`. Its length is arbitrary. Reject
            /// zero and nonfinite normals.
            pub fn mirror(normal: impl Into<[f64; $n]>) -> Result<Self> {
                let (v, norm2) = direction(normal.into())?;
                let rows = from_fn(|i| {
                    from_fn(|j| {
                        let identity = if i == j { 1. } else { 0. };
                        identity - 2. * v[i] * v[j] / norm2
                    })
                });
                Ok($matrix(rows).into())
            }

            /// Compose maps in application order. `a.then(b)` applies a first,
            /// then b. Combine transforms before sampling to interpolate only once.
            /// Products and sums must be representable in Float64.
            pub fn then(self, next: Self) -> Self {
                let product = |i: usize, column: [f64; $n], offset: f64| {
                    (0..$n).fold(offset, |sum, k| next.linear[i][k].mul_add(column[k], sum))
                };
                let rows = from_fn(|i| from_fn(|j| product(i, from_fn(|k| self.linear[k][j]), 0.)));
                $matrix(rows).with_translation(from_fn(|i| {
                    product(i, self.translation, next.translation[i])
                }))
            }

            /// Read Cartesian affine rows with the translation in the last column.
            pub fn from_rows(rows: [[f64; $cols]; $n]) -> Self {
                Self {
                    linear: $matrix(rows.map(|r| std::array::from_fn(|j| r[j]))),
                    translation: rows.map(|r| r[$n]),
                }
            }

            /// Return the linear rows with a final column containing the offsets.
            pub fn into_rows(self) -> [[f64; $cols]; $n] {
                std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        if j == $n {
                            self.translation[i]
                        } else {
                            self.linear[i][j]
                        }
                    })
                })
            }
        }

        impl $matrix<f64> {
            /// Build an affine map that adds Cartesian offsets after the linear transformation.
            pub fn with_translation(self, translation: [f64; $n]) -> $map {
                $map {
                    linear: self,
                    translation,
                }
            }
        }

        impl From<[[f64; $cols]; $n]> for $map {
            fn from(rows: [[f64; $cols]; $n]) -> Self {
                Self::from_rows(rows)
            }
        }

        impl From<$matrix<f64>> for $map {
            fn from(linear: $matrix<f64>) -> Self {
                linear.with_translation([0.; $n])
            }
        }

        impl From<$symmetric<f64>> for $map {
            fn from(m: $symmetric<f64>) -> Self {
                $matrix::from(m).into()
            }
        }
    };
}
affine!(Affine2, Matrix2, SymmetricMatrix2, 2, 3);
affine!(Affine3, Matrix3, SymmetricMatrix3, 3, 4);
