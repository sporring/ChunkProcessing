//! Vector operations, symmetric eigensystems and principal component analysis.
//!
//! Use [SymmetricMatrix3::eigen] to diagonalize one matrix or [SymmetricMatrix3::eigen_into]
//! to process independent component fields. Use [pca_into] for resident channels.
//! [Pca] accumulates statistics across batches before solving a single covariance problem.
//!
//! Use [Vector3::magnitude_into] and [Vector3::project_into] on borrowed XYZ
//! fields. Use [crate::Matrix2] or [Matrix3] for linear maps and [crate::Affine2]
//! or [crate::Affine3] for maps with translation. All four act on geometry via [Transform].
mod affine;
mod batched;
mod eigen;
mod matrix;
mod pca;

pub use affine::Transform;
pub(crate) use eigen::{dense_eigen3, eigenvalues3};
pub use pca::{pca_into, Pca};

use crate::types::check_lengths;
use crate::{region::Result, ImageError, Matrix2, Matrix3, SymmetricMatrix3, Vector2, Vector3};
use std::ops::{Mul, Sub};

// CPU tuning: reuse each XYZ block for the three output rows. The
// measured block size is specific to the AArch64 build. No scratch.
#[inline]
fn vector_blocks(
    src: [&[f32]; 3],
    dst: [&mut [f32]; 3],
    apply: impl Fn([&[f32]; 3], [&mut [f32]; 3]),
) {
    const BLOCK: usize = 4096;
    if !cfg!(target_arch = "aarch64") || src[0].len() <= BLOCK {
        return apply(src, dst);
    }
    let mut dst = dst;
    for start in (0..src[0].len()).step_by(BLOCK) {
        let end = (start + BLOCK).min(src[0].len());
        apply(
            src.map(|s| &s[start..end]),
            dst.each_mut().map(|d| &mut d[start..end]),
        );
    }
}

fn validate<const N: usize>(v: [&[f32]; N], reference: [f32; N], n: usize) -> Result<()> {
    check_lengths(n, v.map(<[f32]>::len))?;
    if reference.iter().any(|a| !a.is_finite()) {
        return Err(ImageError::Kernel);
    }
    Ok(())
}

// CPU numerics: round the two products separately. A one-sided FMA
// can leave a residual even for a vector crossed with itself.
#[inline]
fn minor<T: Mul<Output = T> + Sub<Output = T>>(a: T, b: T, c: T, d: T) -> T {
    a * b - c * d
}

impl Vector3<&[f32]> {
    /// Write the Euclidean length of each vector given separate XYZ components.
    ///
    /// # Arguments
    ///
    /// * `out` — Writable result storage with one element per active input position.
    pub fn magnitude_into(self, out: &mut [f32]) -> Result<()> {
        let [x, y, z] = self.0;
        check_lengths(out.len(), [x.len(), y.len(), z.len()])?;
        for (i, d) in out.iter_mut().enumerate() {
            *d = (x[i] * x[i] + y[i] * y[i] + z[i] * z[i]).sqrt();
        }
        Ok(())
    }

    /// Multiply each XYZ vector by a three-row basis into three output slices.
    ///
    /// # Arguments
    ///
    /// * `basis` — Three XYZ basis rows. The result contains one dot product per row.
    /// * `dst` — Three independent result slices in XYZ order, each covering the requested samples.
    pub fn project_into(self, basis: Matrix3<f32>, dst: Vector3<&mut [f32]>) -> Result<()> {
        let [x, y, z] = self.0;
        let Matrix3(basis) = basis;
        let Vector3(dst) = dst;
        check_lengths(x.len(), [x.len(), y.len(), z.len()])?;
        check_lengths(x.len(), dst.each_ref().map(|d| d.len()))?;
        vector_blocks([x, y, z], dst, |[x, y, z], dst| {
            for (row, [a, b, c]) in dst.into_iter().zip(basis) {
                for (i, d) in row.iter_mut().enumerate() {
                    *d = a * x[i] + b * y[i] + c * z[i];
                }
            }
        });
        Ok(())
    }

    /// Sum the squares of corresponding XYZ components.
    ///
    /// # Arguments
    ///
    /// * `out` — Writable result storage with one element per active input position.
    pub fn squared_magnitude_into(self, out: &mut [f32]) -> Result<()> {
        let [x, y, z] = self.0;
        check_lengths(out.len(), [x.len(), y.len(), z.len()])?;
        for (i, d) in out.iter_mut().enumerate() {
            *d = x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
        }
        Ok(())
    }

    /// Take the dot product of each vector with the same reference vector.
    ///
    /// # Arguments
    ///
    /// * `reference` — One finite reference vector in XYZ order, shared by every position.
    /// * `out` — Writable result storage with one element per active input position.
    pub fn dot_into(self, reference: Vector3<f32>, out: &mut [f32]) -> Result<()> {
        let v = self.0;
        let Vector3(r) = reference;
        validate(v, r, out.len())?;
        for (i, d) in out.iter_mut().enumerate() {
            *d = v[0][i] * r[0] + v[1][i] * r[1] + v[2][i] * r[2];
        }
        Ok(())
    }

    /// Write each input vector crossed with the reference vector in XYZ order.
    ///
    /// # Arguments
    ///
    /// * `reference` — One finite reference vector in XYZ order, shared by every position.
    /// * `out` — Three independent result slices in XYZ order, each covering the requested samples.
    pub fn cross_into(self, reference: Vector3<f32>, out: Vector3<&mut [f32]>) -> Result<()> {
        let v = self.0;
        let Vector3(r) = reference;
        let Vector3(out) = out;
        validate(v, r, v[0].len())?;
        check_lengths(v[0].len(), out.each_ref().map(|d| d.len()))?;
        vector_blocks(v, out, |v, out| {
            for (i, d) in out.into_iter().enumerate() {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                for (t, a) in d.iter_mut().enumerate() {
                    *a = minor(v[j][t], r[k], v[k][t], r[j]);
                }
            }
        });
        Ok(())
    }

    /// Write angles to a nonzero reference in radians. A near-zero input vector gives NaN.
    ///
    /// # Arguments
    ///
    /// * `reference` — One finite reference vector in XYZ order, shared by every position.
    /// * `out` — Writable result storage with one element per active input position.
    pub fn angle_into(self, reference: Vector3<f32>, out: &mut [f32]) -> Result<()> {
        let v = self.0;
        let Vector3(r) = reference;
        validate(v, r, out.len())?;
        let [a, b, c] = r.map(f64::from);
        let scale = (a * a + b * b + c * c).sqrt();
        if scale < 1e-18 {
            return Err(ImageError::Kernel);
        }
        for (i, d) in out.iter_mut().enumerate() {
            let [x, y, z] = v.map(|p| f64::from(p[i]));
            let mag = (x * x + y * y + z * z).sqrt();
            *d = if mag < 1e-18 {
                f32::NAN
            } else {
                ((a * x + b * y + c * z) / (scale * mag))
                    .clamp(-1., 1.)
                    .acos() as f32
            };
        }
        Ok(())
    }
}
impl<T: Copy + Mul<Output = T> + Sub<Output = T>> Vector3<&[T]> {
    /// Write the right-handed cross product of two independently stored XYZ fields.
    ///
    /// All nine spans must have the same length. Empty fields are valid.
    /// Float32 and Float64 use two separately rounded products per difference.
    /// Other Rust element types follow their own multiplication and subtraction
    /// rules. Use [Vector3::cross_into] for a constant Float32 reference vector.
    ///
    /// # Arguments
    ///
    /// * `b` — Right XYZ field with one equal-length slice per component.
    /// * `dst` — Three independent result slices in XYZ order, each covering the requested samples.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::Vector3;
    /// let mut dst = Vector3([[0f64; 1]; 3]);
    /// let x = Vector3([[1.], [0.], [0.]]);
    /// x.as_slices().cross_fields_into(Vector3([&[0.], &[1.], &[0.]]), dst.as_mut_slices())?;
    /// assert_eq!(dst.0, [[0.], [0.], [1.]]); // true
    /// # Ok(())
    /// # }
    /// ```
    pub fn cross_fields_into(self, b: Vector3<&[T]>, dst: Vector3<&mut [T]>) -> Result<()> {
        let Vector3(a) = self;
        let Vector3(b) = b;
        let Vector3(dst) = dst;
        let n = a[0].len();
        check_lengths(n, a.map(<[T]>::len))?;
        check_lengths(n, b.map(<[T]>::len))?;
        check_lengths(n, dst.each_ref().map(|d| d.len()))?;
        let [ax, ay, az] = a;
        let [bx, by, bz] = b;
        let [cx, cy, cz] = dst;
        for i in 0..n {
            cx[i] = minor(ay[i], bz[i], az[i], by[i]);
            cy[i] = minor(az[i], bx[i], ax[i], bz[i]);
            cz[i] = minor(ax[i], by[i], ay[i], bx[i]);
        }
        Ok(())
    }
}

/// Form the six independent entries of the outer product of each XYZ gradient with itself.
///
/// # Arguments
///
/// * `gradient` — Gradient components in XYZ order, one sample per position.
/// * `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.
#[inline]
pub fn outer_product3_into(
    gradient: Vector3<&[f32]>,
    dst: SymmetricMatrix3<&mut [f32]>,
) -> Result<()> {
    let [gx, gy, gz] = gradient.0;
    let SymmetricMatrix3 {
        xx,
        xy,
        xz,
        yy,
        yz,
        zz,
    } = dst;
    let n = gx.len();
    // Explicit equalities let the optimizer prove the nine indices in bounds.
    if n == 0
        || gy.len() != n
        || gz.len() != n
        || xx.len() != n
        || xy.len() != n
        || xz.len() != n
        || yy.len() != n
        || yz.len() != n
        || zz.len() != n
    {
        return Err(ImageError::Buffer);
    }
    // CPU tuning: load each triple once, with contiguous, independent stores.
    for i in 0..n {
        let (x, y, z) = (gx[i], gy[i], gz[i]);
        xx[i] = x * x;
        xy[i] = x * y;
        xz[i] = x * z;
        yy[i] = y * y;
        yz[i] = y * z;
        zz[i] = z * z;
    }
    Ok(())
}

impl Vector2<&[f32]> {
    fn lengths<const ROOT: bool>(self, dst: &mut [f32]) -> Result<()> {
        let [x, y] = self.0;
        check_lengths(dst.len(), [x.len(), y.len()])?;
        for (i, d) in dst.iter_mut().enumerate() {
            let s = x[i] * x[i] + y[i] * y[i];
            *d = if ROOT { s.sqrt() } else { s };
        }
        Ok(())
    }
    /// Write the Euclidean length of each XY vector to an equally long destination.
    pub fn magnitude_into(self, dst: &mut [f32]) -> Result<()> {
        self.lengths::<true>(dst)
    }
    /// Write the sum of squared XY components for each vector without taking a square root.
    pub fn squared_magnitude_into(self, dst: &mut [f32]) -> Result<()> {
        self.lengths::<false>(dst)
    }
    /// Dot each XY vector with one finite reference vector. All buffers must have equal lengths.
    pub fn dot_into(self, reference: Vector2<f32>, dst: &mut [f32]) -> Result<()> {
        validate(self.0, reference.0, dst.len())?;
        let [x, y] = self.0;
        let [a, b] = reference.0;
        for (i, d) in dst.iter_mut().enumerate() {
            *d = x[i] * a + y[i] * b;
        }
        Ok(())
    }
    /// Apply a finite two-row matrix to an XY field, writing one independent buffer per row.
    pub fn project_into(self, basis: Matrix2<f32>, dst: Vector2<&mut [f32]>) -> Result<()> {
        let [u, v] = dst.0;
        let [[a, b], [c, d]] = basis.0;
        validate(self.0, [a, b], u.len())?;
        validate(self.0, [c, d], v.len())?;
        let [x, y] = self.0;
        for i in 0..u.len() {
            u[i] = a * x[i] + b * y[i];
            v[i] = c * x[i] + d * y[i];
        }
        Ok(())
    }
}
