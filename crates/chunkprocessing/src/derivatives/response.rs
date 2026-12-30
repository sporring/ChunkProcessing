//! Corner scores and Hessian responses on aligned fields.
use crate::{region::Result, ImageError, SymmetricMatrix2, SymmetricMatrix3};

/// Measure corner strength with the 3D Harris response, determinant minus `k` times trace cubed.
///
/// * `src` — Structure tensor components at matching positions in six independent Float32 slices.
/// * `k` — Penalty coefficient. For a positive semidefinite tensor, choose a value
///   below 1/27 (for example 0.005) to allow positive scores.
/// * `dst` — One Float32 score per matrix. All seven slices must have equal length.
///
/// Pass the resulting field to [crate::View::extrema] to select corners.
pub fn harris_response3_into(src: SymmetricMatrix3<&[f32]>, k: f32, dst: &mut [f32]) -> Result<()> {
    response(src, |det, t| (-((k * t) * t)).mul_add(t, det), dst)
}

/// Measure corner strength with the 3D Förstner response, determinant divided by trace.
/// Traces at or below 1e-12 give zero. A NaN trace propagates.
///
/// * `src` — Structure tensor components at matching positions in six independent Float32 slices.
/// * `dst` — One Float32 score per matrix. All seven slices must have equal length.
pub fn forstner_response3_into(src: SymmetricMatrix3<&[f32]>, dst: &mut [f32]) -> Result<()> {
    response(src, |det, t| if t <= 1e-12 { 0. } else { det / t }, dst)
}

// CPU tuning: specialize the scoring expression outside the voxel loop.
fn response(
    src: SymmetricMatrix3<&[f32]>,
    score: impl Fn(f32, f32) -> f32,
    dst: &mut [f32],
) -> Result<()> {
    let SymmetricMatrix3 {
        xx,
        xy,
        xz,
        yy,
        yz,
        zz,
    } = src;
    let n = dst.len();
    if xx.len() != n
        || xy.len() != n
        || xz.len() != n
        || yy.len() != n
        || yz.len() != n
        || zz.len() != n
    {
        return Err(ImageError::Buffer);
    }
    for i in 0..n {
        let (a, b, c, d, e, f) = (xx[i], xy[i], xz[i], yy[i], yz[i], zz[i]);
        // CPU numerics: round both products alike for exact cancellation
        // of equal terms. Fuse only the cofactor and penalty accumulations.
        let (u, v, w) = (d * f - e * e, b * f - e * c, b * e - d * c);
        let det = c.mul_add(w, (-b).mul_add(v, a * u));
        dst[i] = score(det, (a + d) + f);
    }
    Ok(())
}

/// Scale-normalized score from a symmetric Hessian.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HessianResponse {
    /// Absolute determinant.
    Blob,
    /// Product of the two smaller absolute eigenvalues divided by the stabilized largest.
    Tube,
    /// Product of the largest and smallest absolute eigenvalues divided by the stabilized middle.
    Sheet,
}

// CPU tuning: solve the centered cubic on ordinary spectra. The
// trigonometric formula loses relative precision near multiple roots and
// tiny eigenvalues. Use rotations there, independent of CPU and batching.
fn absolute_spectrum(m: [f64; 6]) -> [f64; 3] {
    let [a, b, c, d, e, f] = m;
    let q = (a + d + f) / 3.;
    let (x, y, z) = (a - q, d - q, f - q);
    let p = ((x * x + y * y + z * z + 2. * (b * b + c * c + e * e)) / 6.).sqrt();
    if p == 0. {
        return [q.abs(); 3];
    }
    let det = x * (y * z - e * e) - b * (b * z - c * e) + c * (b * e - c * y);
    let r = det / (2. * p * p * p);
    if r.abs() > 1. - 1e-8 {
        // Exact rank-one matrices must not acquire two tiny numerical
        // roots whose ratio is significant in the sheet response.
        if a * d == b * b
            && a * f == c * c
            && d * f == e * e
            && b * c == a * e
            && b * e == c * d
            && c * e == b * f
        {
            return [(a + d + f).abs(), 0., 0.];
        }
        return jacobi_spectrum(m);
    }
    let (sin, cos) = (r.acos() / 3.).sin_cos();
    let hi = q + 2. * p * cos;
    let lo = q - p * (cos + 3f64.sqrt() * sin);
    let mut values = [hi.abs(), (3. * q - hi - lo).abs(), lo.abs()];
    values.sort_unstable_by(|a, b| b.total_cmp(a));
    if values[2] < 1e-5 * values[0] {
        jacobi_spectrum(m)
    } else {
        values
    }
}

// Cyclic Jacobi rotations on the six independent entries. Avoid subtracting
// near-equal roots of the characteristic polynomial in the sheet denominator.
fn jacobi_spectrum([a, b, c, d, e, f]: [f64; 6]) -> [f64; 3] {
    let mut diag = [a, d, f];
    let mut cross = [e, c, b]; // off-diagonal entry opposite each diagonal
    for _ in 0..10 {
        if cross == [0.; 3] {
            break;
        }
        for (i, j, k) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)] {
            let v = cross[k];
            if v == 0. {
                continue;
            }
            let delta = (diag[j] - diag[i]) * 0.5;
            let radius = delta.mul_add(delta, v * v).sqrt();
            if radius == 0. {
                continue;
            }
            let t = v / (delta + radius.copysign(delta));
            diag[i] = (-t).mul_add(v, diag[i]);
            diag[j] = t.mul_add(v, diag[j]);
            cross[k] = 0.;
            let cos = 1. / t.mul_add(t, 1.).sqrt();
            let (x, y) = (cross[j], cross[i]);
            cross[j] = cos * (-t).mul_add(y, x);
            cross[i] = cos * t.mul_add(x, y);
        }
    }
    let mut values = diag.map(f64::abs);
    values.sort_unstable_by(|a, b| b.total_cmp(a));
    values
}

/// Score each voxel for a blob, tube or sheet using the six independent entries of its Hessian.
///
/// # Arguments
///
/// * `src` — Six aligned upper-triangular component slices in XX, XY, XZ, YY, YZ, ZZ order.
/// * `kind` — Formula for reducing each symmetric matrix to a scalar response.
/// * `sigma` — Detector scale in samples used for sixth-power normalization.
/// * `dst` — One response per input matrix.
pub fn hessian_response3_into(
    src: SymmetricMatrix3<&[f32]>,
    kind: HessianResponse,
    sigma: f64,
    dst: &mut [f32],
) -> Result<()> {
    let s2 = sigma * sigma;
    let scale = (s2 * s2) * s2;
    if sigma <= 0. || !scale.is_finite() || scale == 0. {
        return Err(ImageError::Kernel);
    }
    if src.into_array().iter().any(|a| a.len() != dst.len()) {
        return Err(ImageError::Buffer);
    }
    let SymmetricMatrix3 {
        xx,
        xy,
        xz,
        yy,
        yz,
        zz,
    } = src;
    for (i, v) in dst.iter_mut().enumerate() {
        let m = [xx[i], xy[i], xz[i], yy[i], yz[i], zz[i]].map(f64::from);
        let value = if kind == HessianResponse::Blob {
            // CPU numerics: products of two Float32 components are exact in f64.
            SymmetricMatrix3::from_array(m).determinant().abs()
        } else {
            let [a, b, c] = absolute_spectrum(m);
            if kind == HessianResponse::Tube {
                b * c / (a + 1e-12)
            } else {
                a * c / (b + 1e-12)
            }
        };
        *v = (scale * value) as f32;
    }
    Ok(())
}

/// Score planar corners as determinant minus `k` times the squared trace.
/// Pass equally long XX, XY and YY fields and one output per matrix.
pub fn harris_response2_into(src: SymmetricMatrix2<&[f32]>, k: f32, dst: &mut [f32]) -> Result<()> {
    response2(src, |det, t| (-(k * t)).mul_add(t, det), dst)
}
/// Score planar corners by determinant divided by trace, returning zero for traces at most 1e-12.
/// The XX, XY and YY fields must match the output length.
pub fn forstner_response2_into(src: SymmetricMatrix2<&[f32]>, dst: &mut [f32]) -> Result<()> {
    response2(src, |det, t| if t <= 1e-12 { 0. } else { det / t }, dst)
}
fn response2(
    src: SymmetricMatrix2<&[f32]>,
    score: impl Fn(f32, f32) -> f32,
    dst: &mut [f32],
) -> Result<()> {
    let [a, b, c] = src.into_array();
    crate::types::check_lengths(dst.len(), [a.len(), b.len(), c.len()])?;
    for (i, d) in dst.iter_mut().enumerate() {
        *d = score(a[i] * c[i] - b[i] * b[i], a[i] + c[i]);
    }
    Ok(())
}
