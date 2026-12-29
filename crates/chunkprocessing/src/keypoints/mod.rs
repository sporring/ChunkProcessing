//! Pointwise structure-tensor responses and three-plane spatial selection.
use crate::{region::Result, ImageError, Shape, SymmetricMatrix3};

/// Corner response from a symmetric structure tensor.
#[derive(Clone, Copy, Debug)]
pub enum TensorResponse {
    /// Determinant minus the supplied coefficient times the cubed trace.
    Harris(f32),
    /// Determinant divided by trace above the trace cutoff.
    Forstner,
}

/// Compute a Harris or Förstner corner score at each voxel from the six components of its
/// structure tensor.
///
/// # Arguments
///
/// * `src` — Six aligned upper-triangular component slices in XX, XY, XZ, YY, YZ, ZZ order.
/// * `kind` — Formula for reducing each symmetric matrix to a scalar response.
/// * `dst` — One response per input matrix.
pub fn tensor_response3_into(
    src: SymmetricMatrix3<&[f32]>,
    kind: TensorResponse,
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
    // CPU tuning: specialize once so the contiguous loop has no mode branch.
    let mut compute = |score: fn(f32, f32, f32) -> f32, k: f32| {
        for i in 0..n {
            let (a, b, c, d, e, f) = (xx[i], xy[i], xz[i], yy[i], yz[i], zz[i]);
            // CPU numerics: round both products alike for exact cancellation
            // of equal terms. Fuse only the cofactor and penalty accumulations.
            let (u, v, w) = (d * f - e * e, b * f - e * c, b * e - d * c);
            let det = c.mul_add(w, (-b).mul_add(v, a * u));
            dst[i] = score(det, (a + d) + f, k);
        }
    };
    match kind {
        TensorResponse::Harris(k) => compute(|det, t, k| (-((k * t) * t)).mul_add(t, det), k),
        TensorResponse::Forstner => compute(|det, t, _| if t <= 1e-12 { 0. } else { det / t }, 0.),
    }
    Ok(())
}

/// Find peaks in the center response plane that meet the threshold and exceed all 26 neighbors.
/// Return the number of interior XY offsets written.
///
/// # Arguments
///
/// * `planes` — Previous, center and next response planes in Z order. Supply real neighbors.
/// * `shape` — Common YX dimensions of every response plane.
/// * `threshold` — Inclusive cutoff. NaN selects nothing. Ties with neighbors are rejected.
/// * `indices` — Writable row-major XY offsets. Reserve one per interior pixel and read only
///   the returned prefix.
pub fn strict_maxima_plane_into(
    planes: [&[f32]; 3],
    shape: Shape<2>,
    threshold: f64,
    indices: &mut [i32],
) -> Result<usize> {
    let [h, w] = shape.local_extents()?;
    let area = h * w;
    if area - 1 > i32::MAX as usize {
        return Err(ImageError::Extent);
    }
    if planes.iter().any(|p| p.len() != area)
        || indices.len() < h.saturating_sub(2) * w.saturating_sub(2)
    {
        return Err(ImageError::Buffer);
    }
    if h < 3 || w < 3 || threshold.is_nan() {
        return Ok(0);
    }
    let mut count = 0;
    for y in 1..h - 1 {
        'candidate: for x in 1..w - 1 {
            let i = y * w + x;
            let v = planes[1][i];
            // Use a positive comparison. NaN centers/thresholds cannot qualify.
            if f64::from(v) >= threshold {
                for (z, plane) in planes.iter().enumerate() {
                    for j in [i - w, i, i + w] {
                        if plane[j - 1] >= v
                            || ((z != 1 || j != i) && plane[j] >= v)
                            || plane[j + 1] >= v
                        {
                            continue 'candidate;
                        }
                    }
                }
                indices[count] = i as i32;
                count += 1;
            }
        }
    }
    Ok(count)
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
            let [a, b, c, d, e, f] = m;
            c.mul_add(
                b * e - d * c,
                (-b).mul_add(b * f - e * c, a * (d * f - e * e)),
            )
            .abs()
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

/// Find strict peaks and troughs across space and scale in precomputed difference images. Return
/// the number of offsets written. Use `None` only at a scale endpoint.
///
/// # Arguments
///
/// * `lower` — Previous scale, or None at the first scale.
/// * `current` — Three consecutive response planes centered on the plane being tested.
/// * `upper` — Next scale, or None at the final scale.
/// * `shape` — Common YX dimensions of every response plane.
/// * `contrast` — Finite nonnegative cutoff on absolute response. Supply at least one adjacent scale.
/// * `indices` — Writable row-major XY offsets. Reserve one per interior pixel and read only
///   the returned prefix.
pub fn strict_scale_extrema_plane_into(
    lower: Option<[&[f32]; 3]>,
    current: [&[f32]; 3],
    upper: Option<[&[f32]; 3]>,
    shape: Shape<2>,
    contrast: f64,
    indices: &mut [i32],
) -> Result<usize> {
    if (lower.is_none() && upper.is_none()) || !contrast.is_finite() || contrast < 0. {
        return Err(ImageError::Kernel);
    }
    let [h, w] = shape.local_extents()?;
    let area = h * w;
    if area - 1 > i32::MAX as usize {
        return Err(ImageError::Extent);
    }
    let scales = [lower, Some(current), upper];
    if scales.iter().flatten().flatten().any(|p| p.len() != area)
        || indices.len() < h.saturating_sub(2) * w.saturating_sub(2)
    {
        return Err(ImageError::Buffer);
    }
    let mut count = 0;
    for y in 1..h - 1 {
        'candidate: for x in 1..w - 1 {
            let i = y * w + x;
            let v = current[1][i];
            if v.is_nan() || f64::from(v.abs()) < contrast {
                continue;
            }
            let (mut maximum, mut minimum) = (true, true);
            for s in [1, 0, 2] {
                let Some(planes) = scales[s] else { continue };
                for (z, p) in planes.iter().enumerate() {
                    for row in [i - w, i, i + w] {
                        for j in [row - 1, row, row + 1] {
                            if s == 1 && z == 1 && j == i {
                                continue;
                            }
                            if p[j] >= v {
                                maximum = false;
                            }
                            if p[j] <= v {
                                minimum = false;
                            }
                            if !maximum && !minimum {
                                continue 'candidate;
                            }
                        }
                    }
                }
            }
            indices[count] = i as i32;
            count += 1;
        }
    }
    Ok(count)
}
