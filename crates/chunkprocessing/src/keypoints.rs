//! Pointwise structure-tensor responses and three-plane spatial selection.
use crate::{region::Result, ImageError};

#[derive(Clone, Copy, Debug)]
pub enum TensorResponse {
    Harris(f32),
    Forstner,
}

/// Score xx, xy, xz, yy, yz, zz directly, without materializing invariants.
pub fn tensor_response3_into(
    [xx, xy, xz, yy, yz, zz]: [&[f32]; 6],
    kind: TensorResponse,
    dst: &mut [f32],
) -> Result<()> {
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

/// Emit only interior XY offsets. Supplied Z neighbors are always real data.
pub fn strict_maxima_plane_into(
    [h, w]: [usize; 2],
    planes: [&[f32]; 3],
    threshold: f64,
    indices: &mut [i32],
) -> Result<usize> {
    let area = h.checked_mul(w).ok_or(ImageError::Overflow)?;
    if area == 0 || area - 1 > i32::MAX as usize {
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
