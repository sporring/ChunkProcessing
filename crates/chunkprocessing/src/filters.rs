//! Zero-exterior StackProcessing filters. Axis indices use ZYX order.
pub use crate::gaussian::box_filter;
pub use crate::volume::{
    derivative_into, gradient_into, hessian_into, laplacian_into, median_into, median_output_into,
    median_with_boundary_into, sobel_into,
};
use crate::{convolve_windowed_into, region::Result, ImageError, View, ViewMut, Window};

/// Apply a zero-exterior finite difference of order 1 through 6 on one ZYX axis.
pub fn derivative_windowed_into(
    src: Window<f32, 3>,
    axis: usize,
    order: usize,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    let taps: &[f32] = match order {
        1 => &[0.5, 0., -0.5],
        2 => &[1., -2., 1.],
        3 => &[0.5, -1., 0., 1., -0.5],
        4 => &[1., -4., 6., -4., 1.],
        5 => &[0.5, -2., 2.5, 0., -2.5, 2., -0.5],
        6 => &[1., -6., 15., -20., 15., -6., 1.],
        _ => return Err(ImageError::Kernel),
    };
    let mut shape = [1; 3];
    *shape.get_mut(axis).ok_or(ImageError::Axis)? = taps.len() as u64;
    convolve_windowed_into(src, View::new(taps, shape)?, dst)
}

/// Smooth Z then Y/X for the first two differences, X then Y for the last.
/// Reuse the same 3 by 3 neighborhood of row segments for all three.
pub fn sobel_windowed_into(src: Window<f32, 3>, mut dst: ViewMut<f32, 3>) -> Result<()> {
    src.require(dst.region(), [1; 3])?;
    let [depth, height, width] = src.shape().extents();
    for [z, y, x] in dst.region().rows() {
        let mut out = dst.row_mut([z, y, x]);
        let mut center = x;
        while !out.is_empty() {
            // The common case borrows nine rows. Limit the run to the
            // innermost right halo in the current owner. At a seam resolve
            // the individual neighbors directly, without copying pixels.
            let mut rows = [[&[][..]; 3]; 3];
            let mut run = if center > 0 { out.len() } else { 0 };
            for (zi, layer) in rows.iter_mut().enumerate() {
                let Some(sz) = z.checked_add_signed(zi as i64 - 1).filter(|&v| v < depth) else {
                    continue;
                };
                for (yi, row) in layer.iter_mut().enumerate() {
                    let Some(sy) = y.checked_add_signed(yi as i64 - 1).filter(|&v| v < height)
                    else {
                        continue;
                    };
                    *row = src.span([sz, sy, center.saturating_sub(1)]);
                    run = run.min(row.len().saturating_sub(2));
                }
            }
            if run == 0 {
                // A physical edge usually has all its real X neighbors in
                // the row already borrowed above. Only an internal X seam
                // needs additional owner lookups.
                let left = usize::from(center > 0);
                let support = left + 1 + usize::from(center + 1 < width);
                if rows
                    .iter()
                    .flatten()
                    .all(|r| r.is_empty() || r.len() >= support)
                {
                    out[0] = sobel_at(|i, j, k| {
                        rows[i][j]
                            .get((left + k).wrapping_sub(1))
                            .copied()
                            .unwrap_or(0.)
                    });
                } else {
                    out[0] = sobel_at(|i, j, k| {
                        let Some(sz) = z.checked_add_signed(i as i64 - 1).filter(|&v| v < depth)
                        else {
                            return 0.;
                        };
                        let Some(sy) = y.checked_add_signed(j as i64 - 1).filter(|&v| v < height)
                        else {
                            return 0.;
                        };
                        let Some(sx) = center
                            .checked_add_signed(k as i64 - 1)
                            .filter(|&v| v < width)
                        else {
                            return 0.;
                        };
                        src.span([sz, sy, sx])[0]
                    });
                }
                run = 1;
            } else if rows.iter().flatten().all(|row| row.len() >= run + 2) {
                sobel_row(rows, &mut out[..run]);
            } else {
                for (offset, d) in out[..run].iter_mut().enumerate() {
                    *d = sobel_at(|i, j, k| rows[i][j].get(offset + k).copied().unwrap_or(0.));
                }
            }
            center += run as u64;
            out = &mut out[run..];
        }
    }
    Ok(())
}

// CPU tuning: expose all nine bounds to the compiler outside the
// interior loop. Clipped rows and owner seams keep the general path.
fn sobel_row(rows: [[&[f32]; 3]; 3], out: &mut [f32]) {
    let n = out.len() + 2;
    let [[a, b, c], [d, e, f], [g, h, i]] = rows;
    assert!(
        a.len() >= n
            && b.len() >= n
            && c.len() >= n
            && d.len() >= n
            && e.len() >= n
            && f.len() >= n
            && g.len() >= n
            && h.len() >= n
            && i.len() >= n
    );
    for (x, v) in out.iter_mut().enumerate() {
        let row = |r: &[f32]| [r[x], r[x + 1], r[x + 2]];
        *v = sobel_samples([
            [row(a), row(b), row(c)],
            [row(d), row(e), row(f)],
            [row(g), row(h), row(i)],
        ]);
    }
}

fn sobel_at(get: impl Fn(usize, usize, usize) -> f32) -> f32 {
    use std::array::from_fn;
    sobel_samples(from_fn(|i| from_fn(|j| from_fn(|k| get(i, j, k)))))
}

#[inline(always)]
fn sobel_samples([[a, b, c], [d, e, f], [g, h, i]]: [[[f32; 3]; 3]; 3]) -> f32 {
    // CPU numerics: preserve smoothing pass order and accumulate squares in XYZ order.
    let smooth = |a: f32, b: f32, c: f32| c.mul_add(0.25, b.mul_add(0.5, a * 0.25));
    let x = |[l, m, r]: [f32; 3]| smooth(l, m, r);
    let z = |k: usize| {
        [
            smooth(a[k], d[k], g[k]),
            smooth(b[k], e[k], h[k]),
            smooth(c[k], f[k], i[k]),
        ]
    };
    let [l, m, r] = [z(0), z(1), z(2)];
    let dx = x(r) - x(l);
    let dy = smooth(l[2], m[2], r[2]) - smooth(l[0], m[0], r[0]);
    let dz = smooth(x(g), x(h), x(i)) - smooth(x(a), x(b), x(c));
    dz.mul_add(dz, dy.mul_add(dy, dx * dx)).sqrt()
}

mod median;
pub use median::{
    median_output_windowed_into, median_plane_into, median_preferred_scratch_len,
    median_scratch_len, median_scratch_len_for, median_windowed_into,
    median_with_boundary_windowed_into, MedianOutput, MedianSample,
};

mod derivatives;
pub use derivatives::{
    gradient_plane_into, gradient_plane_with_boundary_into, gradient_windowed_into,
    hessian_plane_into, hessian_plane_with_boundary_into, hessian_windowed_into,
    laplacian_plane_into, laplacian_plane_with_boundary_into, laplacian_windowed_into,
};
