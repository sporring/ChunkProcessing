//! Zero-exterior StackProcessing filters. Axis indices use ZYX order.
pub use crate::gaussian::box_filter;
use crate::{convolve_into, region::Result, ImageError, ImageView, ImageViewMut, Window};

pub fn derivative_into(
    src: Window<f32, 3>,
    axis: usize,
    order: usize,
    dst: ImageViewMut<f32, 3>,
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
    convolve_into(src, ImageView::new(taps, shape)?, dst)
}

/// Smooth Z then Y/X for the first two differences, X then Y for the last.
/// Reuse the same 3 by 3 neighborhood of row segments for all three.
pub fn sobel_into(src: Window<f32, 3>, mut dst: ImageViewMut<f32, 3>) -> Result<()> {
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
                out[0] = sobel_at(|i, j, k| {
                    let Some(sz) = z.checked_add_signed(i as i64 - 1).filter(|&v| v < depth) else {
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
                run = 1;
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

#[inline]
fn sobel_at(get: impl Fn(usize, usize, usize) -> f32) -> f32 {
    let smooth = |a: f32, b: f32, c: f32| (a * 0.25 + b * 0.5) + c * 0.25;
    let zs = |j, k| smooth(get(0, j, k), get(1, j, k), get(2, j, k));
    let zy = |k| smooth(zs(0, k), zs(1, k), zs(2, k));
    let zx = |j| smooth(zs(j, 0), zs(j, 1), zs(j, 2));
    let xy = |layer| {
        let xs = |j| smooth(get(layer, j, 0), get(layer, j, 1), get(layer, j, 2));
        smooth(xs(0), xs(1), xs(2))
    };
    let (dx, dy, dz) = (zy(2) - zy(0), zx(2) - zx(0), xy(2) - xy(0));
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Finite samples. Default is numeric zero. Scratch holds one support cube.
pub fn median_into<T: Copy + Default + PartialOrd>(
    src: Window<T, 3>,
    radius: usize,
    mut dst: ImageViewMut<T, 3>,
    scratch: &mut [T],
) -> Result<()> {
    let n = radius
        .checked_mul(2)
        .and_then(|x| x.checked_add(1))
        .and_then(|x| x.checked_pow(3))
        .ok_or(ImageError::Overflow)?;
    let buf = scratch.get_mut(..n).ok_or(ImageError::Workspace)?;
    let r = radius as u64;
    src.require(dst.region(), [r; 3])?;
    let [depth, height, width] = src.shape().extents();
    for [z, y, x] in dst.region().rows() {
        for (j, pixel) in dst.row_mut([z, y, x]).iter_mut().enumerate() {
            let x = x + j as u64;
            let mut used = 0;
            for k in z.saturating_sub(r)..=(z.saturating_add(r).min(depth - 1)) {
                for i in y.saturating_sub(r)..=(y.saturating_add(r).min(height - 1)) {
                    let mut l = x.saturating_sub(r);
                    let end = (x + 1).saturating_add(r).min(width);
                    while l < end {
                        let s = src.span([k, i, l]);
                        let len = s.len().min((end - l) as usize);
                        buf[used..used + len].copy_from_slice(&s[..len]);
                        used += len;
                        l += len as u64;
                    }
                }
            }
            buf[used..].fill(T::default());
            *pixel = *buf
                .select_nth_unstable_by(n / 2, |a, b| {
                    a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                })
                .1;
        }
    }
    Ok(())
}
