//! Map global output coordinates into borrowed input regions.
use crate::{region::Result, ImageError, ImageViewMut, Region, Shape, Window};

/// Copy the input region at the output origin plus a ZYX offset into the destination.
pub fn crop_into<T: Copy>(
    src: Window<T, 3>,
    offset: [u64; 3],
    mut dst: ImageViewMut<T, 3>,
) -> Result<()> {
    let output = dst.region();
    let mut origin = output.origin();
    for (a, b) in origin.iter_mut().zip(offset) {
        *a = a.checked_add(b).ok_or(ImageError::Overflow)?;
    }
    src.require(Region::new(origin, output.shape().extents())?, [0; 3])?;
    for p in output.rows() {
        let q = std::array::from_fn(|i| p[i] + offset[i]);
        src.visit_shifted(q, 0, dst.row_mut(p), |a, b| b.copy_from_slice(a));
    }
    Ok(())
}

/// Rule for evaluating fractional sample positions.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    /// Select the closest grid sample.
    Nearest,
    /// Interpolate between adjacent samples along each spatial axis.
    Linear,
}

/// Resize using global endpoint coordinates and the selected interpolation rule.
pub fn resize_into<T: crate::Scalar>(
    src: Window<T, 3>,
    shape: Shape<3>,
    mode: Interpolation,
    dst: ImageViewMut<T, 3>,
) -> Result<()> {
    let input = src.shape().extents();
    let output = shape.extents();
    let mut spacing = [0.; 3];
    for i in 0..3 {
        if dst.region().end()[i] > output[i] || output[i] > 1 << 53 {
            return Err(ImageError::Bounds);
        }
        if input[i] > 1 && output[i] > 1 {
            spacing[i] = (input[i] - 1) as f64 / (output[i] - 1) as f64;
        }
    }
    resample(src, dst, T::default(), mode, false, |p| {
        std::array::from_fn(|i| {
            let x = p[i] as f64 * spacing[i];
            x.min((input[i] - 1) as f64)
        })
    })
}

/// Resample an output region by mapping global coordinates into a borrowed input window.
pub fn affine_into(
    src: Window<f32, 3>,
    rows: [[f64; 4]; 3],
    background: f32,
    dst: ImageViewMut<f32, 3>,
) -> Result<()> {
    let [[a, b, c, _], [d, e, f, _], [g, h, i, _]] = rows;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det == 0. || rows.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ImageError::Kernel);
    }
    resample(src, dst, background, Interpolation::Linear, true, |p| {
        let [z, y, x] = p.map(|v| v as f64);
        let [u, v, w] = rows.map(|[a, b, c, t]| a * x + b * y + c * z + t);
        [w, v, u]
    })
}

fn resample<T: crate::Scalar>(
    src: Window<T, 3>,
    mut dst: ImageViewMut<T, 3>,
    fill: T,
    mode: Interpolation,
    affine: bool,
    map: impl Fn([u64; 3]) -> [f64; 3],
) -> Result<()> {
    let shape = src.shape().extents();
    let output = dst.region();
    if shape.into_iter().chain(output.end()).any(|n| n > 1 << 53) {
        return Err(ImageError::Bounds);
    }
    let coverage = src.region();
    // Partial windows require a validation pass. Avoid an index volume.
    let full = coverage.origin() == [0; 3] && coverage.end() == shape;
    for validate in [true, false] {
        if validate && full && !affine {
            continue;
        }
        for [z, y, x] in output.rows() {
            for (j, dst) in dst.row_mut([z, y, x]).iter_mut().enumerate() {
                let p = map([z, y, x + j as u64]);
                if p.iter().any(|v| !v.is_finite()) {
                    return Err(ImageError::Overflow);
                }
                if (0..3).any(|i| {
                    p[i] < 0.
                        || p[i] > (shape[i] - 1) as f64
                        || (affine && p[i] == (shape[i] - 1) as f64)
                }) {
                    if !validate {
                        *dst = fill;
                    }
                    continue;
                }
                let nearest = mode == Interpolation::Nearest;
                let lo = p.map(|v| if nearest { v.round() as u64 } else { v as u64 });
                let hi = std::array::from_fn::<_, 3, _>(|i| {
                    lo[i] + u64::from(!nearest && (affine || p[i] > lo[i] as f64))
                });
                if validate {
                    if (0..3).any(|i| lo[i] < coverage.origin()[i] || hi[i] >= coverage.end()[i]) {
                        return Err(ImageError::Coverage);
                    }
                    continue;
                }
                if lo == hi {
                    *dst = src.span(lo)[0].selected();
                    continue;
                }
                let lerp = |a: f64, b: f64, i: usize| {
                    let t = p[i] - lo[i] as f64;
                    if affine {
                        f64::from(a as f32 + (b as f32 - a as f32) * t as f32)
                    } else {
                        a + (b - a) * t
                    }
                };
                let xy = |z| {
                    let row = |y| {
                        let get = |x| src.span([z, y, x])[0].into();
                        lerp(get(lo[2]), get(hi[2]), 2)
                    };
                    lerp(row(lo[1]), row(hi[1]), 1)
                };
                *dst = T::nearest(lerp(xy(lo[0]), xy(hi[0]), 0));
            }
        }
    }
    Ok(())
}

mod planes;
pub use planes::{euler_2d_into, resample_2d_into, resize_pair_into, Euler2D};
