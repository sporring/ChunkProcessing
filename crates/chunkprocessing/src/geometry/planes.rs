//! Explicit-spacing sampling for StackProcessing. Unlike endpoint resize,
//! coordinates outside the selected source plane have a zero background.
//! Each plane is a contiguous zero-origin YX view.
use super::{Interpolation, Result, Shape};
use crate::{ImageError, Scalar, View, ViewMut};

/// Rotation and translation of a single XY plane.
#[derive(Clone, Copy, Debug)]
pub struct Euler2D {
    /// Rotation center in X, Y coordinates.
    pub center: [f64; 2],
    /// Signed rotation angle in radians.
    pub radians: f64,
    /// Horizontal and vertical displacement.
    pub translation: [f64; 2],
    /// Apply the inverse transform when set.
    pub inverse: bool,
}

/// Resample an XY plane at the requested spacing with nearest or linear interpolation.
pub fn resample_2d_into<T: Scalar>(
    src: View<T, 2>,
    spacing: [f64; 2],
    mode: Interpolation,
    dst: ViewMut<T, 2>,
) -> Result<()> {
    resize_pair_into([src, src], spacing, 0., mode, dst)
}

/// Resample two independent XY planes and interpolate between them at the requested Z fraction.
pub fn resize_pair_into<T: Scalar>(
    [lower, upper]: [View<T, 2>; 2],
    [sx, sy]: [f64; 2],
    fraction: f64,
    mode: Interpolation,
    dst: ViewMut<T, 2>,
) -> Result<()> {
    if !(0.0..=1.0).contains(&fraction)
        || !(sx > 0. && sy > 0.)
        || !sx.is_finite()
        || !sy.is_finite()
    {
        return Err(ImageError::Kernel);
    }
    let input = lower.shape();
    if upper.shape() != input {
        return Err(ImageError::Layout);
    }
    let output = dst.shape();
    let (lower, upper) = (lower.into_packed()?, upper.into_packed()?);
    let dst = dst.into_packed()?;
    let coords = |x: f64, y: f64| [x * sx, y * sy];
    if mode == Interpolation::Nearest || fraction == 0. || std::ptr::eq(lower, upper) {
        let src = if fraction >= 0.5 { upper } else { lower };
        sample(
            input,
            output,
            mode,
            coords,
            |i| src[i],
            |p| p.linear(src),
            dst,
        )
    } else {
        sample(
            input,
            output,
            mode,
            coords,
            |i| lower[i],
            |p| lerp(p.linear(lower), p.linear(upper), fraction),
            dst,
        )
    }
}

/// Apply a planar Euler transform about a specified center.
pub fn euler_2d_into<T: Scalar>(
    src: View<T, 2>,
    transform: Euler2D,
    mode: Interpolation,
    dst: ViewMut<T, 2>,
) -> Result<()> {
    let Euler2D {
        center: [cx, cy],
        radians,
        translation: [dx, dy],
        inverse,
    } = transform;
    let shape = src.shape();
    let src = src.into_packed()?;
    let dst = dst.packed_for(shape)?;
    if ![cx, cy, radians, dx, dy].into_iter().all(f64::is_finite) {
        return Err(ImageError::Kernel);
    }
    let (s, c) = radians.sin_cos();
    let coords = |x: f64, y: f64| {
        let (x, y) = (x - cx, y - cy);
        if inverse {
            let (x, y) = (x - dx, y - dy);
            [c.mul_add(x, s * y) + cx, (-s).mul_add(x, c * y) + cy]
        } else {
            [
                c.mul_add(x, -s * y) + cx + dx,
                s.mul_add(x, c * y) + cy + dy,
            ]
        }
    };
    sample(
        shape,
        shape,
        mode,
        coords,
        |i| src[i],
        |p| p.linear(src),
        dst,
    )
}

// CPU numerics: the M1 lowlevel build uses binary64 fused multiply-add
// for each interpolation and for the X term of both rotation coordinates.
#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    (b - a).mul_add(t, a)
}

#[derive(Clone, Copy)]
struct Patch {
    x: usize,
    y: usize,
    next_x: usize,
    next_y: usize,
    fx: f64,
    fy: f64,
}
impl Patch {
    #[inline]
    fn linear<T: Scalar>(self, a: &[T]) -> f64 {
        let row = |y: usize| lerp(a[y + self.x].into(), a[y + self.next_x].into(), self.fx);
        lerp(row(self.y), row(self.next_y), self.fy)
    }
}

fn sample<T: Scalar>(
    input: Shape<2>,
    output: Shape<2>,
    mode: Interpolation,
    coords: impl Fn(f64, f64) -> [f64; 2],
    nearest: impl Fn(usize) -> T,
    linear: impl Fn(Patch) -> f64,
    dst: &mut [T],
) -> Result<()> {
    if input
        .extents()
        .into_iter()
        .chain(output.extents())
        .any(|n| n > i32::MAX as u64)
        || dst.len() != output.elements()?
    {
        return Err(ImageError::Layout);
    }
    let [height, width] = input.extents().map(|n| n as usize);
    let [oh, ow] = output.extents();
    // An affine map reaches its coordinate extrema at the corners.
    for y in [0, oh - 1] {
        for x in [0, ow - 1] {
            if !coords(x as f64, y as f64).into_iter().all(f64::is_finite) {
                return Err(ImageError::Overflow);
            }
        }
    }
    for (y, row) in dst.chunks_exact_mut(ow as usize).enumerate() {
        for (x, pixel) in row.iter_mut().enumerate() {
            let [u, v] = coords(x as f64, y as f64);
            *pixel = match mode {
                Interpolation::Nearest => {
                    let (i, j) = ((u + 0.5).floor(), (v + 0.5).floor());
                    if i >= 0. && j >= 0. && i < width as f64 && j < height as f64 {
                        nearest(j as usize * width + i as usize)
                    } else {
                        T::default()
                    }
                }
                Interpolation::Linear => {
                    if u < 0. || v < 0. || u > (width - 1) as f64 || v > (height - 1) as f64 {
                        T::default()
                    } else {
                        let (i, j) = (u as usize, v as usize);
                        T::nearest(linear(Patch {
                            x: i,
                            y: j * width,
                            next_x: (i + 1).min(width - 1),
                            next_y: (j + 1).min(height - 1) * width,
                            fx: u - i as f64,
                            fy: v - j as f64,
                        }))
                    }
                }
            };
        }
    }
    Ok(())
}
