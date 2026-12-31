use crate::{region::Result, ImageError, Scalar, Shape};

/// Rule for evaluating fractional sample positions.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    /// Select the closest grid sample.
    Nearest,
    /// Interpolate linearly along each spatial axis (bilinear in 2D, trilinear in 3D).
    Linear,
}

// CPU numerics: the M1 lowlevel build uses binary64 fused multiply-add
// for each interpolation and for the X term of both rotation coordinates.
#[inline]
pub(super) fn lerp(a: f64, b: f64, t: f64) -> f64 {
    (b - a).mul_add(t, a)
}

#[derive(Clone, Copy)]
pub(super) struct Patch {
    x: usize,
    y: usize,
    next_x: usize,
    next_y: usize,
    fx: f64,
    fy: f64,
}
impl Patch {
    #[inline]
    pub(super) fn linear<T: Scalar>(self, a: &[T]) -> f64 {
        let row = |y: usize| lerp(a[y + self.x].into(), a[y + self.next_x].into(), self.fx);
        lerp(row(self.y), row(self.next_y), self.fy)
    }
}

pub(super) fn sample<T: Scalar>(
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
