//! Whole-array sampling in array-axis order. Keep the ndimage coordinate
//! conventions separate from endpoint-clamped, ties-even resize.
use crate::{geometry::Interpolation, region::Result, ImageError, Scalar, Shape};

pub enum Mapping<'a> {
    Zoom {
        grid: bool,
    },
    /// Rows [Z, Y, X, offset].
    Affine([[f64; 4]; 3]),
    /// An absent leading axis denotes a YX image.
    Points(Option<&'a [f64]>, &'a [f64], &'a [f64]),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Exterior {
    Constant,
    Nearest,
    GridConstant,
}

#[derive(Clone, Copy)]
pub struct Options {
    pub interpolation: Interpolation,
    pub exterior: Exterior,
    pub fill: f64,
}

fn sample<T: Scalar>(src: &[T], dims: [usize; 3], mut p: [f64; 3], options: Options) -> T {
    let fill = options.fill;
    for (a, v) in p.iter_mut().enumerate() {
        let end = (dims[a] - 1) as f64;
        match options.exterior {
            Exterior::Nearest if options.interpolation == Interpolation::Nearest => {
                *v = v.clamp(0., end)
            }
            // Preserve fractional weights for repeated exterior taps.
            Exterior::Nearest => *v = v.clamp(-1., end + 1.),
            Exterior::Constant if *v < 0. || *v > end => return T::interpolated(fill),
            Exterior::GridConstant if *v <= -1. || *v >= end + 1. => return T::interpolated(fill),
            _ => {}
        }
    }
    let [_, h, w] = dims;
    if options.interpolation == Interpolation::Nearest {
        let q = p.map(|v| (v + 0.5).floor() as isize as usize);
        if (0..3).any(|a| q[a] >= dims[a]) {
            return T::interpolated(fill);
        }
        return src[(q[0] * h + q[1]) * w + q[2]].selected();
    }
    let base = p.map(f64::floor);
    let mut weights = [[0.; 2]; 3];
    for a in 0..3 {
        let low = 1. - (p[a] - base[a]);
        weights[a] = [low, 1. - low];
    }
    let tap = |a: usize, d: usize| {
        let i = base[a] as isize + d as isize;
        if options.exterior == Exterior::Nearest {
            i.clamp(0, dims[a] as isize - 1) as usize
        } else {
            i as usize
        }
    };
    // CPU numerics: tap product in ZYX order, separate multiply/add at half ties.
    let mut sum = 0.;
    for dz in 0..=usize::from(weights[0][1] != 0.) {
        let z = tap(0, dz);
        for dy in 0..=usize::from(weights[1][1] != 0.) {
            let y = tap(1, dy);
            for dx in 0..=usize::from(weights[2][1] != 0.) {
                let x = tap(2, dx);
                let v = if z < dims[0] && y < h && x < w {
                    src[(z * h + y) * w + x].into()
                } else {
                    fill
                };
                sum += v * weights[0][dz] * weights[1][dy] * weights[2][dx];
            }
        }
    }
    T::interpolated(sum)
}

pub fn resample_into<T: Scalar>(
    shape: Shape<3>,
    src: &[T],
    output: Shape<3>,
    mapping: Mapping<'_>,
    options: Options,
    dst: &mut [T],
) -> Result<()> {
    if shape.elements()? != src.len() || output.elements()? != dst.len() {
        return Err(ImageError::Buffer);
    }
    if !options.fill.is_finite() {
        return Err(ImageError::Kernel);
    }
    let dims = shape.extents().map(|n| n as usize);
    let target = output.extents().map(|n| n as usize);
    fn run<T: Scalar>(
        src: &[T],
        dims: [usize; 3],
        options: Options,
        target: [usize; 3],
        dst: &mut [T],
        point: impl Fn([f64; 3]) -> [f64; 3],
    ) {
        for (z, plane) in dst.chunks_exact_mut(target[1] * target[2]).enumerate() {
            for (y, row) in plane.chunks_exact_mut(target[2]).enumerate() {
                for (x, v) in row.iter_mut().enumerate() {
                    *v = sample(src, dims, point([z as f64, y as f64, x as f64]), options);
                }
            }
        }
    }
    match mapping {
        Mapping::Points(z, y, x) => {
            if (z.is_none() && dims[0] != 1)
                || [z, Some(y), Some(x)]
                    .into_iter()
                    .flatten()
                    .any(|a| a.len() != dst.len() || a.iter().any(|v| !v.is_finite()))
            {
                return Err(ImageError::Buffer);
            }
            for (i, v) in dst.iter_mut().enumerate() {
                *v = sample(src, dims, [z.map_or(0., |a| a[i]), y[i], x[i]], options);
            }
        }
        Mapping::Zoom { grid } => {
            let scale: [f64; 3] = std::array::from_fn(|a| {
                if grid {
                    dims[a] as f64 / target[a] as f64
                } else if target[a] == 1 {
                    0.
                } else {
                    (dims[a] - 1) as f64 / (target[a] - 1) as f64
                }
            });
            run(src, dims, options, target, dst, |p| {
                std::array::from_fn(|a| {
                    if grid {
                        (p[a] + 0.5) * scale[a] - 0.5
                    } else {
                        p[a] * scale[a]
                    }
                })
            });
        }
        Mapping::Affine(matrix) => {
            for [z, y, x, b] in matrix {
                let bound = b.abs()
                    + z.abs() * (target[0] - 1) as f64
                    + y.abs() * (target[1] - 1) as f64
                    + x.abs() * (target[2] - 1) as f64;
                if !bound.is_finite() {
                    return Err(ImageError::Bounds);
                }
            }
            run(src, dims, options, target, dst, |p| {
                matrix.map(|[z, y, x, b]| x.mul_add(p[2], y.mul_add(p[1], z.mul_add(p[0], b))))
            });
        }
    }
    Ok(())
}
