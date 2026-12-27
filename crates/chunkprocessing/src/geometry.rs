//! Map global output coordinates into borrowed input regions.
pub use crate::volume::{affine_into, crop_into, resize_into};
use crate::{region::Result, ImageError, Shape, ViewMut, Window};

/// Copy the input region at the output origin plus a ZYX offset into the destination.
pub fn crop_windowed_into<T: Copy>(
    src: Window<T, 3>,
    offset: [u64; 3],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    let output = dst.region();
    let mut origin = output.origin();
    for (a, b) in origin.iter_mut().zip(offset) {
        *a = a.checked_add(b).ok_or(ImageError::Overflow)?;
    }
    src.map_runs(dst.at(origin)?, |s, d| d.copy_from_slice(s))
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
pub fn resize_windowed_into<T: crate::Scalar>(
    src: Window<T, 3>,
    shape: Shape<3>,
    mode: Interpolation,
    dst: ViewMut<T, 3>,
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
    if input.iter().any(|&v| v > 1 << 53) {
        return Err(ImageError::Bounds);
    }
    let position = |axis: usize, i: u64| (i as f64 * spacing[axis]).min((input[axis] - 1) as f64);
    // CPU tuning (docs/CPU.md): each mapped coordinate is monotone.
    // Its two endpoints bound every source index used by this output.
    let region = dst.region();
    let coverage = src.region();
    let nearest = mode == Interpolation::Nearest;
    for i in 0..3 {
        let start = position(i, region.start[i]);
        let last = position(i, region.end[i] - 1);
        let lo = if nearest {
            start.round()
        } else {
            start.floor()
        } as u64;
        let hi = if nearest { last.round() } else { last.ceil() } as u64;
        if lo < coverage.start[i] || hi >= coverage.end[i] {
            return Err(ImageError::Coverage);
        }
    }

    if src.whole_rows() {
        let x0 = coverage.start[2];
        resize_rows(dst, nearest, position, |z, y| {
            let input = src.span([z, y, x0]);
            move |x| input[(x - x0) as usize]
        });
    } else {
        // A seam can lie between the two X taps. Keep the current
        // fragment for adjacent samples, rechecking both ends on a miss.
        let src = &src;
        resize_rows(dst, nearest, position, |z, y| {
            let mut start = 0;
            let mut input = &[][..];
            move |x| {
                if x < start || x - start >= input.len() as u64 {
                    let owner = src.view_at([z, y, x]);
                    start = owner.region().start[2];
                    input = owner.row([z, y, start]);
                }
                input[(x - start) as usize]
            }
        });
    }
    Ok(())
}

fn resize_rows<T: crate::Scalar, R: FnMut(u64) -> T>(
    mut dst: ViewMut<T, 3>,
    nearest: bool,
    position: impl Fn(usize, u64) -> f64,
    row: impl Fn(u64, u64) -> R,
) {
    let region = dst.region();
    for p in region.rows() {
        let [z, y, x] = p;
        let z = position(0, z);
        let y = position(1, y);
        let out = dst.row_mut(p);
        if nearest {
            let mut input = row(z.round() as u64, y.round() as u64);
            for (i, d) in out.iter_mut().enumerate() {
                let j = position(2, x + i as u64).round() as u64;
                *d = input(j).selected();
            }
            continue;
        }
        let (z0, z1) = (z as u64, z.ceil() as u64);
        let (y0, y1) = (y as u64, y.ceil() as u64);
        let [mut a, mut b, mut c, mut d] = [row(z0, y0), row(z0, y1), row(z1, y0), row(z1, y1)];
        // CPU numerics: preserve exact selections and the original X,Y,Z
        // lerps, including zero fractions on partially integral coordinates.
        let lerp = |u: f64, v: f64, t: f64| u + (v - u) * t;
        for (i, dst) in out.iter_mut().enumerate() {
            let px = position(2, x + i as u64);
            let lo = px as u64;
            let hi = px.ceil() as u64;
            if lo == hi && y0 == y1 && z0 == z1 {
                *dst = a(lo).selected();
                continue;
            }
            let along_x = |r: &mut R| lerp(r(lo).into(), r(hi).into(), px - px.floor());
            let xy = |u: &mut R, v: &mut R| lerp(along_x(u), along_x(v), y - y.floor());
            *dst = T::nearest(lerp(xy(&mut a, &mut b), xy(&mut c, &mut d), z - z.floor()));
        }
    }
}

/// Resample an output region by mapping global coordinates into a borrowed input window.
pub fn affine_windowed_into(
    src: Window<f32, 3>,
    rows: [[f64; 4]; 3],
    background: f32,
    mut dst: ViewMut<f32, 3>,
) -> Result<()> {
    let [[a, b, c, _], [d, e, f, _], [g, h, i, _]] = rows;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det == 0. || rows.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ImageError::Kernel);
    }
    let map = |p: [u64; 3]| {
        let [z, y, x] = p.map(|v| v as f64);
        let [u, v, w] = rows.map(|[a, b, c, t]| a * x + b * y + c * z + t);
        [w, v, u]
    };
    let shape = src.shape().extents();
    let output = dst.region();
    if shape.into_iter().chain(output.end()).any(|n| n > 1 << 53) {
        return Err(ImageError::Bounds);
    }
    let coverage = src.region();
    // CPU tuning: transverse cuts are identical across Z. When a single
    // owner covers the available XY region, cache its two Z neighbors.
    let first = src.view_at(coverage.start);
    let whole_planes = first.region().end[1..] == coverage.end[1..];
    let mut owners = [first; 2];
    // Affine coordinates can cross planes along X. Check the full
    // requested support and finite mapping before writing.
    for validate in [true, false] {
        for [z, y, x] in output.rows() {
            for (j, dst) in dst.row_mut([z, y, x]).iter_mut().enumerate() {
                let p = map([z, y, x + j as u64]);
                if p.iter().any(|v| !v.is_finite()) {
                    return Err(ImageError::Overflow);
                }
                if (0..3).any(|i| p[i] < 0. || p[i] >= (shape[i] - 1) as f64) {
                    if !validate {
                        *dst = background;
                    }
                    continue;
                }
                let lo = p.map(|v| v as u64);
                let hi = lo.map(|v| v + 1);
                if validate {
                    if (0..3).any(|i| lo[i] < coverage.origin()[i] || hi[i] >= coverage.end()[i]) {
                        return Err(ImageError::Coverage);
                    }
                    continue;
                }
                let lerp = |a: f32, b: f32, i: usize| a + (b - a) * (p[i] - lo[i] as f64) as f32;
                let mut xy = |slot: usize, z| {
                    let owner = &mut owners[slot];
                    let bounds = owner.region();
                    if z < bounds.start[0]
                        || z >= bounds.end[0]
                        || (!whole_planes
                            && (1..3).any(|i| lo[i] < bounds.start[i] || lo[i] >= bounds.end[i]))
                    {
                        *owner = src.view_at([z, lo[1], lo[2]]);
                    }
                    // If one of the four XY corners crosses a tile edge,
                    // resolve its own borrow rather than indexing past this row.
                    if whole_planes || (1..3).all(|i| hi[i] < owner.region().end[i]) {
                        let row = |y| {
                            let values = owner.row([z, y, lo[2]]);
                            lerp(values[0], values[1], 2)
                        };
                        lerp(row(lo[1]), row(hi[1]), 1)
                    } else {
                        let row = |y| {
                            let get = |x| src.span([z, y, x])[0];
                            lerp(get(lo[2]), get(hi[2]), 2)
                        };
                        lerp(row(lo[1]), row(hi[1]), 1)
                    }
                };
                *dst = lerp(xy(0, lo[0]), xy(1, hi[0]), 0);
            }
        }
    }
    Ok(())
}

mod planes;
pub use planes::{euler_2d_into, resample_2d_into, resize_pair_into, Euler2D};
