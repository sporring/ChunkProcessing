use super::{
    interpolation::{lerp, sample},
    Interpolation,
};
use crate::{region::Result, view::whole, ImageError, Scalar, Shape, View, ViewMut, Window};

/// Resize to the destination extents using endpoint-aligned coordinates.
/// [Interpolation::Linear] is trilinear for a volume.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `mode` — Nearest or linear interpolation between grid samples.
/// * `dst` — Writable view of the target shape, with one result per output position.
///
/// ```
/// use chunkprocessing::{Shape, resampling::{self, Interpolation}, View, ViewMut};
/// let src = View::new(&[0u8, 10], Shape::new([1,1,2])?)?;
/// let mut out = [99; 3];
/// resampling::resize_into(src, Interpolation::Linear, ViewMut::new(&mut out, Shape::new([1,1,3])?)?)?;
/// assert_eq!(out, [0,5,10]); // true
/// # Ok::<(),chunkprocessing::ImageError>(())
/// ```
#[inline]
pub fn resize_into<T: Scalar>(
    src: View<T, 3>,
    mode: Interpolation,
    dst: ViewMut<T, 3>,
) -> Result<()> {
    resize_windowed_into(whole(src, &dst)?, dst.shape(), mode, dst)
}

/// Resize using global endpoint coordinates and the selected interpolation rule.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `shape` — Global target dimensions used for endpoint alignment, including unrequested
///   planes.
/// * `mode` — Nearest or linear interpolation between grid samples.
/// * `dst` — Output view defining the requested global region.
pub fn resize_windowed_into<T: Scalar>(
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
    // CPU tuning (notes/CPU.md): each mapped coordinate is monotone.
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

fn resize_rows<T: Scalar, R: FnMut(u64) -> T>(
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

/// Resample a contiguous, zero-origin YX plane at the requested XY spacing.
/// Use nearest or bilinear interpolation with zero exterior.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `spacing` — Positive horizontal and vertical sampling steps in input pixels, in that
///   order.
/// * `mode` — Nearest or linear interpolation between grid samples.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn resample_plane_into<T: Scalar>(
    src: View<T, 2>,
    spacing: [f64; 2],
    mode: Interpolation,
    dst: ViewMut<T, 2>,
) -> Result<()> {
    resize_pair_into([src, src], spacing, 0., mode, dst)
}

/// Resample two independent XY planes and interpolate between them at the requested Z fraction.
/// Both inputs and the destination are contiguous, zero-origin YX planes.
/// XY coordinates use explicit `[sx, sy]` spacing and zero exterior.
///
/// # Arguments
///
/// * `[lower, upper]` — Two source planes of identical shape, in increasing Z order.
/// * `[sx, sy]` — Positive X and Y steps in source pixels.
/// * `fraction` — Weight of the upper plane from zero to one. Nearest selects the upper plane
///   at one half.
/// * `mode` — Nearest or linear interpolation between grid samples.
/// * `dst` — Writable view of the target shape, with one result per output position.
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
