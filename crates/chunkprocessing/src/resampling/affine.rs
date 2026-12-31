use super::{interpolation::sample, Interpolation};
use crate::{
    region::Result, view::whole, Affine2, Affine3, ImageError, Point2, Point3, Scalar, View,
    ViewMut, Window,
};

/// Align a moving plane to an output grid using an XY affine map.
/// For a fit from [crate::registration::register_plane], use `fit.forward`.
/// The two views must be contiguous at the origin and may differ in size.
///
/// * `src` — Moving plane in YX storage order.
/// * `transform` — Output-to-input XY map, matrix or two rows with translation last.
/// * `mode` — Nearest or bilinear sampling with zero exterior.
/// * `dst` — Caller-owned plane on the fixed grid.
pub fn affine_plane_into<T: Scalar>(
    src: View<T, 2>,
    transform: impl Into<Affine2>,
    mode: Interpolation,
    dst: ViewMut<T, 2>,
) -> Result<()> {
    let transform = transform.into();
    transform.checked_linear()?;
    let (input, output) = (src.shape(), dst.shape());
    let src = src.into_packed()?;
    sample(
        input,
        output,
        mode,
        |x, y| transform.transform(Point2 { x, y }).xy(),
        |i| src[i],
        |patch| patch.linear(src),
        dst.into_packed()?,
    )
}

/// Resample a volume by mapping output coordinates back to the source with an affine transform.
/// Use a constant value outside the image.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `transform` — Output-to-input XYZ map, matrix or three rows with translation last.
/// * `background` — Intensity used when the interpolation support falls outside the source.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn affine_into(
    src: View<f32, 3>,
    transform: impl Into<Affine3>,
    background: f32,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    affine_windowed_into(whole(src, &dst)?, transform, background, dst)
}

/// Resample an output region by mapping global coordinates into a borrowed input window.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `transform` — Output-to-input XYZ map, matrix or three rows with translation last.
/// * `background` — Intensity used when the interpolation support falls outside the source.
/// * `dst` — Output view defining the requested global region.
pub fn affine_windowed_into(
    src: Window<f32, 3>,
    transform: impl Into<Affine3>,
    background: f32,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    affine3(src, transform.into(), background, dst)
}

// CPU tuning: keep one compiled traversal for row arrays and typed maps.
// Duplicating the loop at generic call sites slowed affine shear on M1.
fn affine3(
    src: Window<f32, 3>,
    transform: Affine3,
    background: f32,
    mut dst: ViewMut<f32, 3>,
) -> Result<()> {
    transform.checked_determinant()?;
    let map = |p: [u64; 3]| {
        let [z, y, x] = p.map(|v| v as f64);
        transform.transform(Point3 { x, y, z }).zyx()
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

/// Rotation and translation of a single XY plane.
#[derive(Clone, Copy, Debug)]
pub struct EulerPlane {
    /// Rotation center in X, Y coordinates.
    pub center: [f64; 2],
    /// Signed rotation angle in radians.
    pub radians: f64,
    /// Horizontal and vertical displacement.
    pub translation: [f64; 2],
    /// Apply the inverse transform when set.
    pub inverse: bool,
}

/// Apply a planar Euler transform about a specified center with zero exterior.
/// Both planes are contiguous, zero-origin YX views.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `transform` — Rotation center, angle and translation in XY coordinates.
/// * `mode` — Nearest or linear interpolation between grid samples.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn euler_plane_into<T: Scalar>(
    src: View<T, 2>,
    transform: EulerPlane,
    mode: Interpolation,
    dst: ViewMut<T, 2>,
) -> Result<()> {
    let EulerPlane {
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
