//! Finite differences on a ZYX volume, window or plane.
use crate::{
    convolve_windowed_into, region::Result, view::matching, ImageError, PlaneBoundary, PlaneWindow,
    SymmetricMatrix3, Vector3, View, ViewMut, Window,
};

/// Apply an order 1–6 finite difference on one ZYX axis.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `axis` — Spatial direction of the one-dimensional pass.
/// * `order` — Finite difference order from 1 through 6.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn derivative_into(
    src: View<f32, 3>,
    axis: usize,
    order: usize,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    derivative_windowed_into(matching(src, &dst)?, axis, order, dst)
}

/// Apply a zero-exterior finite difference of order 1 through 6 on one ZYX axis.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `axis` — Spatial direction of the one-dimensional pass.
/// * `order` — Finite difference order from 1 through 6.
/// * `dst` — Output view defining the requested global region.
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
    convolve_windowed_into(src, View::new(taps, crate::Shape::new(shape)?)?, dst)
}

/// Write XYZ first differences with an explicit XY boundary and zero Z exterior.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `dst` — Three independent result slices in XYZ order, each covering the requested samples.
pub fn gradient_into(
    src: View<f32, 3>,
    boundary: PlaneBoundary,
    dst: Vector3<ViewMut<f32, 3>>,
) -> Result<()> {
    gradient_windowed_into(matching(src, &dst[0])?, boundary, dst)
}
/// Write the symmetric Hessian with an explicit XY boundary and zero Z exterior.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.
pub fn hessian_into(
    src: View<f32, 3>,
    boundary: PlaneBoundary,
    dst: SymmetricMatrix3<ViewMut<f32, 3>>,
) -> Result<()> {
    hessian_windowed_into(matching(src, &dst.xx)?, boundary, dst)
}
/// Write the trace of the Hessian with an explicit XY boundary and zero Z exterior.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn laplacian_into(
    src: View<f32, 3>,
    boundary: PlaneBoundary,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    laplacian_windowed_into(matching(src, &dst)?, boundary, dst)
}

macro_rules! operation {
    ($name:ident,$output:ty,$help:literal) => {
        #[doc = $help]
        ///
        /// # Arguments
        ///
        /// * `src` — Center plane and its immediate Z neighbors, clipped to the volume.
        /// * `z` — Global plane index, starting at zero.
        /// * `dst` — One full XY plane per result component.
        pub fn $name(
            src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
            z: usize,
            dst: $output,
        ) -> Result<()> {
            compute(src, z, PlaneBoundary::Zero, dst)
        }
    };
}
operation!(
    gradient_plane_into,
    Vector3<&mut [f32]>,
    "Write X, Y and Z first differences on one plane with zero exterior."
);
/// Write the six Hessian components on one plane with zero exterior.
///
/// # Arguments
///
/// * `src` — Borrowed planes covering the clipped support at z.
/// * `z` — Global zero-based index of the output plane.
/// * `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.
pub fn hessian_plane_into(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    dst: SymmetricMatrix3<&mut [f32]>,
) -> Result<()> {
    hessian_plane_with_boundary_into(src, z, PlaneBoundary::Zero, dst)
}
operation!(
    laplacian_plane_into,
    [&mut [f32]; 1],
    "Write the sum of axial second differences on one plane with zero exterior."
);

#[inline]
fn first(a: f32, b: f32) -> f32 {
    (-0.5f32).mul_add(b, 0.5 * a)
}

#[inline]
fn second(a: f32, b: f32, c: f32) -> f32 {
    (-2f32).mul_add(b, a) + c
}

#[inline]
fn pixel<const N: usize>(
    get: impl Fn(isize, isize, isize) -> f32,
    dst: &mut [&mut [f32]; N],
    i: usize,
) {
    let (left, right) = (get(0, 0, -1), get(0, 0, 1));
    let (top, bottom) = (get(0, -1, 0), get(0, 1, 0));
    let (back, front) = (get(-1, 0, 0), get(1, 0, 0));
    if N == 3 {
        dst[0][i] = first(left, right);
        dst[1][i] = first(top, bottom);
        dst[2][i] = first(back, front);
        return;
    }
    let center = get(0, 0, 0);
    let xx = second(left, center, right);
    let yy = second(top, center, bottom);
    let zz = second(back, center, front);
    if N == 1 {
        dst[0][i] = (xx + yy) + zz;
        return;
    }
    // Preserve the host's intermediate Float32 stores without renting a plane.
    let dx = |z, y| first(get(z, y, -1), get(z, y, 1));
    let dy = |z| first(get(z, -1, 0), get(z, 1, 0));
    dst[0][i] = xx;
    dst[1][i] = first(dx(0, -1), dx(0, 1));
    dst[2][i] = first(dx(-1, 0), dx(1, 0));
    dst[3][i] = yy;
    dst[4][i] = first(dy(-1), dy(1));
    dst[5][i] = zz;
}

macro_rules! bounded {
    ($name:ident,$output:ty) => {
        /// XY replication leaves supplied Z neighbors unchanged.
        ///
        /// # Arguments
        ///
        /// * `src` — Center plane and its immediate Z neighbors, clipped to the volume.
        /// * `z` — Global plane index, starting at zero.
        /// * `boundary` — XY extension rule. The Z exterior remains zero.
        /// * `dst` — One full XY plane per result component.
        pub fn $name(
            src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
            z: usize,
            boundary: PlaneBoundary,
            dst: $output,
        ) -> Result<()> {
            compute(src, z, boundary, dst)
        }
    };
}
bounded!(gradient_plane_with_boundary_into, Vector3<&mut [f32]>);
/// Write the Hessian with an explicit XY boundary rule and zero Z exterior.
///
/// # Arguments
///
/// * `src` — Borrowed planes covering the clipped support at z.
/// * `z` — Global zero-based index of the output plane.
/// * `boundary` — Extension at the XY edges. Missing physical Z neighbors contribute zero.
/// * `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.
pub fn hessian_plane_with_boundary_into(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    boundary: PlaneBoundary,
    dst: SymmetricMatrix3<&mut [f32]>,
) -> Result<()> {
    compute(src, z, boundary, dst.into_upper_triangle())
}
bounded!(laplacian_plane_with_boundary_into, [&mut [f32]; 1]);

fn compute<const N: usize>(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    boundary: PlaneBoundary,
    dst: [&mut [f32]; N],
) -> Result<()> {
    let [d, h, w] = src.plane_extents();
    if z >= d || dst.iter().any(|a| a.len() != h * w) {
        return Err(ImageError::Coverage);
    }
    let inputs = src.require(z.saturating_sub(1)..z.saturating_add(2).min(d))?;
    // CPU tuning: resolve each owner once, including for edge pixels.
    // The center is always slot 1. Empty slices only occur at physical ends.
    let mut planes = [&[][..]; 3];
    for (slot, input) in planes[usize::from(z == 0)..].iter_mut().zip(inputs) {
        *slot = input.as_ref();
    }
    stencil(planes, h, w, boundary, dst);
    Ok(())
}

/// Write first differences in XYZ order for a full-XY interval.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `dst` — Three independent result slices in XYZ order, each covering the requested samples.
pub fn gradient_windowed_into(
    src: Window<f32, 3>,
    boundary: PlaneBoundary,
    dst: Vector3<ViewMut<f32, 3>>,
) -> Result<()> {
    interval(src, boundary, dst)
}
/// Write six independent Hessian components for a full-XY interval.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.
pub fn hessian_windowed_into(
    src: Window<f32, 3>,
    boundary: PlaneBoundary,
    dst: SymmetricMatrix3<ViewMut<f32, 3>>,
) -> Result<()> {
    interval(src, boundary, dst.into_upper_triangle())
}
/// Write the trace of the Hessian for a full-XY interval.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `dst` — Output view defining the requested global region.
pub fn laplacian_windowed_into(
    src: Window<f32, 3>,
    boundary: PlaneBoundary,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    interval(src, boundary, [dst])
}

fn interval<const N: usize>(
    src: Window<f32, 3>,
    boundary: PlaneBoundary,
    mut dst: [ViewMut<f32, 3>; N],
) -> Result<()> {
    let out = dst[0].region();
    let [depth, h, w] = src.shape().extents();
    if out.shape().extents()[1..] != [h, w] || dst.iter().any(|v| v.region() != out) {
        return Err(ImageError::Layout);
    }
    let support = src.require(out, [1, 0, 0])?;
    let plane = src.full_planes(support).ok_or(ImageError::Layout)?;
    let mut fields = dst.each_mut().map(|v| v.packed_mut(out));
    if fields.iter().any(Option::is_none) {
        return Err(ImageError::Layout);
    }
    let area = h as usize * w as usize;
    for (i, z) in (out.origin()[0]..out.end()[0]).enumerate() {
        let planes = [z.wrapping_sub(1), z, z + 1].map(|p| if p < depth { plane(p) } else { &[] });
        let targets = fields
            .each_mut()
            .map(|v| &mut v.as_deref_mut().unwrap()[i * area..(i + 1) * area]);
        stencil(planes, h as usize, w as usize, boundary, targets);
    }
    Ok(())
}

fn stencil<const N: usize>(
    planes: [&[f32]; 3],
    h: usize,
    w: usize,
    boundary: PlaneBoundary,
    mut dst: [&mut [f32]; N],
) {
    for y in 0..h {
        let start = y * w;
        let edge = |x: usize, dst: &mut [&mut [f32]; N]| {
            pixel(
                |dz, dy, dx| {
                    // Resolve each coordinate independently for mixed XY/XZ/YZ.
                    let (i, j) = match boundary {
                        PlaneBoundary::Replicate => (
                            x.saturating_add_signed(dx).min(w - 1),
                            y.saturating_add_signed(dy).min(h - 1),
                        ),
                        PlaneBoundary::Zero => {
                            let (i, j) = (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
                            if i >= w || j >= h {
                                return 0.;
                            }
                            (i, j)
                        }
                    };
                    planes[(dz + 1) as usize]
                        .get(j * w + i)
                        .copied()
                        .unwrap_or(0.)
                },
                dst,
                start + x,
            )
        };
        if planes[0].is_empty() || planes[2].is_empty() || y == 0 || y + 1 == h || w <= 2 {
            for x in 0..w {
                edge(x, &mut dst)
            }
            continue;
        }
        edge(0, &mut dst);
        // CPU tuning: resolve row ranges before the vectorizable loops. Each
        // component writes its final row directly, without a mixed-pass image.
        let row = |layer: usize, base: usize| &planes[layer][base..base + w];
        let (a, b, c) = (row(0, start), row(1, start), row(2, start));
        let (top, bottom) = (row(1, start - w), row(1, start + w));
        let range = start + 1..start + w - 1;
        if N == 3 {
            pairs(&mut dst[0][range.clone()], b, &b[2..]);
            pairs(&mut dst[1][range.clone()], &top[1..], &bottom[1..]);
            pairs(&mut dst[2][range], &a[1..], &c[1..]);
        } else if N == 1 {
            for (j, v) in dst[0][range].iter_mut().enumerate() {
                let x = j + 1;
                *v = (second(b[j], b[x], b[x + 1]) + second(top[x], b[x], bottom[x]))
                    + second(a[x], b[x], c[x]);
            }
        } else {
            let mid = &b[1..];
            diagonal(&mut dst[0][range.clone()], b, mid, &b[2..]);
            mixed(
                &mut dst[1][range.clone()],
                top,
                &top[2..],
                bottom,
                &bottom[2..],
            );
            mixed(&mut dst[2][range.clone()], a, &a[2..], c, &c[2..]);
            diagonal(&mut dst[3][range.clone()], &top[1..], mid, &bottom[1..]);
            mixed(
                &mut dst[4][range.clone()],
                &row(0, start - w)[1..],
                &row(0, start + w)[1..],
                &row(2, start - w)[1..],
                &row(2, start + w)[1..],
            );
            diagonal(&mut dst[5][range], &a[1..], mid, &c[1..]);
        }
        edge(w - 1, &mut dst);
    }
}

fn pairs(out: &mut [f32], a: &[f32], b: &[f32]) {
    for ((v, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *v = first(x, y)
    }
}
fn diagonal(out: &mut [f32], a: &[f32], b: &[f32], c: &[f32]) {
    for (((v, &x), &y), &z) in out.iter_mut().zip(a).zip(b).zip(c) {
        *v = second(x, y, z)
    }
}
fn mixed(out: &mut [f32], a: &[f32], b: &[f32], c: &[f32], d: &[f32]) {
    for ((((v, &x), &y), &z), &w) in out.iter_mut().zip(a).zip(b).zip(c).zip(d) {
        *v = first(first(x, y), first(z, w));
    }
}
