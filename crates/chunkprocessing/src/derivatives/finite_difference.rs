//! Finite differences on YX images, ZYX volumes and borrowed windows.
use super::spatial::{GradientField, Spatial, SymmetricField};
use crate::{
    convolution::{Axis, Kernel},
    region::Result,
    view::matching,
    Boundary, ImageError, PlaneWindow, Shape, SymmetricMatrix3, Vector3, View, ViewMut, Window,
};

const FIRST: &[f32] = &[0.5, 0., -0.5];
const SECOND: &[f32] = &[1., -2., 1.];

/// Differentiate a Float32 image along one axis with a centered finite difference.
///
/// The kernel borrows fixed coefficients and needs no scratch storage. The
/// first derivative of a rising unit ramp is +1 away from the boundary.
///
/// ```
/// use chunkprocessing::{convolution::Axis, derivatives::Partial, Boundary, Shape, View, ViewMut};
/// let shape = Shape::new([1, 1, 3])?;
/// let dx = Partial::new(Axis::X, 1)?.boundary(Boundary::Nearest);
/// let mut dst = [0.; 3];
/// dx.convolve(View::new(&[1., 2., 3.], shape)?, ViewMut::new(&mut dst, shape)?)?;
/// assert_eq!(dst, [0.5, 1., 0.5]); // true
/// # Ok::<(), chunkprocessing::ImageError>(())
/// ```
pub struct Partial(Kernel<'static, f32>);

impl Partial {
    /// Select a centered stencil at unit sample spacing with zero exterior.
    ///
    /// * `axis` — Spatial coordinate along which to differentiate.
    /// * `order` — Derivative order from 1 through 6.
    pub fn new(axis: Axis, order: usize) -> Result<Self> {
        // Convolution order. A positive offset in the kernel samples a lower index.
        let taps: &'static [f32] = match order {
            1 => FIRST,
            2 => SECOND,
            3 => &[0.5, -1., 0., 1., -0.5],
            4 => &[1., -4., 6., -4., 1.],
            5 => &[0.5, -2., 2.5, 0., -2.5, 2., -0.5],
            6 => &[1., -6., 15., -20., 15., -6., 1.],
            _ => return Err(ImageError::Kernel),
        };
        Ok(Self(Kernel::axis(axis, taps)?))
    }

    /// Choose how to extend the image at both ends of the selected axis.
    ///
    /// * `boundary` — Extension rule. A constant fill must be finite.
    #[must_use]
    pub fn boundary(self, boundary: Boundary) -> Self {
        Self(self.0.boundary(boundary))
    }

    /// Set exterior rules from a shared image boundary configuration.
    ///
    /// * `boundaries` — Rules in YX or ZYX order. Only the derivative axis needs neighbors.
    #[must_use]
    pub fn boundaries<const D: usize>(self, boundaries: [Boundary; D]) -> Self {
        let boundaries = crate::region::axes3(boundaries, Boundary::default());
        Self(self.0.boundaries(boundaries))
    }

    /// Compute the partial derivative over a complete image.
    ///
    /// * `src` — Full YX or ZYX input image. Use Axis::X or Axis::Y for YX.
    /// * `dst` — Writable image with the same shape.
    pub fn convolve<const D: usize>(&self, src: View<f32, D>, dst: ViewMut<f32, D>) -> Result<()> {
        self.0.convolve_with_workspace(src, &mut [], dst)
    }

    /// Differentiate the requested region without copying the input halo.
    ///
    /// * `src` — Input window covering the stencil, including any wrapped neighbors.
    /// * `dst` — Output view defining the requested global region.
    pub fn convolve_windowed(&self, src: Window<f32, 3>, dst: ViewMut<f32, 3>) -> Result<()> {
        self.0.convolve_windowed(src, &mut [], dst)
    }
}

/// Compute a partial derivative along one axis of a complete image.
///
/// Samples outside the image count as zero. The first-order stencil
/// computes `(next - previous) / 2`, so a rising ramp gives a positive
/// interior result. Use [Partial] to choose a different exterior and [`partial_windowed_into`] for a subregion.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `axis` — Zero-based array axis in YX or ZYX order.
/// * `order` — Finite difference order from 1 through 6.
/// * `dst` — Writable view of the target shape, with one result per output position.
///
/// # Example
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{derivatives::partial_into, Shape, View, ViewMut};
///
/// let shape = Shape::new([1, 1, 3])?;
/// let src = View::new(&[1.0, 2.0, 3.0], shape)?;
/// let mut dst = [0.0; 3];
/// partial_into(src, 2, 1, ViewMut::new(&mut dst, shape)?)?;
/// assert_eq!(dst, [1.0, 1.0, -1.0]); // true
/// # Ok(())
/// # }
/// ```
pub fn partial_into<const D: usize>(
    src: View<f32, D>,
    axis: usize,
    order: usize,
    dst: ViewMut<f32, D>,
) -> Result<()> {
    if axis >= D {
        return Err(ImageError::Axis);
    }
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    let axis = axis + (3 - D);
    partial_windowed_into(matching(src, &dst)?, axis, order, dst)
}

/// Compute the same partial derivative as [`partial_into`] over the destination region.
/// Supply neighboring samples across chunk boundaries. Only samples outside
/// the logical image count as zero.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `axis` — Index in array order, 0 for Z, 1 for Y or 2 for X.
/// * `order` — Finite difference order from 1 through 6.
/// * `dst` — Output view defining the requested global region.
pub fn partial_windowed_into(
    src: Window<f32, 3>,
    axis: usize,
    order: usize,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    let axis = *[Axis::Z, Axis::Y, Axis::X]
        .get(axis)
        .ok_or(ImageError::Axis)?;
    Partial::new(axis, order)?.convolve_windowed(src, dst)
}

/// Estimate the intensity gradient along X and Y, and along Z in a volume.
///
/// Each component uses the centered difference `(next - previous) / 2`
/// with unit voxel spacing. For example, if intensity increases by one
/// per step along X, the interior X component is `+1`.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `boundary` — Physical XY extension rule. The Z exterior is zero.
/// * `dst` — A Vector2 of X, Y views or a Vector3 of X, Y, Z views with the same region.
pub fn gradient_into<const D: usize>(
    src: View<f32, D>,
    boundary: Boundary,
    dst: GradientField<'_, D>,
) -> Result<()>
where
    Shape<D>: Spatial<D>,
{
    gradient_windowed_into(
        matching(src, Shape::<D>::first_vector(&dst))?,
        boundary,
        dst,
    )
}
/// Compute the Hessian, the symmetric matrix of second derivatives of image intensity at each voxel.
///
/// The diagonal entries XX, YY and (in 3D) ZZ measure curvature along each axis.
/// The mixed entries XY, XZ and YZ measure how the slope along one axis
/// changes along another. For example, at an interior voxel the intensity
/// function `x² + 3xy` gives XX = 2 and XY = 3.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `boundary` — Physical XY extension rule. The Z exterior is zero.
/// * `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.
pub fn hessian_into<const D: usize>(
    src: View<f32, D>,
    boundary: Boundary,
    dst: SymmetricField<'_, D>,
) -> Result<()>
where
    Shape<D>: Spatial<D>,
{
    hessian_windowed_into(
        matching(src, Shape::<D>::first_matrix(&dst))?,
        boundary,
        dst,
    )
}
/// Compute the Laplacian as XX + YY in a plane or XX + YY + ZZ in a volume.
/// A bright peak on a darker background gives a negative response at its center.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `boundary` — Physical XY extension rule. The Z exterior is zero.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn laplacian_into<const D: usize>(
    src: View<f32, D>,
    boundary: Boundary,
    dst: ViewMut<f32, D>,
) -> Result<()>
where
    Shape<D>: Spatial<D>,
{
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
            compute(src, z, Boundary::Constant(0.), dst.into())
        }
    };
}
operation!(
    gradient_plane_into,
    Vector3<&mut [f32]>,
    "Estimate the X, Y and Z components of the intensity gradient on one XY plane.

Use the adjacent planes for the Z derivative and zero outside the volume.
As in [`gradient_into`], a unit rise along X gives an interior X component of +1."
);
/// Compute the six second derivatives that describe local curvature on one XY plane.
/// Use zero outside the volume and the same component order as [`hessian_into`].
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
    hessian_plane_with_boundary_into(src, z, Boundary::Constant(0.), dst)
}
operation!(
    laplacian_plane_into,
    [&mut [f32]; 1],
    "Compute the Laplacian on one XY plane by summing the three axial second differences.

Use the adjacent planes for the Z term and zero outside the volume."
);

#[inline]
pub(super) fn first(a: f32, b: f32) -> f32 {
    0.5f32.mul_add(b, -0.5 * a)
}

#[inline]
pub(super) fn second(a: f32, b: f32, c: f32) -> f32 {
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
    ($name:ident,$output:ty,$help:literal) => {
        #[doc = $help]
        ///
        /// The boundary rule applies only at the physical X and Y edges.
        /// The Z derivative uses the adjacent planes and zero beyond the volume.
        ///
        /// # Arguments
        ///
        /// * `src` — Center plane and its immediate Z neighbors, clipped to the volume.
        /// * `z` — Global plane index, starting at zero.
        /// * `boundary` — Physical XY extension rule. The Z exterior is zero.
        /// * `dst` — One full XY plane per result component.
        pub fn $name(
            src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
            z: usize,
            boundary: Boundary,
            dst: $output,
        ) -> Result<()> {
            compute(src, z, boundary, dst.into())
        }
    };
}
bounded!(
    gradient_plane_with_boundary_into,
    Vector3<&mut [f32]>,
    "Estimate the intensity gradient on one XY plane using the selected XY exterior.

The X, Y and Z components follow the sign convention of [`gradient_plane_into`]."
);
/// Compute the six Hessian components on one XY plane using the selected XY exterior.
/// The rule applies only in X and Y. Samples beyond the volume in Z count as zero.
///
/// # Arguments
///
/// * `src` — Borrowed planes covering the clipped support at z.
/// * `z` — Global zero-based index of the output plane.
/// * `boundary` — Physical XY extension rule. The Z exterior is zero.
/// * `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.
pub fn hessian_plane_with_boundary_into(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    boundary: Boundary,
    dst: SymmetricMatrix3<&mut [f32]>,
) -> Result<()> {
    compute(src, z, boundary, dst.into_array())
}
bounded!(
    laplacian_plane_with_boundary_into,
    [&mut [f32]; 1],
    "Compute the Laplacian on one XY plane using the selected XY exterior."
);

fn compute<const N: usize>(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    boundary: Boundary,
    dst: [&mut [f32]; N],
) -> Result<()> {
    boundary.validate()?;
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

/// Compute the same intensity gradient as [gradient_into] for an XY tile or full-XY slab.
/// Supply a one-sample halo clipped at physical edges. A periodic tile must cover any wrapped axis.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `boundary` — Physical XY extension rule. The Z exterior is zero.
/// * `dst` — A Vector2 of X, Y views or a Vector3 of X, Y, Z views with the same region.
pub fn gradient_windowed_into<const D: usize>(
    src: Window<f32, D>,
    boundary: Boundary,
    dst: GradientField<'_, D>,
) -> Result<()>
where
    Shape<D>: Spatial<D>,
{
    Shape::<D>::gradient(src, boundary, dst)
}
/// Compute the same second derivatives as [hessian_into] for an XY tile or full-XY slab.
/// Supply a one-sample halo clipped at physical edges. A periodic tile must cover any wrapped axis.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `boundary` — Physical XY extension rule. The Z exterior is zero.
/// * `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.
pub fn hessian_windowed_into<const D: usize>(
    src: Window<f32, D>,
    boundary: Boundary,
    dst: SymmetricField<'_, D>,
) -> Result<()>
where
    Shape<D>: Spatial<D>,
{
    Shape::<D>::hessian(src, boundary, dst)
}
/// Compute the Laplacian for an XY tile or full-XY slab using the same stencil as [`laplacian_into`].
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `boundary` — Physical XY extension rule. The Z exterior is zero.
/// * `dst` — Output view defining the requested global region.
pub fn laplacian_windowed_into<const D: usize>(
    src: Window<f32, D>,
    boundary: Boundary,
    dst: ViewMut<f32, D>,
) -> Result<()>
where
    Shape<D>: Spatial<D>,
{
    Shape::<D>::laplacian(src, boundary, dst)
}

pub(super) fn interval<const N: usize>(
    src: Window<f32, 3>,
    boundary: Boundary,
    mut dst: [ViewMut<f32, 3>; N],
) -> Result<()> {
    boundary.validate()?;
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
    boundary: Boundary,
    mut dst: [&mut [f32]; N],
) {
    for y in 0..h {
        let start = y * w;
        let edge = |x: usize, dst: &mut [&mut [f32]; N]| {
            pixel(
                |dz, dy, dx| {
                    // Resolve each coordinate independently for mixed XY/XZ/YZ.
                    let Some(i) = boundary.offset(x, dx as i64, w) else {
                        return boundary.fill() as f32;
                    };
                    let Some(j) = boundary.offset(y, dy as i64, h) else {
                        return boundary.fill() as f32;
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

// Evaluate the centered Partial stencils at a single supported vertex
// without writing whole derivative planes. XYZ offsets refer to the lower
// cell layer (planes[1]) and the upper one (planes[2]).
#[inline]
pub(crate) fn wide_first(a: f64, b: f64) -> f64 {
    f64::from(FIRST[0]) * b + f64::from(FIRST[2]) * a
}

#[inline]
pub(crate) fn gradient_vertex<T: crate::Scalar>(
    p: &[&[T]; 4],
    w: usize,
    i: usize,
    k: usize,
) -> [f64; 3] {
    let v = p[k];
    [
        wide_first(v[i - 1].into(), v[i + 1].into()),
        wide_first(v[i - w].into(), v[i + w].into()),
        wide_first(p[k - 1][i].into(), p[k + 1][i].into()),
    ]
}

pub(crate) fn hessian_vertex<T: crate::Scalar>(
    p: &[&[T]; 4],
    w: usize,
    i: usize,
    k: usize,
) -> [f64; 6] {
    let v = p[k];
    let center = v[i].into();
    // Difference the neighbors against the center before summing so
    // a large common offset does not overflow the -2*center term.
    let diag = |a: T, b: T| (a.into() - center) + (b.into() - center);
    let dx = |k: usize, j: usize| wide_first(p[k][j - 1].into(), p[k][j + 1].into());
    let dy = |k: usize| wide_first(p[k][i - w].into(), p[k][i + w].into());
    [
        diag(v[i - 1], v[i + 1]),
        wide_first(dx(k, i - w), dx(k, i + w)),
        wide_first(dx(k - 1, i), dx(k + 1, i)),
        diag(v[i - w], v[i + w]),
        wide_first(dy(k - 1), dy(k + 1)),
        diag(p[k - 1][i], p[k + 1][i]),
    ]
}
