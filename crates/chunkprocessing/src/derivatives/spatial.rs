//! Static dispatch by spatial rank. The volume implementations keep their
//! full-plane paths. An XY stencil never requests or computes a Z component.
use super::{
    finite_difference::{first, interval, second},
    sobel, StructureTensor,
};
use crate::{
    region::Result, Boundary, ImageError, Region, Shape, SymmetricMatrix2, SymmetricMatrix3,
    Vector2, Vector3, ViewMut, Window,
};

/// Independent destination views in X, Y or X, Y, Z order.
pub type GradientField<'a, const D: usize> = <Shape<D> as Spatial<D>>::Vector<ViewMut<'a, f32, D>>;
/// Writable upper triangle in XX, XY, YY or XX, XY, XZ, YY, YZ, ZZ order.
pub type SymmetricField<'a, const D: usize> = <Shape<D> as Spatial<D>>::Matrix<ViewMut<'a, f32, D>>;

/// Associate each image rank with the matching Cartesian field types.
/// The source shape chooses this implementation at compile time.
pub trait Spatial<const D: usize> {
    /// Vector2 for a plane or Vector3 for a volume.
    type Vector<C>;
    /// SymmetricMatrix2 for a plane or SymmetricMatrix3 for a volume.
    type Matrix<C>;
    #[doc(hidden)]
    fn first_vector<C>(v: &Self::Vector<C>) -> &C;
    #[doc(hidden)]
    fn first_matrix<C>(v: &Self::Matrix<C>) -> &C;
    #[doc(hidden)]
    fn gradient(src: Window<f32, D>, b: Boundary, dst: Self::Vector<ViewMut<f32, D>>)
        -> Result<()>;
    #[doc(hidden)]
    fn hessian(src: Window<f32, D>, b: Boundary, dst: Self::Matrix<ViewMut<f32, D>>) -> Result<()>;
    #[doc(hidden)]
    fn laplacian(src: Window<f32, D>, b: Boundary, dst: ViewMut<f32, D>) -> Result<()>;
    #[doc(hidden)]
    fn sobel(src: Window<f32, D>, dst: ViewMut<f32, D>) -> Result<()>;
    #[doc(hidden)]
    fn tensor(
        plan: &StructureTensor,
        src: Window<f32, D>,
        work: Option<&mut [f32]>,
        dst: Self::Matrix<ViewMut<f32, D>>,
    ) -> Result<()>;
    #[doc(hidden)]
    fn workspace(plan: &StructureTensor, domain: Shape<D>, out: Region<D>) -> Result<usize>;
}

macro_rules! components {
    ($vec:ident,$mat:ident) => {
        type Vector<C> = $vec<C>;
        type Matrix<C> = $mat<C>;
        fn first_vector<C>(v: &Self::Vector<C>) -> &C {
            &v.0[0]
        }
        fn first_matrix<C>(v: &Self::Matrix<C>) -> &C {
            &v.xx
        }
    };
}
impl Spatial<3> for Shape<3> {
    components!(Vector3, SymmetricMatrix3);
    fn gradient(src: Window<f32, 3>, b: Boundary, dst: GradientField<3>) -> Result<()> {
        interval(src, b, dst.0)
    }
    fn hessian(src: Window<f32, 3>, b: Boundary, dst: SymmetricField<3>) -> Result<()> {
        interval(src, b, dst.into_array())
    }
    fn laplacian(src: Window<f32, 3>, b: Boundary, dst: ViewMut<f32, 3>) -> Result<()> {
        interval(src, b, [dst])
    }
    fn sobel(src: Window<f32, 3>, dst: ViewMut<f32, 3>) -> Result<()> {
        sobel::volume(src, dst)
    }
    fn tensor(
        plan: &StructureTensor,
        src: Window<f32, 3>,
        work: Option<&mut [f32]>,
        dst: SymmetricField<3>,
    ) -> Result<()> {
        plan.execute(src, work, dst)
    }
    fn workspace(plan: &StructureTensor, domain: Shape<3>, out: Region<3>) -> Result<usize> {
        let (s, p) = plan.regions(domain, out)?;
        plan.scratch_len(domain, s, p)
    }
}
impl Spatial<2> for Shape<2> {
    components!(Vector2, SymmetricMatrix2);
    fn gradient(src: Window<f32, 2>, b: Boundary, dst: GradientField<2>) -> Result<()> {
        stencil::<2, false>(src, b, dst.0)
    }
    fn hessian(src: Window<f32, 2>, b: Boundary, dst: SymmetricField<2>) -> Result<()> {
        stencil::<3, false>(src, b, dst.into_array())
    }
    fn laplacian(src: Window<f32, 2>, b: Boundary, dst: ViewMut<f32, 2>) -> Result<()> {
        stencil::<1, false>(src, b, [dst])
    }
    fn sobel(src: Window<f32, 2>, dst: ViewMut<f32, 2>) -> Result<()> {
        stencil::<1, true>(src, Boundary::default(), [dst])
    }
    fn tensor(
        plan: &StructureTensor,
        src: Window<f32, 2>,
        work: Option<&mut [f32]>,
        dst: SymmetricField<2>,
    ) -> Result<()> {
        plan.execute_xy(src, work, dst)
    }
    fn workspace(plan: &StructureTensor, domain: Shape<2>, out: Region<2>) -> Result<usize> {
        plan.workspace_xy(domain, out)
    }
}

#[inline]
fn pixel<const N: usize, const SOBEL: bool>(
    get: impl Fn(i128, i128) -> f32,
    out: &mut [&mut [f32]; N],
    i: usize,
) {
    let (l, r, t, b) = (get(0, -1), get(0, 1), get(-1, 0), get(1, 0));
    if SOBEL {
        let (ul, ur, bl, br) = (get(-1, -1), get(-1, 1), get(1, -1), get(1, 1));
        let dx = ((ur - ul) + 2. * (r - l) + (br - bl)) * 0.25;
        let dy = ((bl - ul) + 2. * (b - t) + (br - ur)) * 0.25;
        out[0][i] = (dx * dx + dy * dy).sqrt();
    } else if N == 2 {
        out[0][i] = first(l, r);
        out[1][i] = first(t, b);
    } else {
        let c = get(0, 0);
        let (xx, yy) = (second(l, c, r), second(t, c, b));
        if N == 1 {
            out[0][i] = xx + yy;
        } else {
            out[0][i] = xx;
            out[1][i] = first(first(get(-1, -1), get(-1, 1)), first(get(1, -1), get(1, 1)));
            out[2][i] = yy;
        }
    }
}

fn stencil<const N: usize, const SOBEL: bool>(
    src: Window<f32, 2>,
    b: Boundary,
    mut dst: [ViewMut<f32, 2>; N],
) -> Result<()> {
    b.validate()?;
    let region = dst[0].region();
    if dst.iter().any(|d| d.region() != region) {
        return Err(ImageError::Layout);
    }
    src.require_boundary(region, [1; 2], b)?;
    let [h, w] = src.shape().extents();
    for [y, x0] in region.rows() {
        let mut out = dst.each_mut().map(|d| d.row_mut([y, x0]));
        let mut i = 0;
        while i < out[0].len() {
            let x = x0 + i as u64;
            // Resolve owners once per contiguous interior run. At a tile seam
            // the 3x3 stencil can touch several independently borrowed buffers.
            if y > 0 && y + 1 < h && x > 0 && x + 1 < w {
                let rows = [y - 1, y, y + 1].map(|j| src.span([j, x - 1]));
                let n = rows.iter().fold(out[0].len() - i, |n, row| {
                    n.min(row.len().saturating_sub(2))
                });
                if n > 0 {
                    for j in 0..n {
                        pixel::<N, SOBEL>(
                            |dy, dx| rows[(1 + dy) as usize][j + (1 + dx) as usize],
                            &mut out,
                            i + j,
                        );
                    }
                    i += n;
                    continue;
                }
            }
            pixel::<N, SOBEL>(
                |dy, dx| {
                    b.map(y as i128 + dy, h)
                        .zip(b.map(x as i128 + dx, w))
                        .map_or_else(|| b.fill() as f32, |(q, p)| src.span([q, p])[0])
                },
                &mut out,
                i,
            );
            i += 1;
        }
    }
    Ok(())
}
