//! Structure tensor fields for whole images and borrowed windows.
use super::{partial_windowed_into, Spatial, SymmetricField};
use crate::{
    region::Result, types::filled, view::matching, Gaussian, GaussianNumerics, Halo, ImageError,
    Region, Shape, SymmetricMatrix3, View, ViewMut, Window,
};

/// Compute the structure tensor at each sample to describe how intensity varies in different
/// directions. This call allocates temporary coefficients and scratch.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `sigma` — Initial smoothing as (scale, radius) in samples. None or zero scale skips this
///   stage.
/// * `rho` — Product integration as (scale, radius) in samples. None or zero scale skips this
///   stage.
/// * `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.
pub fn structure_tensor_into<const D: usize>(
    src: View<f32, D>,
    sigma: Option<(f64, usize)>,
    rho: Option<(f64, usize)>,
    dst: SymmetricField<'_, D>,
) -> Result<()>
where
    Shape<D>: Spatial<D>,
{
    StructureTensor::new(sigma, rho)?.apply(src, dst)
}

/// Compute the structure tensor in the requested region using neighboring samples from the
/// window. This call allocates temporary coefficients and scratch.
///
/// `sigma` smooths the image and `rho` smooths the gradient products.
/// Each is an optional (standard deviation, radius) pair in samples.
/// Use [StructureTensor] to reuse coefficients and supply scratch.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `sigma` — Initial smoothing as (scale, radius) in samples. None or zero scale skips this
///   stage.
/// * `rho` — Product integration as (scale, radius) in samples. None or zero scale skips this
///   stage.
/// * `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.
///
/// ```
/// use chunkprocessing::{Shape, structure_tensor_windowed_into, SymmetricMatrix3, ViewMut, Window};
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// let ramp: [f32; 27] = std::array::from_fn(|i| (i % 3) as f32);
/// let shape = Shape::new([3; 3])?;
/// let src = Window::whole(&ramp, shape)?;
/// let mut fields = [[0.; 27]; 6];
/// let [xx, xy, xz, yy, yz, zz] = fields.each_mut().map(|p| ViewMut::new(p, shape));
/// let dst = SymmetricMatrix3::from_array([xx?, xy?, xz?, yy?, yz?, zz?]);
/// structure_tensor_windowed_into(src, None, None, dst)?;
/// assert_eq!(fields.map(|p| p[13]), [1., 0., 0., 0., 0., 0.]); // true
/// # Ok(())
/// # }
/// ```
pub fn structure_tensor_windowed_into<const D: usize>(
    src: Window<f32, D>,
    sigma: Option<(f64, usize)>,
    rho: Option<(f64, usize)>,
    dst: SymmetricField<'_, D>,
) -> Result<()>
where
    Shape<D>: Spatial<D>,
{
    Shape::<D>::tensor(&StructureTensor::new(sigma, rho)?, src, None, dst)
}

/// Reusable structure tensor filter. Each output matrix is the outer product
/// of the image gradient, optionally smoothed over a neighborhood.
/// Use [Self::required_workspace] and [Self::apply_with_workspace] for allocation-free execution.
pub struct StructureTensor {
    initial: Gaussian,
    integration: Gaussian,
}

impl StructureTensor {
    /// Prepare optional smoothing of the input (`sigma`) and gradient products
    /// (`rho`). Each pair gives the standard deviation and radius in samples.
    /// Omit either stage with `None` or a zero standard deviation.
    ///
    /// # Arguments
    ///
    /// * `sigma` — Initial smoothing as (scale, radius) in samples. None or zero scale skips
    ///   this stage.
    /// * `rho` — Product integration as (scale, radius) in samples. None or zero scale skips
    ///   this stage.
    pub fn new(sigma: Option<(f64, usize)>, rho: Option<(f64, usize)>) -> Result<Self> {
        let filter = |(s, r)| {
            Gaussian::with_options([s; 3], Some([r; 3]), GaussianNumerics::COMPACT_F32)
                .map(|g| g.boundary(crate::Boundary::Constant(0.)))
        };
        Ok(Self {
            initial: filter(sigma.unwrap_or((0., 0)))?,
            integration: filter(rho.unwrap_or((0., 0)))?,
        })
    }
    pub(super) fn regions(
        &self,
        domain: Shape<3>,
        out: Region<3>,
    ) -> Result<(Region<3>, Region<3>)> {
        if out.shape().extents()[1..] != domain.extents()[1..] {
            return Err(ImageError::Layout);
        }
        let expand = |r: Region<3>, n| r.expand(Halo::new([n, 0, 0], [n, 0, 0]), domain);
        let product = expand(out, self.integration.radii()[0] as u64)?;
        Ok((expand(product, 1)?, product))
    }
    fn smoothed_len(&self, s: Region<3>) -> Result<usize> {
        if self.initial.is_identity() {
            Ok(0)
        } else {
            s.shape().elements()
        }
    }
    /// Return the number of Float32 scratch elements needed to emit a planar tile or full-XY slab.
    ///
    /// # Arguments
    ///
    /// * `domain` — Full physical image shape, including parts outside the borrowed region.
    /// * `out` — Global output region. In 3D this must span both X and Y.
    pub fn required_workspace<const D: usize>(
        &self,
        domain: Shape<D>,
        out: Region<D>,
    ) -> Result<usize>
    where
        Shape<D>: Spatial<D>,
    {
        Shape::<D>::workspace(self, domain, out)
    }

    pub(super) fn scratch_len(
        &self,
        domain: Shape<3>,
        s: Region<3>,
        p: Region<3>,
    ) -> Result<usize> {
        let tmp = self
            .initial
            .required_workspace(domain)?
            .max(self.integration.required_workspace(domain)?);
        let n = self.smoothed_len(s)?;
        p.shape()
            .elements()?
            .checked_mul(if self.integration.is_identity() { 3 } else { 4 })
            .and_then(|v| v.checked_add(n))
            .and_then(|v| v.checked_add(tmp))
            .ok_or(ImageError::Overflow)
    }

    /// Compute the three or six independent tensor components for a complete image.
    ///
    /// This temporarily allocates [`Self::required_workspace`] Float32 elements.
    /// Planar scratch holds rolling rows. In 3D the gradients occupy three full volumes. For bounded slabs
    /// use [`Self::apply_windowed`] with caller storage.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input image in YX or ZYX order.
    /// * `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.
    pub fn apply<const D: usize>(&self, src: View<f32, D>, dst: SymmetricField<'_, D>) -> Result<()>
    where
        Shape<D>: Spatial<D>,
    {
        Shape::<D>::tensor(
            self,
            matching(src, Shape::<D>::first_matrix(&dst))?,
            None,
            dst,
        )
    }

    /// Compute the structure tensor using caller-provided scratch.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `work` — Float32 elements from required_workspace for the domain and output region.
    /// * `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.
    pub fn apply_with_workspace<const D: usize>(
        &self,
        src: View<f32, D>,
        work: &mut [f32],
        dst: SymmetricField<'_, D>,
    ) -> Result<()>
    where
        Shape<D>: Spatial<D>,
    {
        self.apply_windowed(matching(src, Shape::<D>::first_matrix(&dst))?, work, dst)
    }

    /// Compute the structure tensor for a planar tile or a slab of full XY planes.
    /// All views must have the same origin and shape. Supply a halo of the two
    /// active radii plus one sample, clipped only at physical edges.
    ///
    /// # Arguments
    ///
    /// * `src` — Logical source with all interior neighbors required for the destination
    ///   region.
    /// * `work` — Float32 elements from required_workspace for the domain and output region.
    /// * `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.
    pub fn apply_windowed<const D: usize>(
        &self,
        src: Window<f32, D>,
        work: &mut [f32],
        dst: SymmetricField<'_, D>,
    ) -> Result<()>
    where
        Shape<D>: Spatial<D>,
    {
        Shape::<D>::tensor(self, src, Some(work), dst)
    }

    pub(super) fn execute(
        &self,
        src: Window<f32, 3>,
        work: Option<&mut [f32]>,
        dst: SymmetricMatrix3<ViewMut<f32, 3>>,
    ) -> Result<()> {
        let domain = src.shape();
        let out = dst.xx.region();
        let dst = dst.into_array();
        if dst.iter().any(|d| d.region() != out) {
            return Err(ImageError::Layout);
        }
        let (s, p) = self.regions(domain, out)?;
        src.require(s, [self.initial.radii()[0] as u64, 0, 0])?;
        let len = self.scratch_len(domain, s, p)?;
        let mut temporary;
        let work = match work {
            Some(work) => work.get_mut(..len).ok_or(ImageError::Workspace)?,
            None => {
                temporary = filled(len, 0.)?;
                &mut temporary
            }
        };
        let n = p.shape().elements()?;
        let (smoothed, rest) = work.split_at_mut(self.smoothed_len(s)?);
        let (gradients, rest) = rest.split_at_mut(3 * n);
        let (product, scratch) =
            rest.split_at_mut(if self.integration.is_identity() { 0 } else { n });
        let window = if self.initial.is_identity() {
            src
        } else {
            self.initial.convolve_windowed::<f32>(
                src,
                scratch,
                ViewMut::new(smoothed, s.shape())?.at(s.origin())?,
            )?;
            Window::singleton(domain, View::new(smoothed, s.shape())?.at(s.origin())?)?
        };
        for (axis, g) in gradients.chunks_exact_mut(n).enumerate() {
            partial_windowed_into(
                window,
                2 - axis,
                1,
                ViewMut::new(g, p.shape())?.at(p.origin())?,
            )?;
        }
        for ((i, j), mut d) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
            .into_iter()
            .zip(dst)
        {
            let multiply = |k: usize| gradients[i * n + k] * gradients[j * n + k];
            if self.integration.is_identity() {
                let mut values = (0..n).map(multiply);
                for pos in out.rows() {
                    for v in d.row_mut(pos) {
                        *v = values.next().unwrap();
                    }
                }
                continue;
            }
            for (k, v) in product.iter_mut().enumerate() {
                *v = multiply(k);
            }
            let products =
                Window::singleton(domain, View::new(product, p.shape())?.at(p.origin())?)?;
            self.integration
                .convolve_windowed::<f32>(products, scratch, d)?;
        }
        Ok(())
    }
}

// For planar tiles each pass needs only the contributing rows. Rows are
// indexed by global Y modulo the live support, including at a clipped edge.
struct Rows {
    gradients: Region<2>,
    smooth: Region<2>,
    initial: usize,
    samples: usize,
    products: usize,
    total: usize,
}
impl StructureTensor {
    fn rows(&self, domain: Shape<2>, out: Region<2>) -> Result<Rows> {
        let expand = |r: Region<2>, n| r.expand(Halo::new([n; 2], [n; 2]), domain);
        let gradients = expand(out, self.integration.radii()[1] as u64)?;
        let smooth = expand(gradients, 1)?;
        let [h, _] = domain.extents();
        let rows = |n: usize| n.min(usize::try_from(h).unwrap_or(usize::MAX));
        let sw = smooth.shape().local_extents()?[1];
        let pw = gradients.shape().local_extents()?[1];
        let ow = out.shape().local_extents()?[1];
        let size = |n, w: usize| rows(n).checked_mul(w).ok_or(ImageError::Overflow);
        let initial = size(self.initial.weights[1].len(), sw)?;
        let samples = size(3, sw)?;
        let products = size(self.integration.weights[1].len().max(1), ow)?;
        let total = [initial, samples, pw, products, products, products]
            .into_iter()
            .try_fold(0usize, |a, n| a.checked_add(n).ok_or(ImageError::Overflow))?;
        Ok(Rows {
            gradients,
            smooth,
            initial,
            samples,
            products,
            total,
        })
    }
    pub(super) fn workspace_xy(&self, domain: Shape<2>, out: Region<2>) -> Result<usize> {
        Ok(self.rows(domain, out)?.total)
    }

    pub(super) fn execute_xy(
        &self,
        src: Window<f32, 2>,
        work: Option<&mut [f32]>,
        dst: super::SymmetricField<2>,
    ) -> Result<()> {
        use super::finite_difference::first;
        use crate::convolution::gaussian::zero_columns;
        let mut dst = dst.into_array();
        let out = dst[0].region();
        if dst.iter().any(|d| d.region() != out) {
            return Err(ImageError::Layout);
        }
        let Rows {
            gradients,
            smooth,
            initial,
            samples,
            products,
            total,
        } = self.rows(src.shape(), out)?;
        let a = &self.initial.weights[1];
        let b = &self.integration.weights[1];
        let required = src.require(smooth, [(a.len() / 2) as u64; 2])?;
        let mut owned;
        let work = match work {
            None => {
                owned = filled(total, 0.)?;
                &mut owned[..]
            }
            Some(w) => w.get_mut(..total).ok_or(ImageError::Workspace)?,
        };
        let [h, w] = src.shape().extents();
        let sw = smooth.shape().local_extents()?[1];
        let pw = gradients.shape().local_extents()?[1];
        let ow = out.shape().local_extents()?[1];
        let (initial, rest) = work.split_at_mut(initial);
        let (samples, rest) = rest.split_at_mut(samples);
        let (tmp, products_buf) = rest.split_at_mut(pw);
        let mut sy = smooth.start[0];
        let mut py = gradients.start[0];
        let mut oy = out.start[0];
        for y in required.start[0]..required.end[0] {
            if !a.is_empty() {
                horizontal(src, y, smooth.start[1], a, slot(initial, sw, y));
            }
            // Drain the final edge once its last physical neighbor arrives.
            while sy < smooth.end[0] && ready(sy, a.len() / 2, y, h) {
                let row = slot(samples, sw, sy);
                if a.is_empty() {
                    horizontal(src, sy, smooth.start[1], a, row);
                } else {
                    zero_columns(a, sy, h, row, |j| read_slot(initial, sw, j));
                }
                while py < gradients.end[0] && ready(py, 1, sy, h) {
                    let current = read_slot(samples, sw, py);
                    let neighbor = |y| {
                        if y < h {
                            read_slot(samples, sw, y)
                        } else {
                            &[]
                        }
                    };
                    let top = neighbor(py.wrapping_sub(1));
                    let bottom = neighbor(py + 1);
                    let gp = |x: u64| {
                        let i = (x - smooth.start[1]) as usize;
                        let dy = first(
                            top.get(i).copied().unwrap_or_default(),
                            bottom.get(i).copied().unwrap_or_default(),
                        );
                        let dx = first(
                            if x > 0 { current[i - 1] } else { 0. },
                            if x + 1 < w { current[i + 1] } else { 0. },
                        );
                        [dx, dy]
                    };
                    for ((i, j), cache) in [(0, 0), (0, 1), (1, 1)]
                        .into_iter()
                        .zip(products_buf.chunks_exact_mut(products))
                    {
                        for (v, x) in tmp.iter_mut().zip(gradients.start[1]..gradients.end[1]) {
                            let g = gp(x);
                            *v = g[i] * g[j];
                        }
                        let v = View::new(tmp, Shape::new([1, pw as u64])?)?
                            .at([py, gradients.start[1]])?;
                        horizontal(
                            Window::singleton(src.shape(), v)?,
                            py,
                            out.start[1],
                            b,
                            slot(cache, ow, py),
                        );
                    }
                    while oy < out.end[0] && ready(oy, b.len() / 2, py, h) {
                        for (field, cache) in
                            dst.iter_mut().zip(products_buf.chunks_exact(products))
                        {
                            let row = field.row_mut([oy, out.start[1]]);
                            if b.is_empty() {
                                row.copy_from_slice(cache)
                            } else {
                                zero_columns(b, oy, h, row, |j| read_slot(cache, ow, j));
                            }
                        }
                        oy += 1;
                    }
                    py += 1;
                }
                sy += 1;
            }
        }
        debug_assert_eq!(oy, out.end[0]);
        Ok(())
    }
}
fn ready(center: u64, r: usize, last: u64, height: u64) -> bool {
    center.saturating_add(r as u64).min(height - 1) <= last
}
fn slot(buf: &mut [f32], width: usize, y: u64) -> &mut [f32] {
    let i = (y % (buf.len() / width) as u64) as usize * width;
    &mut buf[i..i + width]
}
fn read_slot(buf: &[f32], width: usize, y: u64) -> &[f32] {
    let i = (y % (buf.len() / width) as u64) as usize * width;
    &buf[i..i + width]
}
fn horizontal(src: Window<f32, 2>, y: u64, x: u64, k: &[f64], out: &mut [f32]) {
    use crate::convolution::gaussian::{add_scaled, zero_row, zero_x};
    let width = src.shape().extents()[1];
    if k.is_empty() {
        let mut i = 0;
        while i < out.len() {
            let row = src.span([y, x + i as u64]);
            let n = row.len().min(out.len() - i);
            out[i..i + n].copy_from_slice(&row[..n]);
            i += n;
        }
    } else if x == 0 && src.span([y, 0]).len() as u64 == width {
        zero_x(k, src.span([y, 0]), out);
    } else {
        zero_row(k, out, |dx, weight, start, acc| {
            let x0 = x as i128 + start as i128 + dx;
            let mut j = (-x0).max(0) as usize;
            while j < acc.len() && x0 + (j as i128) < width as i128 {
                let row = src.span([y, (x0 + j as i128) as u64]);
                add_scaled(weight)(row, &mut acc[j..]);
                j += row.len();
            }
        });
    }
}
