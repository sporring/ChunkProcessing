//! Structure tensor fields for whole volumes and borrowed windows.
use super::partial_windowed_into;
use crate::{
    region::Result, types::filled, view::matching, Gaussian, GaussianNumerics, Halo, ImageError,
    Region, Shape, SymmetricMatrix3, View, ViewMut, Window,
};

/// Compute the structure tensor at each voxel to describe how intensity varies in different
/// directions. This call allocates temporary coefficients and scratch.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `sigma` — Initial smoothing as (scale, radius) in samples. None or zero scale skips this
///   stage.
/// * `rho` — Product integration as (scale, radius) in samples. None or zero scale skips this
///   stage.
/// * `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.
pub fn structure_tensor_into(
    src: View<f32, 3>,
    sigma: Option<(f64, usize)>,
    rho: Option<(f64, usize)>,
    dst: SymmetricMatrix3<ViewMut<f32, 3>>,
) -> Result<()> {
    structure_tensor_windowed_into(matching(src, &dst.xx)?, sigma, rho, dst)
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
/// * `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.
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
pub fn structure_tensor_windowed_into(
    src: Window<f32, 3>,
    sigma: Option<(f64, usize)>,
    rho: Option<(f64, usize)>,
    dst: SymmetricMatrix3<ViewMut<f32, 3>>,
) -> Result<()> {
    StructureTensor::new(sigma, rho)?.execute(src, None, dst)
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
    fn regions(&self, domain: Shape<3>, out: Region<3>) -> Result<(Region<3>, Region<3>)> {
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
    /// Return the number of Float32 scratch elements needed to emit a full-XY region.
    ///
    /// # Arguments
    ///
    /// * `domain` — Full physical image shape, including parts outside the borrowed region.
    /// * `out` — Global full-XY output region whose depth and position determine required
    ///   scratch.
    pub fn required_workspace(&self, domain: Shape<3>, out: Region<3>) -> Result<usize> {
        let (s, p) = self.regions(domain, out)?;
        self.scratch_len(domain, s, p)
    }

    fn scratch_len(&self, domain: Shape<3>, s: Region<3>, p: Region<3>) -> Result<usize> {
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

    /// Compute the six structure tensor components for a complete image.
    ///
    /// This temporarily allocates [`Self::required_workspace`] Float32 elements.
    /// The gradient fields alone occupy three full volumes. For bounded slabs
    /// use [`Self::apply_windowed`] with caller storage.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input image in ZYX order.
    /// * `dst` — Six writable images with the same shape in XX, XY, XZ, YY, YZ, ZZ order.
    pub fn apply(&self, src: View<f32, 3>, dst: SymmetricMatrix3<ViewMut<f32, 3>>) -> Result<()> {
        self.execute(matching(src, &dst.xx)?, None, dst)
    }

    /// Compute the six components of the structure tensor using caller-provided scratch.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `work` — Float32 elements from required_workspace for the domain and output region.
    /// * `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.
    pub fn apply_with_workspace(
        &self,
        src: View<f32, 3>,
        work: &mut [f32],
        dst: SymmetricMatrix3<ViewMut<f32, 3>>,
    ) -> Result<()> {
        self.apply_windowed(matching(src, &dst.xx)?, work, dst)
    }

    /// Compute the structure tensor for a slab, writing its six components to independent buffers
    /// covering the same XY planes.
    /// All six views must have the same origin and shape.
    ///
    /// # Arguments
    ///
    /// * `src` — Logical source with all interior neighbors required for the destination
    ///   region.
    /// * `work` — Float32 elements from required_workspace for the domain and output region.
    /// * `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.
    pub fn apply_windowed(
        &self,
        src: Window<f32, 3>,
        work: &mut [f32],
        dst: SymmetricMatrix3<ViewMut<f32, 3>>,
    ) -> Result<()> {
        self.execute(src, Some(work), dst)
    }

    fn execute(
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
