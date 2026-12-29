//! Slab structure tensors and global population PCA.
use crate::{
    derivative::derivative_windowed_into, region::Result, types::filled, view::matching, Gaussian,
    GaussianOptions, Halo, ImageError, Region, Shape, View, ViewMut, Window,
};

pub use crate::types::SymmetricMatrix3;

/// Compute six tensor components with temporary coefficients and scratch.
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

/// Compute a structure tensor field with temporary coefficients and scratch.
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
/// use chunkprocessing::{structure_tensor_windowed_into, SymmetricMatrix3, ViewMut, Window};
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// let ramp: [f32; 27] = std::array::from_fn(|i| (i % 3) as f32);
/// let src = Window::whole(&ramp, [3; 3])?;
/// let mut fields = [[0.; 27]; 6];
/// let dst = SymmetricMatrix3::from_upper_triangle(
///     fields.each_mut().map(|p| ViewMut::new(p, [3; 3]).unwrap())
/// );
/// structure_tensor_windowed_into(src, None, None, dst)?;
/// assert_eq!(fields.map(|p| p[13]), [1., 0., 0., 0., 0., 0.]);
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
/// Use [Self::workspace_len] and [Self::apply] for allocation-free execution.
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
        let filter =
            |(s, r)| Gaussian::with_options([s; 3], Some([r; 3]), GaussianOptions::XYZ_ZERO);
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
    pub fn workspace_len(&self, domain: Shape<3>, out: Region<3>) -> Result<usize> {
        let (s, p) = self.regions(domain, out)?;
        self.scratch_len(domain, s, p)
    }

    fn scratch_len(&self, domain: Shape<3>, s: Region<3>, p: Region<3>) -> Result<usize> {
        let tmp = self
            .initial
            .workspace_len(domain)?
            .max(self.integration.workspace_len(domain)?);
        let n = self.smoothed_len(s)?;
        p.shape()
            .elements()?
            .checked_mul(if self.integration.is_identity() { 3 } else { 4 })
            .and_then(|v| v.checked_add(n))
            .and_then(|v| v.checked_add(tmp))
            .ok_or(ImageError::Overflow)
    }

    /// Compute six tensor components with [Self::workspace_len] caller elements.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `work` — Float32 elements from workspace_len for the domain and output region.
    /// * `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.
    pub fn apply(
        &self,
        src: View<f32, 3>,
        work: &mut [f32],
        dst: SymmetricMatrix3<ViewMut<f32, 3>>,
    ) -> Result<()> {
        self.apply_windowed(matching(src, &dst.xx)?, work, dst)
    }

    /// Write six matrix entries to independently borrowed full-XY regions.
    /// All six views must have the same origin and shape.
    ///
    /// # Arguments
    ///
    /// * `src` — Logical source with all interior neighbors required for the destination
    ///   region.
    /// * `work` — Float32 elements from workspace_len for the domain and output region.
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
        let dst = dst.into_upper_triangle();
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
            self.initial.apply_windowed::<f32>(
                src,
                scratch,
                ViewMut::new(smoothed, s.shape().extents())?.at(s.origin())?,
            )?;
            Window::dense(
                domain,
                View::new(smoothed, s.shape().extents())?.at(s.origin())?,
            )?
        };
        for (axis, g) in gradients.chunks_exact_mut(n).enumerate() {
            derivative_windowed_into(
                window,
                2 - axis,
                1,
                ViewMut::new(g, p.shape().extents())?.at(p.origin())?,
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
            let products = Window::dense(
                domain,
                View::new(product, p.shape().extents())?.at(p.origin())?,
            )?;
            self.integration
                .apply_windowed::<f32>(products, scratch, d)?;
        }
        Ok(())
    }
}

/// Running multichannel statistics for principal component analysis.
pub struct Pca {
    sums: Vec<f64>,
    products: Vec<f64>,
    count: u64,
}
impl Pca {
    /// Allocate running covariance state for the requested channel count.
    ///
    /// # Arguments
    ///
    /// * `c` — Number of aligned component channels.
    pub fn new(c: usize) -> Result<Self> {
        if c < 2 {
            return Err(ImageError::Extent);
        }
        let n = c.checked_mul(c).ok_or(ImageError::Overflow)?;
        Ok(Self {
            sums: filled(c, 0.)?,
            products: filled(n, 0.)?,
            count: 0,
        })
    }
    /// Accumulate the next aligned component slices.
    ///
    /// # Arguments
    ///
    /// * `components` — One equally long slice per channel, in the order used to build the
    ///   model.
    pub fn update<T: Copy + Into<f64>>(&mut self, components: &[&[T]]) -> Result<()> {
        let c = self.sums.len();
        if components.len() != c || components.iter().any(|s| s.len() != components[0].len()) {
            return Err(ImageError::Buffer);
        }
        self.count = self
            .count
            .checked_add(components[0].len() as u64)
            .ok_or(ImageError::Overflow)?;
        for (i, &x) in components.iter().enumerate() {
            for &v in x {
                self.sums[i] += v.into()
            }
            for (j, &y) in components.iter().enumerate().skip(i) {
                let mut sum = self.products[i * c + j];
                for (&a, &b) in x.iter().zip(y) {
                    sum += a.into() * b.into();
                }
                self.products[i * c + j] = sum;
                self.products[j * c + i] = sum;
            }
        }
        Ok(())
    }
    /// Write the covariance matrix in row-major order.
    ///
    /// # Arguments
    ///
    /// * `dst` — Square row-major matrix with one row per channel.
    pub fn covariance_into(&self, dst: &mut [f64]) -> Result<()> {
        if self.count == 0 {
            return Err(ImageError::Extent);
        }
        if dst.len() != self.products.len() {
            return Err(ImageError::Buffer);
        }
        let c = self.sums.len();
        let n = self.count as f64;
        for (k, v) in dst.iter_mut().enumerate() {
            *v = self.products[k] / n - (self.sums[k / c] / n) * (self.sums[k % c] / n);
        }
        Ok(())
    }
    /// Solve the accumulated covariance problem. Supply C² scratch elements,
    /// then the output pair of C eigenvalues and C² row-major vector entries.
    ///
    /// # Arguments
    ///
    /// * `scratch` — C squared Float64 elements for the covariance solver.
    /// * `(values, rows)` — Space for C eigenvalues and C squared row-major eigenvector
    ///   entries.
    pub fn solve_into(
        &self,
        scratch: &mut [f64],
        (values, rows): (&mut [f64], &mut [f64]),
    ) -> Result<()> {
        if values.len() != self.sums.len() || rows.len() != self.products.len() {
            return Err(ImageError::Buffer);
        }
        let matrix = scratch.get_mut(..rows.len()).ok_or(ImageError::Workspace)?;
        self.covariance_into(matrix)?;
        jacobi::<true>(matrix, values, rows, |x| x.hypot(1.))
    }
}

/// Compute eigenvalues and eigenvectors of a real symmetric three-by-three matrix.
///
/// Return eigenvalues in descending algebraic order and their corresponding
/// unit eigenvectors as rows. The direction within a repeated eigenspace
/// is not unique. Nonfinite entries return [ImageError::Kernel]. For many
/// independent Float32 samples use [symmetric_eigensystem3_into].
///
/// # Arguments
///
/// * `matrix` — The six upper-triangular entries of one real symmetric matrix.
pub fn eigen3(matrix: SymmetricMatrix3<f64>) -> Result<([f64; 3], [[f64; 3]; 3])> {
    solve3(matrix.into_upper_triangle(), |x| x.hypot(1.))
}

// CPU numerics: the dense tensor and batched 3x3 paths use this specialization.
// After scaling a 3x3 matrix, |a_ii| <= 3 under orthogonal rotations.
// The off-diagonal cutoff bounds |tau| below 4e15, and |t| <= 1.
// Thus neither norm needs the overflow handling of a general hypot.
pub(crate) fn dense_eigen3(matrix: [f64; 6]) -> Result<([f64; 3], [[f64; 3]; 3])> {
    solve3(matrix, |x| x.mul_add(x, 1.).sqrt())
}

fn solve3(
    [a, b, c, d, e, f]: [f64; 6],
    norm: impl Fn(f64) -> f64,
) -> Result<([f64; 3], [[f64; 3]; 3])> {
    let mut values = [0.; 3];
    let mut vectors = [[0.; 3]; 3];
    jacobi::<true>(
        &mut [a, b, c, b, d, e, c, e, f],
        &mut values,
        vectors.as_flattened_mut(),
        norm,
    )?;
    Ok((values, vectors))
}

// Cyclic symmetric Jacobi rotations. Rotate eigenvector rows in place.
#[inline]
fn jacobi<const VECTORS: bool>(
    a: &mut [f64],
    values: &mut [f64],
    rows: &mut [f64],
    norm: impl Fn(f64) -> f64,
) -> Result<()> {
    let n = values.len();
    if a.iter().any(|x| !x.is_finite()) {
        return Err(ImageError::Kernel);
    }
    let scale = a.iter().fold(0f64, |m, v| m.max(v.abs()));
    if scale > 0. {
        for x in &mut *a {
            *x /= scale;
        }
    }
    if VECTORS {
        rows.fill(0.);
        for i in 0..n {
            rows[i * n + i] = 1.;
        }
    }
    for _ in 0..64 {
        let mut done = true;
        for i in 0..n {
            for j in i + 1..n {
                let b = a[i * n + j];
                if b.abs() <= 4. * f64::EPSILON {
                    continue;
                }
                done = false;
                let tau = (a[j * n + j] - a[i * n + i]) / (2. * b);
                let t = tau.signum() / (tau.abs() + norm(tau));
                let c = 1. / norm(t);
                let s = t * c;
                let rotate = |x, y| (c * x - s * y, s * x + c * y);
                for k in 0..n {
                    let (p, q) = (i * n + k, j * n + k);
                    if VECTORS {
                        (rows[p], rows[q]) = rotate(rows[p], rows[q]);
                    }
                    if k == i || k == j {
                        continue;
                    }
                    (a[p], a[q]) = rotate(a[p], a[q]);
                    a[k * n + i] = a[p];
                    a[k * n + j] = a[q];
                }
                a[i * n + i] -= t * b;
                a[j * n + j] += t * b;
                a[i * n + j] = 0.;
                a[j * n + i] = 0.;
            }
        }
        if done {
            for i in 0..n {
                values[i] = a[i * n + i] * scale;
            }
            for i in 0..n {
                for j in i + 1..n {
                    if values[j] > values[i] {
                        values.swap(i, j);
                        if VECTORS {
                            for k in 0..n {
                                rows.swap(i * n + k, j * n + k);
                            }
                        }
                    }
                }
            }
            return Ok(());
        }
    }
    Err(ImageError::Kernel)
}

mod batched;
pub use batched::{
    symmetric_eigensystem3_into, symmetric_eigenvalues3_into, symmetric_eigenvector3_into,
};
