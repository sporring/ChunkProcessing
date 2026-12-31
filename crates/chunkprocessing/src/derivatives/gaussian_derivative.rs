use super::OperatorSample;
use crate::{convolution::smoothing, Boundary};
use crate::{region::Result, Gaussian, GaussianNumerics, ImageError, Scalar, Shape, View, ViewMut};

/// Specify how much to smooth and which derivative to take along each image axis.
///
/// Use [Self::convolve] for floating results or [Self::convolve_integer]
/// for matching integer output.
/// A first derivative gives a positive response on a rising ramp.
#[derive(Clone, Copy, Debug)]
pub struct GaussianPartial {
    pub(crate) sigma: [f64; 3],
    pub(crate) orders: [u8; 3],
    pub(crate) radius: Option<[usize; 3]>,
    pub(crate) boundaries: [Boundary; 3],
    axes: [usize; 3],
}

impl GaussianPartial {
    /// Select Gaussian scales and derivative orders with zero exterior.
    /// The default radius is `floor(4σ + 0.5)` on each axis. Construction allocates
    /// no storage for coefficients or image data.
    ///
    /// # Arguments
    ///
    /// * `sigma` — Finite, nonnegative YX or ZYX standard deviations in samples. Zero skips the axis.
    /// * `orders` — YX or ZYX derivative orders from 0 to 6. Zero smooths an active axis.
    ///   Use all zeros only with [crate::convolution::gaussian_propagate_into].
    ///
    /// ```
    /// use chunkprocessing::{derivatives::GaussianPartial, Boundary};
    /// // Differentiate along X and smooth along Z and Y.
    /// let dx = GaussianPartial::new([1.; 3], [0, 0, 1])?.boundary(Boundary::Reflect);
    /// # Ok::<(), chunkprocessing::ImageError>(())
    /// ```
    pub fn new<const D: usize>(sigma: [f64; D], orders: [u8; D]) -> Result<Self> {
        let sigma = crate::region::spatial(sigma, 0.)?;
        let orders = crate::region::spatial(orders, 0)?;
        if sigma.iter().any(|&s| !s.is_finite() || s < 0.) || orders.iter().any(|&o| o > 6) {
            return Err(ImageError::Kernel);
        }
        Ok(Self {
            sigma,
            orders,
            radius: None,
            boundaries: Default::default(),
            axes: [0, 1, 2],
        })
    }

    /// Override the automatic support of each Gaussian kernel.
    ///
    /// * `radius` — Half widths in samples in YX or ZYX order. Each active kernel has
    ///   `2 * radius + 1` taps. Skipped axes stay inactive.
    #[must_use]
    pub fn with_radius<const D: usize>(mut self, radius: [usize; D]) -> Self {
        let radius = crate::region::axes3(radius, 0);
        self.radius = Some(radius);
        self
    }

    /// Choose how to extend the image at every physical edge.
    ///
    /// * `boundary` — Rule for all axes. Constant fills must be finite.
    #[must_use]
    pub fn boundary(self, boundary: Boundary) -> Self {
        self.boundaries([boundary; 3])
    }

    /// Choose a separate exterior rule for each spatial axis.
    ///
    /// * `boundaries` — Rules in YX or ZYX order, independent of the order of computation.
    #[must_use]
    pub fn boundaries<const D: usize>(mut self, boundaries: [Boundary; D]) -> Self {
        let boundaries = crate::region::axes3(boundaries, Boundary::default());
        self.boundaries = boundaries;
        self
    }

    /// Change the order of evaluation while keeping all settings on their original axes.
    /// The default is YX or ZYX. Reordering can change rounding and the integer workspace
    /// requirement. Query storage after setting the order.
    ///
    /// * `axes` — Permutation of array axes in YX or ZYX order, including skipped axes.
    pub fn axis_order<const D: usize>(mut self, axes: [usize; D]) -> Result<Self> {
        let axes = crate::region::spatial_order(axes)?;
        let mut sorted = axes;
        sorted.sort_unstable();
        if sorted != [0, 1, 2] {
            return Err(ImageError::Axis);
        }
        self.axes = axes;
        Ok(self)
    }

    // Only the active coordinates matter. Python may put skipped axes last.
    fn first_axis(&self) -> Option<usize> {
        if self.orders.iter().copied().map(usize::from).sum::<usize>() == 1
            && self
                .axes
                .into_iter()
                .filter(|&axis| self.sigma[axis] > 0.)
                .is_sorted()
        {
            self.orders.iter().position(|&n| n == 1)
        } else {
            None
        }
    }

    /// Return the preferred floating workspace in destination elements.
    /// A first partial in YX or ZYX order uses one XY plane per intermediate result
    /// (zero, one or two planes). Other orders use one longest line.
    /// Filter coefficients are allocated separately.
    ///
    /// * `shape` — Full YX or ZYX image dimensions.
    pub fn required_workspace<const D: usize>(&self, shape: Shape<D>) -> Result<usize> {
        if D == 2 && (self.sigma[0] != 0. || self.orders[0] != 0) {
            return Err(ImageError::Axis);
        }
        let shape = shape.spatial()?;
        validate(self)?;
        if self.first_axis().is_some() {
            let count = self.sigma.iter().filter(|&&s| s > 0.).count();
            crate::convolution::rolling::workspace(shape, count.saturating_sub(1))
        } else {
            Ok(*shape.local_extents()?.iter().max().unwrap())
        }
    }

    /// Compute a floating-point Gaussian partial using the preferred workspace.
    /// The filter evaluates a single first derivative in YX or ZYX order plane by plane.
    /// Mixed derivatives, higher orders and other active axis orders use lines.
    ///
    /// * `src` — Packed YX or ZYX image with integer or floating samples.
    /// * `dst` — Matching Float32 or Float64 image. Each axis stores in this precision.
    pub fn convolve<T: Scalar, U: OperatorSample, const D: usize>(
        &self,
        src: View<T, D>,
        dst: ViewMut<U, D>,
    ) -> Result<()> {
        dst.check_packed(src.shape())?;
        src.into_packed()?;
        let n = self.required_workspace(src.shape())?;
        let mut work = crate::types::filled(n, U::default())?;
        self.convolve_with_workspace(src, &mut work, dst)
    }

    /// Compute a floating-point Gaussian partial using caller-owned scratch.
    /// A single longest line also suffices when the preferred planes would
    /// exceed your memory budget. Both routes use the same filter coefficients.
    ///
    /// * `src` — Packed YX or ZYX input image.
    /// * `work` — [Self::required_workspace] destination elements or one longest line.
    ///   Each active axis separately allocates its Float64 coefficients.
    /// * `dst` — Matching Float32 or Float64 image.
    pub fn convolve_with_workspace<T: Scalar, U: OperatorSample, const D: usize>(
        &self,
        src: View<T, D>,
        work: &mut [U],
        dst: ViewMut<U, D>,
    ) -> Result<()> {
        if D == 2 && (self.sigma[0] != 0. || self.orders[0] != 0) {
            return Err(ImageError::Axis);
        }
        let (src, dst) = (src.spatial()?, dst.spatial()?);
        dst.check_packed(src.shape())?;
        src.into_packed()?;
        let n = self.required_workspace(src.shape())?;
        let planes = self.first_axis().filter(|_| work.len() >= n);
        if planes.is_none() && work.len() < *src.shape().local_extents()?.iter().max().unwrap() {
            return Err(ImageError::Workspace);
        }
        let mut plan =
            Gaussian::with_options(self.sigma, self.radius, GaussianNumerics::FOUR_SIGMA_F64)?
                .boundaries(self.boundaries);
        for (axis, k) in plan.weights.iter_mut().enumerate() {
            differentiate(k, self.orders[axis], self.sigma[axis])?;
        }
        if planes.is_some() {
            smoothing::gaussian_passes(src, &plan, planes, work, dst)
        } else {
            lines(src, self, &plan.weights, work, dst)
        }
    }

    pub(crate) fn passes(&self) -> [(usize, Boundary); 3] {
        self.axes.map(|axis| (axis, self.boundaries[axis]))
    }
}

pub(super) fn validate(params: &GaussianPartial) -> Result<()> {
    if params.orders == [0; 3] || params.boundaries.iter().any(|b| b.validate().is_err()) {
        return Err(ImageError::Kernel);
    }
    Ok(())
}

// CPU numerics: scale coefficients once, before taking any pixel differences.
// For a fixed finite support, σ^n can overflow even when the tap is representable.
fn scale(mut value: f64, sigma: f64, power: f64, order: u8) -> f64 {
    if power.is_normal() {
        return value / power;
    }
    for _ in 0..order {
        value /= sigma;
    }
    value
}

pub(super) fn first_weight(weight: f64, distance: usize, sigma: f64) -> f64 {
    if weight == 0. || distance == 0 {
        return 0.;
    }
    scale(weight * distance as f64, sigma, sigma * sigma, 2)
}

pub(super) fn differentiate(k: &mut [f64], order: u8, sigma: f64) -> Result<()> {
    if k.is_empty() || order == 0 {
        return Ok(());
    }
    let r = k.len() / 2;
    if order == 1 {
        for (i, tap) in k[..=r].iter_mut().enumerate() {
            *tap = first_weight(*tap, r - i, sigma);
        }
        return Ok(());
    }
    // Evaluate the probabilists' Hermite polynomial in dimensionless
    // coordinates. Delay division by σ^n until after multiplication by G.
    let power = sigma.powi(i32::from(order));
    for (i, tap) in k[..=r].iter_mut().enumerate() {
        if *tap == 0. || (i == r && order % 2 == 1) {
            *tap = 0.;
            continue;
        }
        let x = (r - i) as f64 / sigma;
        let (mut prev, mut p) = (1., x);
        for j in 1..order {
            (prev, p) = (p, x.mul_add(p, -f64::from(j) * prev));
        }
        *tap = scale(*tap * p, sigma, power, order);
        if !tap.is_finite() {
            return Err(ImageError::Kernel);
        }
    }
    Ok(())
}

// Low-memory path. Keep the original integers through the first sum and
// reuse the destination for subsequent passes, preserving one line at a time.
fn lines<T: Scalar, U: OperatorSample>(
    src: View<T, 3>,
    params: &GaussianPartial,
    taps: &[Vec<f64>; 3],
    work: &mut [U],
    dst: ViewMut<U, 3>,
) -> Result<()> {
    let shape = src.shape().local_extents()?;
    let dst = dst.packed_for(src.shape())?;
    let src = src.into_packed()?;
    let n = src.len();
    let mut first = true;
    for (axis, boundary) in params.passes() {
        let k = &taps[axis];
        if k.is_empty() {
            continue;
        }
        let odd = params.orders[axis] % 2 == 1;
        let stride = shape[axis + 1..].iter().product::<usize>();
        let len = shape[axis];
        let line = &mut work[..len];
        // CPU tuning: a first even derivative or smoothing pass can read
        // contiguous spans directly from the immutable volume.
        if first && !odd && stride > 1 {
            let group = stride * len;
            for (input, output) in src.chunks_exact(group).zip(dst.chunks_exact_mut(group)) {
                for (i, row) in output.chunks_exact_mut(stride).enumerate() {
                    smoothing::columns(k, boundary, boundary.fill(), input, i, row);
                }
            }
            first = false;
            continue;
        }
        for base in (0..n).step_by(len * stride) {
            for j in base..base + stride {
                let opts = (k.as_slice(), boundary, boundary.fill(), odd);
                if first {
                    // Keep the original integers through the first sum. In
                    // particular, adjacent UInt32 values may coincide in f32.
                    derivative_line(opts, &src[j..], stride, &mut dst[j..], stride, len);
                } else {
                    for (i, v) in line.iter_mut().enumerate() {
                        *v = dst[j + i * stride];
                    }
                    derivative_line(opts, line, 1, &mut dst[j..], stride, len);
                }
            }
        }
        first = false;
    }
    if first {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = U::truncate(v.into());
        }
    }
    Ok(())
}

fn derivative_line<T: Scalar, U: Scalar>(
    (k, boundary, cval, odd): (&[f64], Boundary, f64, bool),
    line: &[T],
    step: usize,
    dst: &mut [U],
    stride: usize,
    len: usize,
) {
    let r = k.len() / 2;
    let left = r.min(len);
    let right = len.saturating_sub(r).max(left);
    // CPU numerics: symmetric/antisymmetric pairs, farthest first.
    let pair = |a: T, b: T| {
        if odd {
            b.into() - a.into()
        } else {
            a.into() + b.into()
        }
    };
    for i in (0..left).chain(right..len) {
        let get = |d| {
            boundary
                .offset(i, d, len)
                .map_or(cval, |q| line[q * step].into())
        };
        let mut sum = if odd {
            0.
        } else {
            k[r].mul_add(line[i * step].into(), 0.)
        };
        for (t, &weight) in k[..r].iter().enumerate() {
            let d = (r - t) as i64;
            let v = if odd {
                get(d) - get(-d)
            } else {
                get(d) + get(-d)
            };
            sum = weight.mul_add(v, sum);
        }
        dst[i * stride] = U::truncate(sum);
    }
    // CPU tuning: accumulate the interior in fixed-size runs
    // before scattering a completed line back to its own axis.
    for i in (left..right).step_by(64) {
        let mut acc = [0.; 64];
        let sums = &mut acc[..64.min(right - i)];
        if !odd {
            for (j, s) in sums.iter_mut().enumerate() {
                *s = k[r].mul_add(line[(i + j) * step].into(), 0.);
            }
        }
        for (t, &weight) in k[..r].iter().enumerate() {
            let d = r - t;
            for (j, s) in sums.iter_mut().enumerate() {
                *s = weight.mul_add(pair(line[(i + j - d) * step], line[(i + j + d) * step]), *s);
            }
        }
        for (offset, &s) in sums.iter().enumerate() {
            dst[(i + offset) * stride] = U::truncate(s);
        }
    }
}
