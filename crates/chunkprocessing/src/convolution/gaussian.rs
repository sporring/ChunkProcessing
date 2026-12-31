//! Separable smoothing with temporary or caller-owned scratch.
use crate::{
    region::Result, view::matching, Boundary, ImageError, Region, Scalar as Pixel, Shape, View,
    ViewMut, Window,
};

use super::{rolling, GaussianNumerics, GaussianSupport, PassOrder, Precision};

/// Separable smoothing with reusable normalized taps, indexed in YX or ZYX order.
///
/// Start with [Self::new] and [Self::convolve] for a complete image.
/// [Self::convolve_windowed] uses the same taps across independently owned planes.
/// Use [Self::boundary] for a common exterior rule or [Self::boundaries] for
/// different rules on each axis. [Self::with_options] sets support, pass order,
/// precision and integer conversion independently of the exterior.
pub struct Gaussian {
    pub(super) numerics: GaussianNumerics,
    pub(crate) boundaries: [Boundary; 3],
    pub(crate) weights: [Vec<f64>; 3],
}

/// Allocation-free StackProcessing pass description. The optional size is
/// the public odd window length, unlike the radii accepted by Gaussian.
#[derive(Clone, Copy, Debug)]
pub struct GaussianPass {
    sigma: f64,
    count: usize,
}

impl GaussianPass {
    /// Plan a nonnegative scale and an optional odd width. Zero scale skips the pass.
    ///
    /// # Arguments
    ///
    /// * `sigma` — Smoothing standard deviation in samples. Zero skips smoothing.
    /// * `window_size` — Optional odd support width including the center.
    pub fn new(sigma: f64, window_size: Option<u32>) -> Result<Self> {
        if !sigma.is_finite() || sigma < 0. {
            return Err(ImageError::Kernel);
        }
        let width = window_size.unwrap_or_else(|| ((2. * sigma + 1.).ceil() as u32) | 1);
        if width.is_multiple_of(2) || width > i32::MAX as u32 {
            return Err(ImageError::Kernel);
        }
        Ok(Self {
            sigma,
            count: if sigma == 0. { 0 } else { width as usize },
        })
    }

    /// Return whether this axis needs no smoothing pass.
    pub fn is_identity(self) -> bool {
        self.count == 0
    }
    /// Return the number of input samples needed on either side of each output sample.
    pub fn radius(self) -> usize {
        self.count / 2
    }
    /// Return the length of the coefficient buffer for [Self::write_taps].
    pub fn tap_count(self) -> usize {
        self.count
    }

    /// Write the Gaussian coefficients for this axis into an exactly sized buffer without
    /// allocating a temporary.
    ///
    /// # Arguments
    ///
    /// * `dst` — Exactly tap_count() float elements. An identity pass uses an empty slice.
    pub fn write_taps(self, dst: &mut [f32]) -> Result<()> {
        self.fill(dst)
    }

    // Resident plans store both profiles in f64. Round Float32 taps
    // before summing and again after division, including for split calls.
    fn fill<T: Copy + From<f32> + Into<f64>>(self, dst: &mut [T]) -> Result<()> {
        if dst.len() != self.count {
            return Err(ImageError::Buffer);
        }
        if self.is_identity() {
            return Ok(());
        }
        let mut total = 0f32;
        for (i, tap) in dst.iter_mut().enumerate() {
            let v = coefficient(self.sigma, i.abs_diff(self.radius())) as f32;
            total += v;
            *tap = T::from(v);
        }
        for tap in dst {
            *tap = T::from((*tap).into() as f32 / total);
        }
        Ok(())
    }
}

fn coefficient(sigma: f64, offset: usize) -> f64 {
    if offset == 0 {
        return 1.;
    }
    let variance = sigma * sigma;
    // At any positive integer offset a subnormal variance gives zero
    // weight in Float64. Avoid dividing by a rounded-to-zero variance.
    if variance < f64::MIN_POSITIVE {
        return 0.;
    }
    let d = offset as f64;
    (-0.5 / variance * (d * d)).exp()
}

fn width(radius: usize) -> Result<usize> {
    radius
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or(ImageError::Overflow)
}

fn weights(sigma: f64, radius: Option<usize>, numerics: GaussianNumerics) -> Result<Vec<f64>> {
    if !sigma.is_finite() || sigma < 0. {
        return Err(ImageError::Kernel);
    }
    let count = match (radius, numerics.support) {
        (Some(r), _) => width(r)?,
        (None, GaussianSupport::Compact) => GaussianPass::new(sigma, None)?.tap_count(),
        (None, GaussianSupport::FourSigma) => width((4. * sigma + 0.5) as usize)?,
    };
    if numerics.support == GaussianSupport::Compact && count > i32::MAX as usize {
        return Err(ImageError::Kernel);
    }
    if sigma == 0. {
        return Ok(Vec::new());
    }
    let mut w = Vec::new();
    w.try_reserve_exact(count)
        .map_err(|_| ImageError::Overflow)?;
    w.resize(count, 0.);
    match numerics.precision {
        Precision::F32 => GaussianPass { sigma, count }.fill(&mut w)?,
        Precision::F64 => normalized_into(sigma, &mut w),
    }
    Ok(w)
}

pub(crate) fn normalized_into(sigma: f64, w: &mut [f64]) {
    let r = w.len() / 2;
    for (i, tap) in w.iter_mut().enumerate() {
        *tap = coefficient(sigma, i.abs_diff(r));
    }
    let total = pairwise_sum(w);
    for v in w {
        *v /= total;
    }
}

// CPU numerics (notes/CPU.md): match NumPy's contiguous double reduction.
// One ulp in the denominator can change the truncated integer result.
fn pairwise_sum(values: &[f64]) -> f64 {
    if values.len() > 128 {
        let half = (values.len() / 2) / 8 * 8;
        return pairwise_sum(&values[..half]) + pairwise_sum(&values[half..]);
    }
    let (groups, tail) = values.as_chunks::<8>();
    let mut lanes = [0.; 8];
    for group in groups {
        for (sum, &v) in lanes.iter_mut().zip(group) {
            *sum += v
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let partial = ((a + b) + (c + d)) + ((e + f) + (g + h));
    tail.iter().fold(partial, |sum, &v| sum + v)
}

/// Smooth a complete image with a Gaussian filter, allocating coefficients and scratch for this
/// call. See [Gaussian::convolve] for reuse.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `sigma` — YX or ZYX standard deviations in samples. Zero skips the corresponding pass.
/// * `radius` — Optional YX or ZYX half widths, overriding the automatic support rule.
/// * `numerics` — Pass order, support and arithmetic settings.
/// * `boundary` — Exterior rule on every axis. Use [Gaussian] for different rules per axis.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn gaussian_into<T: crate::Scalar, const D: usize>(
    src: View<T, D>,
    sigma: [f64; D],
    radius: Option<[usize; D]>,
    numerics: GaussianNumerics,
    boundary: Boundary,
    dst: ViewMut<T, D>,
) -> Result<()> {
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    let sigma = crate::region::spatial(sigma, 0.)?;
    let radius = radius.map(|r| crate::region::spatial(r, 0)).transpose()?;
    gaussian_windowed_into(matching(src, &dst)?, sigma, radius, numerics, boundary, dst)
}

/// Apply Gaussian smoothing to the requested XY planes, allocating coefficients and scratch for
/// this call.
/// For repeated calls use [Gaussian::new], [Gaussian::required_workspace] and
/// [Gaussian::convolve_windowed] to reuse both.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `sigma` — ZYX standard deviations in samples. Zero skips the corresponding pass.
/// * `radius` — Optional ZYX half widths, overriding the automatic support rule.
/// * `numerics` — Pass order, support and arithmetic settings.
/// * `boundary` — Exterior rule on every axis. Use [Gaussian] for different rules per axis.
/// * `dst` — Output view defining the requested global region.
pub fn gaussian_windowed_into<T: Pixel>(
    src: Window<T, 3>,
    sigma: [f64; 3],
    radius: Option<[usize; 3]>,
    numerics: GaussianNumerics,
    boundary: Boundary,
    dst: ViewMut<T, 3>,
) -> Result<()> {
    Gaussian::with_options(sigma, radius, numerics)?
        .boundary(boundary)
        .convolve_automatic(src, dst)
}

impl Gaussian {
    /// Prepare separable YX or ZYX smoothing with zero exterior, four-sigma
    /// support, Float64 accumulation and truncating integer stores.
    ///
    /// # Arguments
    ///
    /// * `sigma` — YX or ZYX standard deviations in samples. Zero skips the corresponding pass.
    pub fn new<const D: usize>(sigma: [f64; D]) -> Result<Self> {
        Self::with_options(sigma, None, GaussianNumerics::default())
    }

    /// Prepare a Gaussian filter with explicit numerical settings and zero exterior.
    /// Integer conversion occurs after each active pass. Both input arrays use YX or ZYX
    /// order, even when the filter starts with X.
    ///
    /// # Arguments
    ///
    /// * `sigma` — YX or ZYX standard deviations in samples. Zero skips the corresponding pass.
    /// * `radius` — Optional YX or ZYX half widths, overriding the automatic support rule.
    /// * `numerics` — Pass order, support and arithmetic settings.
    ///
    /// This example changes only integer rounding for a three-tap filter with zero exterior.
    ///
    /// ```
    /// use chunkprocessing::{Shape, Gaussian, GaussianNumerics, Rounding, View, ViewMut};
    /// let shape = Shape::new([1, 1, 3])?;
    /// let src = View::new(&[0u16, 2, 0], shape)?;
    /// let numerics = GaussianNumerics { rounding: Rounding::NearestEven, ..Default::default() };
    /// let g = Gaussian::with_options([0., 0., 1.], Some([0, 0, 1]), numerics)?;
    /// let mut out = [0; 3];
    /// g.convolve(src, ViewMut::new(&mut out, shape)?)?;
    /// assert_eq!(out, [1, 1, 1]); // true
    /// # Ok::<(), chunkprocessing::ImageError>(())
    /// ```
    pub fn with_options<const D: usize>(
        sigma: [f64; D],
        radius: Option<[usize; D]>,
        numerics: GaussianNumerics,
    ) -> Result<Self> {
        let sigma = crate::region::spatial(sigma, 0.)?;
        let radius = radius.map(|r| crate::region::spatial(r, 0)).transpose()?;
        let axis = |i: usize| weights(sigma[i], radius.map(|r| r[i]), numerics);
        Ok(Self {
            numerics,
            boundaries: [Boundary::default(); 3],
            weights: [axis(0)?, axis(1)?, axis(2)?],
        })
    }

    /// Choose how the Gaussian filter samples beyond the physical image boundary.
    /// The coefficients and workspace requirements stay the same.
    ///
    /// # Arguments
    ///
    /// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require
    ///   real input samples.
    #[must_use]
    pub fn boundary(self, boundary: Boundary) -> Self {
        self.boundaries([boundary; 3])
    }

    /// Set a separate exterior rule for each spatial axis, replacing any previous rules.
    /// The order is YX or ZYX, independent of the order of the filter passes.
    ///
    /// # Arguments
    ///
    /// * `boundaries` — Rules in YX or ZYX order. Only the Z rule affects the required plane halo.
    #[must_use]
    pub fn boundaries<const D: usize>(mut self, boundaries: [Boundary; D]) -> Self {
        let boundaries = crate::region::axes3(boundaries, Boundary::default());
        self.boundaries = boundaries;
        self
    }

    /// Return whether the filter skips every axis. If so, the caller can reuse the input directly.
    pub fn is_identity(&self) -> bool {
        self.weights.iter().all(Vec::is_empty)
    }

    /// Return the number of neighboring samples needed on each side along Z, Y and X. Planar filters report zero for Z. Active
    /// one-tap axes also have radius zero.
    pub fn radii(&self) -> [usize; 3] {
        self.weights.each_ref().map(|k| k.len() / 2)
    }

    /// Return the number of input-typed scratch elements needed to smooth the image.
    /// Pass the full logical shape, including for windowed output.
    /// Zero or one active axis requires no scratch. ZYX needs at most two
    /// XY planes. XYZ needs one if both X and Y are active, plus a ring
    /// of up to the Z tap count (capped by depth) when Z follows X or Y.
    ///
    /// # Arguments
    ///
    /// * `domain` — Full physical image shape, including parts outside the borrowed region.
    pub fn required_workspace<const D: usize>(&self, domain: Shape<D>) -> Result<usize> {
        if D == 2 && !self.weights[0].is_empty() {
            return Err(ImageError::Axis);
        }
        let domain = domain.spatial()?;
        self.validate_edges()?;
        let depth = domain.extents()[0];
        let [z, y, x] = self.weights.each_ref().map(|k| !k.is_empty());
        let planes = match self.numerics.order {
            PassOrder::Xyz => {
                let ring = if z && (x || y) {
                    depth.min(self.weights[0].len() as u64) as usize
                } else {
                    0
                };
                usize::from(x && y) + ring
            }
            PassOrder::Zyx => (usize::from(x) + usize::from(y) + usize::from(z)).saturating_sub(1),
        };
        rolling::workspace(domain, planes)
    }

    /// Smooth a complete image, reusing the prepared coefficients.
    ///
    /// This temporarily allocates [`Self::required_workspace`] sample elements.
    /// Identity and single-axis passes allocate nothing. Use
    /// [`Self::convolve_with_workspace`] to provide reusable storage.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    ///
    /// ```
    /// use chunkprocessing::{Shape, Gaussian, View, ViewMut};
    /// let shape = Shape::new([2, 2, 2])?;
    /// let src = View::new(&[1f32; 8], shape)?;
    /// let g = Gaussian::new([1.; 3])?.boundary(chunkprocessing::Boundary::Reflect);
    /// let mut out = [0.; 8];
    /// g.convolve(src, ViewMut::new(&mut out, shape)?)?;
    /// assert_eq!(out, [1.; 8]); // true
    /// # Ok::<(),chunkprocessing::ImageError>(())
    /// ```
    pub fn convolve<T: crate::Scalar, const D: usize>(
        &self,
        src: View<T, D>,
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        matching(src, &dst)?;
        let mut work = crate::types::filled(self.required_workspace(src.shape())?, T::default())?;
        self.convolve_with_workspace(src, &mut work, dst)
    }

    fn convolve_automatic<T: Pixel>(&self, src: Window<T, 3>, dst: ViewMut<T, 3>) -> Result<()> {
        let required = self.required(&src, dst.region())?;
        let mut work = crate::types::filled(self.required_workspace(src.shape())?, T::default())?;
        self.run(src, required, &mut work, dst)
    }

    /// Smooth a complete image without allocating temporary storage.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input image in YX or ZYX order.
    /// * `work` — At least [`Self::required_workspace`] elements of the sample type.
    /// * `dst` — Writable image with the same shape as `src`.
    #[inline]
    pub fn convolve_with_workspace<T: crate::Scalar, const D: usize>(
        &self,
        src: View<T, D>,
        work: &mut [T],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        if D == 2 && !self.weights[0].is_empty() {
            return Err(ImageError::Axis);
        }
        let (src, dst) = (src.spatial()?, dst.spatial()?);
        self.validate_edges()?;
        // Preserve the contiguous ZYX path used by the array bindings. Reflected
        // rows already use the specialized implementation in the window kernel.
        if self.numerics.dense_compatible()
            && self.boundaries != [Boundary::Reflect; 3]
            && src.into_packed().is_ok()
            && dst.check_packed(src.shape()).is_ok()
        {
            if self.is_identity() {
                dst.packed_for(src.shape())?
                    .copy_from_slice(src.into_packed()?);
                return Ok(());
            }
            return super::smoothing::gaussian_passes(src, self, None, work, dst);
        }
        self.convolve_windowed(matching(src, &dst)?, work, dst)
    }

    /// Smooth a borrowed window into a full-XY region with caller scratch.
    /// Only physical image edges use the selected boundary rule.
    /// To stream periodic Z, supply both halos in local order and request
    /// only the center. The caller retains or retrieves opposite-end planes.
    ///
    /// # Arguments
    ///
    /// * `src` — Logical source with all interior neighbors required for the destination
    ///   region.
    /// * `work` — Exclusive element storage sized by required_workspace for this operation and
    ///   shape. Reuse after the call returns.
    /// * `dst` — Output view defining the requested global region.
    pub fn convolve_windowed<T: Pixel>(
        &self,
        src: Window<T, 3>,
        work: &mut [T],
        dst: ViewMut<T, 3>,
    ) -> Result<()> {
        let required = self.required(&src, dst.region())?;
        let n = self.required_workspace(src.shape())?;
        self.run(
            src,
            required,
            work.get_mut(..n).ok_or(ImageError::Workspace)?,
            dst,
        )
    }

    fn validate_edges(&self) -> Result<()> {
        self.boundaries.into_iter().try_for_each(Boundary::validate)
    }

    fn required<T: Pixel>(&self, src: &Window<T, 3>, output: Region<3>) -> Result<Region<3>> {
        if output.shape().extents()[1..] != src.shape().extents()[1..] {
            return Err(ImageError::Layout);
        }
        let rz = (self.weights[0].len() / 2) as u64;
        self.validate_edges()?;
        src.require_boundary(output, [rz, 0, 0], self.boundaries[0])
    }
}

// CPU tuning (notes/CPU.md): portable stack block in samples. No measured
// optimum yet. Count the per-call accumulator when changing its size.
pub(super) const BLOCK: usize = 64;

pub(crate) fn add_scaled<T: Pixel>(weight: f32) -> impl Fn(&[T], &mut [f32]) {
    move |src, acc| {
        for (a, &v) in acc.iter_mut().zip(src) {
            // CPU numerics: match the dedicated XYZ axis passes.
            *a = (v.into() as f32).mul_add(weight, *a);
        }
    }
}

pub(crate) fn zero_row<T: Pixel>(
    k: &[f64],
    out: &mut [T],
    mut add: impl FnMut(i128, f32, usize, &mut [f32]),
) {
    for (block, chunk) in out.chunks_mut(BLOCK).enumerate() {
        let mut acc = [0f32; BLOCK];
        for (i, &weight) in k.iter().enumerate() {
            add(
                i as i128 - (k.len() / 2) as i128,
                weight as f32,
                block * BLOCK,
                &mut acc[..chunk.len()],
            );
        }
        for (v, a) in chunk.iter_mut().zip(acc) {
            *v = T::nearest(f64::from(a))
        }
    }
}

pub(crate) fn zero_x<T: Pixel>(k: &[f64], input: &[T], out: &mut [T]) {
    super::fma_run(
        super::float32::<T>(),
        #[inline(always)]
        || {
            zero_row(k, out, |delta, w, x, acc| {
                let first = x as i128 + delta;
                let skip = (-first).max(0) as usize;
                let start = first.max(0) as usize;
                if skip < acc.len() && start < input.len() {
                    add_scaled(w)(&input[start..], &mut acc[skip..]);
                }
            });
        },
    );
}

pub(crate) fn zero_columns<'a, T: Pixel + 'a>(
    k: &[f64],
    center: u64,
    len: u64,
    out: &mut [T],
    row: impl Fn(u64) -> &'a [T],
) {
    super::fma_run(
        super::float32::<T>(),
        #[inline(always)]
        || {
            // CPU tuning: clip the contributing Y or Z taps once for the row.
            // All blocks then traverse the same increasing range of physical samples.
            let radius = (k.len() / 2) as u64;
            let first = center.saturating_sub(radius);
            let start = radius.saturating_sub(center) as usize;
            let count = ((center + 1).saturating_add(radius).min(len) - first) as usize;
            for (block, chunk) in out.chunks_mut(BLOCK).enumerate() {
                let mut acc = [0f32; BLOCK];
                for (i, &w) in k[start..start + count].iter().enumerate() {
                    add_scaled(w as f32)(
                        &row(first + i as u64)[block * BLOCK..],
                        &mut acc[..chunk.len()],
                    );
                }
                for (v, a) in chunk.iter_mut().zip(acc) {
                    *v = T::nearest(f64::from(a))
                }
            }
        },
    );
}

// CPU tuning (notes/CPU.md): most supports cross at most one edge.
// Avoid division on that path, even at the ends of very long axes.
#[inline]
fn reflected_pair(center: u64, d: u64, len: u64) -> (u64, u64) {
    if d <= len {
        let left = if d <= center {
            center - d
        } else {
            d - center - 1
        };
        let remaining = len - 1 - center;
        let right = if d <= remaining {
            center + d
        } else {
            len - (d - remaining)
        };
        (left, right)
    } else {
        let c = i128::from(center);
        let d = i128::from(d);
        (
            Boundary::<f64>::Reflect.map(c - d, len).unwrap(),
            Boundary::<f64>::Reflect.map(c + d, len).unwrap(),
        )
    }
}

// CPU numerics: fuse the center into +0, then apply one FMA per pair,
// outermost first. Preserve this order across row splits and all radii.
pub(super) fn reflect_columns<'a, T: Pixel + 'a>(
    k: &[f64],
    center: u64,
    len: u64,
    out: &mut [T],
    span: impl Fn(u64, usize) -> &'a [T],
) {
    // CPU tuning: all symmetric pairs of an interior line are in bounds.
    let radius = (k.len() / 2) as u64;
    if center >= radius && radius < len - center {
        return reflect_forward(
            k,
            out,
            |x| span(center, x),
            |d, x| (span(center - d as u64, x), span(center + d as u64, x)),
        );
    }
    reflect_forward(
        k,
        out,
        |x| span(center, x),
        |d, x| {
            let (a, b) = reflected_pair(center, d as u64, len);
            (span(a, x), span(b, x))
        },
    );
}

// CPU tuning (notes/CPU.md): group independent samples along contiguous X.
// Slabs and regular grids share the same X cuts in every Y/Z row.
// On the X interior both shifted rows cover the entire destination run.
#[inline]
pub(crate) fn reflect_forward<'a, T: Pixel + 'a, U: Pixel>(
    k: &[f64],
    out: &mut [U],
    center: impl Fn(usize) -> &'a [T],
    spans: impl Fn(usize, usize) -> (&'a [T], &'a [T]),
) {
    super::fma_run(
        super::float32::<T>() && super::float32::<U>(),
        #[inline(always)]
        || {
            let r = k.len() / 2;
            let mut x = 0;
            while x < out.len() {
                let src = center(x);
                let n = BLOCK.min(src.len()).min(out.len() - x);
                let mut acc = [0.; BLOCK];
                let sums = &mut acc[..n];
                for (sum, &v) in sums.iter_mut().zip(src) {
                    *sum = k[r].mul_add(v.into(), 0.);
                }
                for (i, &w) in k[..r].iter().enumerate() {
                    let (a, b) = spans(r - i, x);
                    for ((sum, &u), &v) in sums.iter_mut().zip(&a[..n]).zip(&b[..n]) {
                        *sum = w.mul_add(u.into() + v.into(), *sum);
                    }
                }
                for (v, &a) in out[x..x + n].iter_mut().zip(sums.iter()) {
                    *v = U::truncate(a);
                }
                x += n;
            }
        },
    );
}

// X-only pass across independently owned pieces, including backward spans.
pub(super) fn reflect_blocks<'a, T: Pixel + 'a>(
    k: &[f64],
    out: &mut [T],
    span: impl Fn(i128, usize) -> (&'a [T], bool),
) {
    let get = |(values, reverse): (&[T], bool), i: usize| {
        values[if reverse { values.len() - 1 - i } else { i }].into()
    };
    let r = k.len() / 2;
    for (block, chunk) in out.chunks_mut(BLOCK).enumerate() {
        let mut acc = [0f64; BLOCK];
        for i in std::iter::once(r).chain(0..r) {
            let delta = (r - i) as i128;
            let mut j = 0;
            while j < chunk.len() {
                let x = block * BLOCK + j;
                let a = span(-delta, x);
                let b = span(delta, x);
                let n = a.0.len().min(b.0.len()).min(chunk.len() - j);
                for t in 0..n {
                    let value = if i == r {
                        get(a, t)
                    } else {
                        get(a, t) + get(b, t)
                    };
                    acc[j + t] = k[i].mul_add(value, acc[j + t]);
                }
                j += n;
            }
        }
        for (v, a) in chunk.iter_mut().zip(acc) {
            *v = T::truncate(a)
        }
    }
}

pub(super) fn reflect_x<T: Pixel>(k: &[f64], src: &[T], out: &mut [T]) {
    let r = k.len() / 2;
    if r > src.len() / 2 {
        // Overlapping borders can reflect more than once.
        for (x, v) in out.iter_mut().enumerate() {
            let mut sum = k[r].mul_add(src[x].into(), 0.);
            for (i, &w) in k[..r].iter().enumerate() {
                let (a, b) = reflected_pair(x as u64, (r - i) as u64, src.len() as u64);
                sum = w.mul_add(src[a as usize].into() + src[b as usize].into(), sum);
            }
            *v = T::truncate(sum);
        }
        return;
    }
    reflect_forward(
        k,
        &mut out[r..src.len() - r],
        |x| &src[r + x..],
        |d, x| {
            let center = r + x;
            (&src[center - d..], &src[center + d..])
        },
    );
    // CPU tuning (notes/CPU.md): mirror the left indices for the right
    // edge. With disjoint borders x+d is always inside the row.
    let last = src.len() - 1;
    for x in 0..r {
        let mut left = k[r].mul_add(src[x].into(), 0.);
        let mut right = k[r].mul_add(src[last - x].into(), 0.);
        for (i, &w) in k[..r].iter().enumerate() {
            let d = r - i;
            let a = if d <= x { x - d } else { d - x - 1 };
            let b = x + d;
            left = w.mul_add(src[a].into() + src[b].into(), left);
            right = w.mul_add(src[last - b].into() + src[last - a].into(), right);
        }
        out[x] = T::truncate(left);
        out[last - x] = T::truncate(right);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/gaussian.rs"]
mod tests;
