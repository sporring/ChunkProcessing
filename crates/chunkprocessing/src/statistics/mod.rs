//! Measure scalar distributions, compute histograms and equalize intensities.
//!
//! Count integer pixels with [View::histogram_into] or choose interval edges
//! with [View::binned_into]. Use [HistogramView] to query or equalize the result,
//! [Statistics::of] for a sample slice and [Moments3] for covariance. When merging
//! partial results, count each sample once and exclude halos and unused capacity.
use crate::{region::Result, ImageError, Vector3, View};

/// Mergeable scalar statistics with a centered sum of squares.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Statistics {
    /// Number of samples accumulated.
    pub count: u64,
    /// Smallest observed sample.
    pub min: f64,
    /// Largest observed sample.
    pub max: f64,
    /// Running sum.
    pub sum: f64,
    /// Arithmetic mean.
    pub mean: f64,
    centered: f64,
}
impl Default for Statistics {
    fn default() -> Self {
        Self {
            count: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            sum: 0.,
            mean: 0.,
            centered: 0.,
        }
    }
}
/// Compile-time selection of a typed statistics loop.
pub trait StatisticsSample: Copy {
    /// Reduce a typed slice to a partial summary.
    fn summarize(samples: &[Self]) -> Statistics;
}

macro_rules! small_integers {
    ($partial:ty, $limit:expr, $($t:ty),*) => {$(
        impl StatisticsSample for $t {
            fn summarize(samples: &[Self]) -> Statistics {
                cpu_kernel!(with_avx2, <$t>::BITS == 8, {
                    // CPU tuning: signed byte dot products on AArch64. Translate
                    // u8 to [-128,127] in registers, keeping the original extrema.
                    const SHIFT: bool = cfg!(all(target_arch = "aarch64", target_feature = "dotprod"))
                        && <$t>::MIN == 0 && <$t>::BITS == 8;
                    let mut all = Statistics::default();
                    // CPU tuning: independent integer reductions permit vectorization.
                    // At most 2^20 samples of magnitude <= 65535, so even sum_sq
                    // fits in i64. Form n*sum_sq - sum^2 exactly once per block.
                    for block in samples.chunks(1 << 20) {
                        let (mut lo, mut hi) = (Self::MAX, Self::MIN);
                        let (mut sum, mut sq) = (0i64, 0i64);
                        for part in block.chunks($limit) {
                            let (mut s, mut q): ($partial, $partial) = (0, 0);
                            for &x in part {
                                lo = lo.min(x);
                                hi = hi.max(x);
                                let v = if SHIFT {
                                    // Flipping the sign bit implements x - 128 exactly.
                                    <$partial>::from((x as u8 ^ 128) as i8)
                                } else {
                                    <$partial>::from(x)
                                };
                                s += v;
                                q += v * v;
                            }
                            sum += i64::from(s);
                            sq += i64::from(q);
                        }
                        let n = block.len() as i128;
                        let centered = n * i128::from(sq) - i128::from(sum).pow(2);
                        // Centered moments are invariant under a constant shift.
                        if SHIFT {
                            sum += 128 * block.len() as i64;
                        }
                        all.merge(Statistics {
                            count: block.len() as u64,
                            min: lo.into(), max: hi.into(), sum: sum as f64,
                            mean: sum as f64 / n as f64,
                            centered: centered as f64 / n as f64,
                        }).expect("disjoint blocks cannot exceed the input length");
                    }
                    all
                })
            }
        }
    )*};
}
// CPU tuning: 32768 × 255² fits in i32 even without SIMD. Widen
// partials exactly before computing the same centered moment per block.
small_integers!(i32, 1 << 15, u8, i8);
small_integers!(i64, 1 << 20, u16, i16);

macro_rules! centered_samples {
    ($($t:ty),*) => {$(
        impl StatisticsSample for $t {
            fn summarize(samples: &[Self]) -> Statistics {
                let origin = samples.first().copied().map(f64::from).unwrap_or(0.);
                // Keep the running mean near zero for low variance at large offsets.
                Statistics::centered_samples(samples, if origin.is_finite() { origin } else { 0. })
            }
        }
    )*};
}
centered_samples!(i32, u32, f64);

impl StatisticsSample for f32 {
    fn summarize(samples: &[Self]) -> Statistics {
        Statistics::centered_samples(samples, 0.)
    }
}

impl Statistics {
    /// Summarize the supplied samples, excluding any padding or halos omitted by the caller.
    ///
    /// # Arguments
    ///
    /// * `samples` — Active samples in this region. Exclude overlapping halos to avoid double
    ///   counting.
    pub fn of<T: StatisticsSample>(samples: &[T]) -> Self {
        T::summarize(samples)
    }

    fn centered_samples<T: Copy + Into<f64>>(a: &[T], origin: f64) -> Self {
        let mut s = Self::default();
        for &v in a {
            let x = v.into();
            s.min = s.min.min(x);
            s.max = s.max.max(x);
            s.sum += x;
            s.count += 1;
            let y = x - origin;
            let delta = y - s.mean;
            s.mean += delta / s.count as f64;
            s.centered += delta * (y - s.mean);
        }
        s.mean += origin;
        s
    }
    /// Merge the next partial summary in logical order, checking count overflow.
    ///
    /// # Arguments
    ///
    /// * `other` — Partial statistics for the following logical region.
    pub fn merge(&mut self, other: Self) -> Result<()> {
        if other.count == 0 {
            return Ok(());
        }
        if self.count == 0 {
            *self = other;
            return Ok(());
        }
        let n = self
            .count
            .checked_add(other.count)
            .ok_or(ImageError::Overflow)?;
        let delta = other.mean - self.mean;
        let fraction = other.count as f64 / n as f64;
        self.centered += other.centered + delta * delta * self.count as f64 * fraction;
        self.mean += delta * fraction;
        self.count = n;
        self.sum += other.sum;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
        Ok(())
    }
    /// Return the sample variance using the count minus one as the denominator, or zero for fewer
    /// than two samples.
    pub fn variance(&self) -> f64 {
        if self.count < 2 {
            0.
        } else {
            self.centered / (self.count - 1) as f64
        }
    }
    /// Return the sample standard deviation, the square root of the sample variance.
    pub fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }
}

mod sealed {
    pub trait Sample: Copy + Into<i32> {
        const MINIMUM: i32;
        const BINS: usize;

        #[inline]
        fn bin(self) -> usize {
            (self.into() - Self::MINIMUM) as usize
        }
    }
    macro_rules! sample {
        ($t:ty) => {
            impl Sample for $t {
                const MINIMUM: i32 = <$t>::MIN as i32;
                const BINS: usize = 1 << <$t>::BITS;
            }
        };
    }
    sample!(u8);
    sample!(u16);
    sample!(i8);
    sample!(i16);
}

/// Signed or unsigned 8- or 16-bit samples with one bin per representable value.
pub trait DenseSample: sealed::Sample + crate::Scalar {}
impl<T: sealed::Sample + crate::Scalar> DenseSample for T {}

// Visit a packed view in one call. Padded images use the same loop on each X row.
fn visit_samples<T, const D: usize>(
    view: View<T, D>,
    mut visit: impl FnMut(&[T]) -> Result<()>,
) -> Result<()> {
    let region = view.region();
    if let Some(samples) = view.packed(region) {
        return visit(samples);
    }
    for p in region.rows() {
        visit(view.row(p))?;
    }
    Ok(())
}

fn prepare_bins<T: DenseSample>(bins: &mut [u64], reset: bool) -> Result<()> {
    if bins.len() != T::BINS {
        return Err(ImageError::Buffer);
    }
    if reset {
        bins.fill(0);
    }
    Ok(())
}

impl<T: DenseSample, const D: usize> View<'_, T, D> {
    /// Count each integer intensity in this image, replacing the contents of `bins`.
    ///
    /// Supply 256 counters for 8-bit pixels or 65,536 for 16-bit pixels.
    /// The first bin represents the minimum of the pixel type. Padding and
    /// unused capacity are skipped. A wrong bin count leaves the buffer unchanged.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{Shape, View};
    ///
    /// let view = View::new(&[0u8, 1, 1, 2, 1, 2], Shape::new([2, 3])?)?;
    /// let mut bins = [0u64; 256];
    /// view.histogram_into(&mut bins)?;
    /// assert_eq!(&bins[..3], &[1, 3, 2]); // true
    /// # Ok(())
    /// # }
    /// ```
    pub fn histogram_into(self, bins: &mut [u64]) -> Result<()> {
        prepare_bins::<T>(bins, true)?;
        visit_samples(self, |samples| {
            // Starting at zero, even a constant image fits in a u64 counter.
            for &x in samples {
                bins[x.bin()] += 1;
            }
            Ok(())
        })
    }

    /// Add this image to the dense counts described by [Self::histogram_into].
    /// Use disjoint tiles to count each sample once. Discard partial counts
    /// if a counter overflows.
    pub fn accumulate_histogram_into(self, bins: &mut [u64]) -> Result<()> {
        prepare_bins::<T>(bins, false)?;
        visit_samples(self, |samples| {
            for &x in samples {
                let bin = &mut bins[x.bin()];
                *bin = bin.checked_add(1).ok_or(ImageError::Overflow)?;
            }
            Ok(())
        })
    }
}

fn check<K: SparseKey>(keys: &[K], bins: &[u64]) -> Result<()> {
    if keys.len() != bins.len() {
        return Err(ImageError::Buffer);
    }
    if keys.is_empty()
        || keys.iter().any(|x| !x.finite_key())
        || keys.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(ImageError::Kernel);
    }
    Ok(())
}
impl<T: Copy + Into<f64>, const D: usize> View<'_, T, D> {
    /// Count finite pixels by intensity interval, replacing the contents of `bins`.
    ///
    /// Supply one finite, strictly increasing left edge per counter, with at
    /// least one bin. An exact tie goes to the bin starting at that edge.
    /// The first and last bins include the lower and upper tails. Invalid
    /// edges or lengths leave the counters unchanged.
    pub fn binned_into(self, edges: &[f64], bins: &mut [u64]) -> Result<()> {
        check(edges, bins)?;
        bins.fill(0);
        visit_samples(self, |samples| add_bins(samples, edges, bins))
    }

    /// Add finite pixels to existing interval counts using the edges of [Self::binned_into].
    /// Keep the same edges across tiles. Discard partial counts on overflow.
    pub fn accumulate_binned_into(self, edges: &[f64], bins: &mut [u64]) -> Result<()> {
        check(edges, bins)?;
        visit_samples(self, |samples| add_bins(samples, edges, bins))
    }
}

fn add_bins<T: Copy + Into<f64>>(samples: &[T], edges: &[f64], bins: &mut [u64]) -> Result<()> {
    // The first bin also owns the lower tail.
    let boundaries = &edges[1..];
    for &sample in samples {
        let x = sample.into();
        if x.is_finite() {
            let count = &mut bins[boundaries.partition_point(|&e| e <= x)];
            *count = count.checked_add(1).ok_or(ImageError::Overflow)?;
        }
    }
    Ok(())
}
/// Add corresponding histogram counts into `dst`. Overflow leaves it unchanged.
///
/// # Arguments
///
/// * `counts` — Bin populations in increasing coordinate order, including empty bins.
/// * `dst` — Running counts in the same bin order. All entries remain unchanged on overflow.
pub fn merge_counts_into(counts: &[u64], dst: &mut [u64]) -> Result<()> {
    if dst.len() != counts.len() {
        return Err(ImageError::Buffer);
    }
    if dst
        .iter()
        .zip(counts)
        .any(|(x, y)| x.checked_add(*y).is_none())
    {
        return Err(ImageError::Overflow);
    }
    for (x, y) in dst.iter_mut().zip(counts) {
        *x += y
    }
    Ok(())
}
// Only the native adapter accepts zero-length spans. Share the same checks
// without constructing empty images or adding slice APIs to the Rust library.
#[cfg(feature = "ffi")]
#[doc(hidden)]
pub mod empty_span {
    pub use super::equalization::{prepared_total, validate};
    use super::*;

    pub fn histogram_into<T: DenseSample>(bins: &mut [u64]) -> Result<()> {
        prepare_bins::<T>(bins, true)
    }
    pub fn accumulate_histogram_into<T: DenseSample>(bins: &mut [u64]) -> Result<()> {
        prepare_bins::<T>(bins, false)
    }
    pub fn accumulate_binned_into(edges: &[f64], bins: &[u64]) -> Result<()> {
        check(edges, bins)
    }
}

mod equalization;
mod histogram;
mod integer64;
pub use equalization::{Equalizer, SparseKey};
pub use histogram::{Bins, HistogramView};

fn checked_mass(counts: &[u64]) -> Result<u64> {
    let n = counts
        .iter()
        .try_fold(0u64, |sum, &v| sum.checked_add(v))
        .ok_or(ImageError::Overflow)?;
    if n == 0 {
        Err(ImageError::Extent)
    } else {
        Ok(n)
    }
}

/// Transform applied before adding each input plane into an accumulator.
#[derive(Clone, Copy, Debug)]
pub enum Projection {
    /// Accumulate the original sample.
    Identity,
    /// Absolute value.
    Abs,
    /// Multiply the sample by itself.
    Square,
    /// Square root of the absolute value.
    SqrtAbs,
    /// Natural logarithm of one plus the absolute value.
    LogAbs,
}
/// Add one plane to a running sum projection. Transform samples in Float64, then round each term
/// to Float32 and add it to the Float32 sum.
///
/// # Arguments
///
/// * `plane` — Samples from the next plane along the projection axis.
/// * `op` — Transformation to apply before adding each sample to its running sum.
/// * `sum` — One running total per output pixel. Initialize to zero before the first plane.
pub fn accumulate_projection<T: Copy + Into<f64>>(
    plane: &[T],
    op: Projection,
    sum: &mut [f32],
) -> Result<()> {
    if plane.len() != sum.len() {
        return Err(ImageError::Buffer);
    }
    for (&sample, d) in plane.iter().zip(sum) {
        let x = sample.into();
        *d += match op {
            Projection::Identity => x,
            Projection::Abs => x.abs(),
            Projection::Square => x * x,
            Projection::SqrtAbs => x.abs().sqrt(),
            Projection::LogAbs => (1. + x.abs()).ln(),
        } as f32;
    }
    Ok(())
}

/// Three ordered component sums and the symmetric upper triangle of their
/// cross products (XX, XY, XZ, YY, YZ, ZZ). All-zero is the initial state.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
#[repr(C)]
pub struct Moments3 {
    /// Number of samples accumulated.
    pub count: u64,
    /// Accumulated X, Y and Z component sums.
    pub sums: Vector3<f64>,
    /// Accumulated symmetric products in XX, XY, XZ, YY, YZ, ZZ order.
    pub products: [f64; 6],
}
impl Moments3 {
    /// Update the running covariance statistics with the next set of aligned component slices.
    ///
    /// # Arguments
    ///
    /// * `field` — Aligned X, Y and Z components in Cartesian order.
    pub fn update(&mut self, field: Vector3<&[f32]>) -> Result<()> {
        let [x, y, z] = field.0;
        if x.len() != y.len() || x.len() != z.len() {
            return Err(ImageError::Buffer);
        }
        self.count = self
            .count
            .checked_add(x.len() as u64)
            .ok_or(ImageError::Overflow)?;
        for ((&x, &y), &z) in x.iter().zip(y).zip(z) {
            let [x, y, z] = [x, y, z].map(f64::from);
            for (s, v) in self.sums.0.iter_mut().zip([x, y, z]) {
                *s += v
            }
            for (s, v) in self
                .products
                .iter_mut()
                .zip([x * x, x * y, x * z, y * y, y * z, z * z])
            {
                *s += v
            }
        }
        Ok(())
    }
    /// Compute the covariance matrix from the accumulated samples and write it in row-major
    /// order.
    ///
    /// # Arguments
    ///
    /// * `out` — Nine population covariances in row-major XYZ order. Empty input is an error.
    pub fn covariance_into(&self, out: &mut [f64]) -> Result<()> {
        if out.len() != 9 {
            return Err(ImageError::Buffer);
        }
        if self.count == 0 {
            return Err(ImageError::Extent);
        }
        let n = self.count as f64;
        let means = self.sums.0.map(|v| v / n);
        for ((i, j), sum) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
            .into_iter()
            .zip(self.products)
        {
            let cov = sum / n - means[i] * means[j];
            out[3 * i + j] = cov;
            out[3 * j + i] = cov;
        }
        Ok(())
    }
}
