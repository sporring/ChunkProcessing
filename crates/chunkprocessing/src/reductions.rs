//! Merge valid samples only. Exclude halos and unused rented capacity.
use crate::{region::Result, ImageError};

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
    /// Sample variance with denominator count minus one, or zero below two samples.
    pub fn variance(&self) -> f64 {
        if self.count < 2 {
            0.
        } else {
            self.centered / (self.count - 1) as f64
        }
    }
    /// Square root of the sample variance.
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

/// Replace all dense histogram bins with counts from this slice.
pub fn histogram_into<T: DenseSample>(samples: &[T], bins: &mut [u64]) -> Result<()> {
    if bins.len() != T::BINS {
        return Err(ImageError::Buffer);
    }
    bins.fill(0);
    for &x in samples {
        bins[x.bin()] += 1;
    }
    Ok(())
}
fn check(keys: &[f64], bins: &[u64]) -> Result<()> {
    if keys.len() != bins.len() {
        return Err(ImageError::Buffer);
    }
    if keys.is_empty()
        || keys.iter().any(|x| !x.is_finite())
        || keys.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(ImageError::Kernel);
    }
    Ok(())
}
/// Replace counts for a supplied sequence of bin edges.
pub fn binned_into<T: Copy + Into<f64>>(
    samples: &[T],
    edges: &[f64],
    bins: &mut [u64],
) -> Result<()> {
    check(edges, bins)?;
    bins.fill(0);
    add_bins(samples, edges, bins)
}

/// Increment seeded bins. Discard the partial if an increment overflows.
pub fn accumulate_binned_into<T: Copy + Into<f64>>(
    samples: &[T],
    edges: &[f64],
    bins: &mut [u64],
) -> Result<()> {
    check(edges, bins)?;
    add_bins(samples, edges, bins)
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
/// Add corresponding histogram counts. Discard partial state on overflow.
pub fn merge_counts(dst: &mut [u64], counts: &[u64]) -> Result<()> {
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
fn total(keys: &[f64], counts: &[u64]) -> Result<u64> {
    check(keys, counts)?;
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
fn occupied<'a>(keys: &'a [f64], counts: &'a [u64]) -> impl Iterator<Item = (f64, u64)> + 'a {
    keys.iter()
        .copied()
        .zip(counts.iter().copied())
        .filter(|p| p.1 != 0)
}
/// Select a quantile from ordered keys and their frequencies.
pub fn quantile(keys: &[f64], counts: &[u64], q: f64) -> Result<f64> {
    if !(0.0..=1.0).contains(&q) {
        return Err(ImageError::Kernel);
    }
    let n = total(keys, counts)?;
    let mut rank = if q == 1. {
        n
    } else {
        ((q * n as f64).ceil() as u64).clamp(1, n)
    };
    for (key, mass) in occupied(keys, counts) {
        if rank <= mass {
            return Ok(key);
        }
        rank -= mass;
    }
    Err(ImageError::Extent)
}
/// Select a threshold by maximizing between-class variance.
pub fn otsu(keys: &[f64], counts: &[u64]) -> Result<f64> {
    let n = total(keys, counts)?;
    let sum: f64 = occupied(keys, counts).map(|(x, m)| x * m as f64).sum();
    let mut it = occupied(keys, counts).peekable();
    let mut result = it.peek().unwrap().0;
    let (mut best, mut weight, mut prefix) = (-1., 0u64, 0.);
    while let Some((x, m)) = it.next() {
        let Some(&(next, _)) = it.peek() else { break };
        weight += m;
        prefix += x * m as f64;
        let (a, b) = (weight as f64, (n - weight) as f64);
        let diff = prefix / a - (sum - prefix) / b;
        let score = a * b * diff * diff;
        if score > best {
            best = score;
            result = x.midpoint(next);
        }
    }
    Ok(result)
}
/// Estimate a moment-preserving threshold from histogram keys and counts.
pub fn moments(keys: &[f64], counts: &[u64]) -> Result<f64> {
    let n = total(keys, counts)? as f64;
    let moment = |power| {
        occupied(keys, counts)
            .map(|(x, m)| x.powi(power) * m as f64)
            .sum::<f64>()
            / n
    };
    let (a, b, c) = (moment(1), moment(2), moment(3));
    let den = b - a * a;
    if den.abs() < 1e-12 {
        return Ok(a);
    }
    let c0 = (a * c - b * b) / den;
    let c1 = (b * a - c) / den;
    let disc = c1 * c1 - 4. * c0;
    if disc < 0. {
        return Ok(a);
    }
    let root = disc.sqrt();
    let (lo, hi) = ((-c1 - root) * 0.5, (-c1 + root) * 0.5);
    if (hi - lo).abs() < 1e-12 {
        return Ok(a);
    }
    let target = ((hi - a) / (hi - lo)).clamp(0., 1.) * n;
    let mut cumulative = 0.;
    let mut it = occupied(keys, counts).peekable();
    while let Some((x, m)) = it.next() {
        cumulative += m as f64;
        if cumulative >= target || it.peek().is_none() {
            return Ok(it.peek().map_or(x, |p| x.midpoint(p.0)));
        }
    }
    Err(ImageError::Extent)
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
/// Transform samples in Float64, then round each term to Float32 and add it to the Float32 sum.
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

/// One ordered replay. Each bin cycles through its occurrence ranks.
pub struct Equalizer<'a> {
    counts: &'a [u64],
    prefix: Vec<u64>,
    rank: Vec<u64>,
    domain: [f64; 2],
}
impl<'a> Equalizer<'a> {
    /// Prepare ordered replay for a dense histogram with 256 or 65536 bins.
    pub fn new(counts: &'a [u64], [low, high]: [f64; 2]) -> Result<Self> {
        if !matches!(counts.len(), 256 | 65536) {
            return Err(ImageError::Buffer);
        }
        if low >= high || !(high - low).is_finite() {
            return Err(ImageError::Kernel);
        }
        let mut prefix = crate::filled(counts.len() + 1, 0)?;
        let mut rank = crate::filled(counts.len(), 0)?;
        crate::equalization::prepare_equalization(counts, &mut prefix, &mut rank)?;
        Ok(Self {
            counts,
            prefix,
            rank,
            domain: [low, high],
        })
    }
    /// Reset the replay ranks before starting another ordered sweep.
    pub fn reset(&mut self) {
        self.rank.fill(0)
    }
    /// Replay one span without allocating. Bin zero is the minimum of T.
    /// Use the same sample type throughout each ordered sweep.
    pub fn apply_into<T: DenseSample>(&mut self, src: &[T], dst: &mut [T]) -> Result<()> {
        crate::equalization::apply_dense(
            src,
            self.counts,
            &self.prefix,
            &mut self.rank,
            self.domain,
            dst,
        )
    }
}

/// Three ordered component sums and the symmetric upper triangle of their
/// cross products (XX, XY, XZ, YY, YZ, ZZ). All-zero is the initial state.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
#[repr(C)]
pub struct Moments3 {
    /// Number of samples accumulated.
    pub count: u64,
    /// Accumulated X, Y and Z component sums.
    pub sums: [f64; 3],
    /// Accumulated symmetric products in XX, XY, XZ, YY, YZ, ZZ order.
    pub products: [f64; 6],
}
impl Moments3 {
    /// Accumulate the next aligned component slices.
    pub fn update(&mut self, [x, y, z]: [&[f32]; 3]) -> Result<()> {
        if x.len() != y.len() || x.len() != z.len() {
            return Err(ImageError::Buffer);
        }
        self.count = self
            .count
            .checked_add(x.len() as u64)
            .ok_or(ImageError::Overflow)?;
        for ((&x, &y), &z) in x.iter().zip(y).zip(z) {
            let [x, y, z] = [x, y, z].map(f64::from);
            for (s, v) in self.sums.iter_mut().zip([x, y, z]) {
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
    /// Write the covariance matrix in row-major order.
    pub fn covariance_into(&self, out: &mut [f64]) -> Result<()> {
        if out.len() != 9 {
            return Err(ImageError::Buffer);
        }
        if self.count == 0 {
            return Err(ImageError::Extent);
        }
        let n = self.count as f64;
        let means = self.sums.map(|v| v / n);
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

/// Add in sample order. On overflow the accumulator contains a partial
/// update and must be discarded. Validation failures leave it untouched.
pub fn accumulate_histogram_into<T: DenseSample>(samples: &[T], bins: &mut [u64]) -> Result<()> {
    if bins.len() != T::BINS {
        return Err(ImageError::Buffer);
    }
    for &x in samples {
        let bin = &mut bins[x.bin()];
        *bin = bin.checked_add(1).ok_or(ImageError::Overflow)?;
    }
    Ok(())
}
