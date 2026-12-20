//! Merge valid samples only. Exclude halos and unused rented capacity.
use crate::{region::Result, ImageError};

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Statistics {
    pub count: u64,
    pub min: f64,
    pub max: f64,
    pub sum: f64,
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
    fn summarize(samples: &[Self]) -> Statistics;
}

macro_rules! small_integers {
    ($($t:ty),*) => {$(
        impl StatisticsSample for $t {
            fn summarize(samples: &[Self]) -> Statistics {
                let mut all = Statistics::default();
                // CPU tuning: independent integer reductions permit vectorization.
                // At most 2^20 samples of magnitude <= 65535, so even sum_sq
                // fits in i64. Form n*sum_sq - sum^2 exactly once per block.
                for block in samples.chunks(1 << 20) {
                    let (mut lo, mut hi) = (Self::MAX, Self::MIN);
                    let (mut sum, mut sq) = (0i64, 0i64);
                    for &x in block {
                        lo = lo.min(x);
                        hi = hi.max(x);
                        let v = i64::from(x);
                        sum += v;
                        sq += v * v;
                    }
                    let n = block.len() as i128;
                    let centered = n * i128::from(sq) - i128::from(sum).pow(2);
                    all.merge(Statistics {
                        count: block.len() as u64,
                        min: lo.into(), max: hi.into(), sum: sum as f64,
                        mean: sum as f64 / n as f64,
                        centered: centered as f64 / n as f64,
                    }).expect("disjoint blocks cannot exceed the input length");
                }
                all
            }
        }
    )*};
}
small_integers!(u8, i8, u16, i16);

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
        Statistics::from_samples(samples)
    }
}

impl Statistics {
    pub fn of<T: StatisticsSample>(samples: &[T]) -> Self {
        T::summarize(samples)
    }

    pub fn from_samples(a: &[f32]) -> Self {
        Self::centered_samples(a, 0.)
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
    pub fn variance(&self) -> f64 {
        if self.count < 2 {
            0.
        } else {
            self.centered / (self.count - 1) as f64
        }
    }
    pub fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }
}

mod sealed {
    pub trait Sample: Copy + Into<i32> {
        const MINIMUM: i32;
        const BINS: usize;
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

pub fn histogram_into<T: sealed::Sample>(samples: &[T], bins: &mut [u64]) -> Result<()> {
    if bins.len() != T::BINS {
        return Err(ImageError::Buffer);
    }
    bins.fill(0);
    for &x in samples {
        bins[(x.into() - T::MINIMUM) as usize] += 1;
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
pub fn binned_into(samples: &[f64], edges: &[f64], bins: &mut [u64]) -> Result<()> {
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

#[derive(Clone, Copy, Debug)]
pub enum Projection {
    Identity,
    Abs,
    Square,
    SqrtAbs,
    LogAbs,
}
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
    low: f64,
    scale: f64,
}
impl<'a> Equalizer<'a> {
    pub fn new(counts: &'a [u64], [low, high]: [f64; 2]) -> Result<Self> {
        if !matches!(counts.len(), 256 | 65536) {
            return Err(ImageError::Buffer);
        }
        if low >= high || !(high - low).is_finite() {
            return Err(ImageError::Kernel);
        }
        let mut prefix = crate::filled(counts.len(), 0)?;
        let mut total = 0u64;
        for (&c, base) in counts.iter().zip(&mut prefix) {
            *base = total;
            total = total.checked_add(c).ok_or(ImageError::Overflow)?;
        }
        if total == 0 {
            return Err(ImageError::Extent);
        }
        Ok(Self {
            counts,
            prefix,
            rank: crate::filled(counts.len(), 0)?,
            low,
            scale: (high - low) / total as f64,
        })
    }
    pub fn reset(&mut self) {
        self.rank.fill(0)
    }
    pub fn apply_u8(&mut self, src: &[u8], dst: &mut [u8]) -> Result<()> {
        self.apply(src, dst, 256, |x| x as u8)
    }
    pub fn apply_u16(&mut self, src: &[u16], dst: &mut [u16]) -> Result<()> {
        self.apply(src, dst, 65536, |x| x as u16)
    }
    fn apply<T: Copy + Into<usize>>(
        &mut self,
        src: &[T],
        dst: &mut [T],
        bins: usize,
        convert: impl Fn(f32) -> T,
    ) -> Result<()> {
        if self.counts.len() != bins || src.len() != dst.len() {
            return Err(ImageError::Buffer);
        }
        for (&sample, d) in src.iter().zip(dst) {
            let i = sample.into();
            let c = self.counts[i];
            let j = self.rank[i];
            let sub = if c == 0 {
                0.
            } else {
                self.rank[i] = if j + 1 == c { 0 } else { j + 1 };
                j as f64 + 0.5
            };
            let value = (self.low + (self.prefix[i] as f64 + sub) * self.scale) as f32;
            *d = convert(value.round_ties_even());
        }
        Ok(())
    }
}

/// Three ordered component sums and the symmetric upper triangle of their
/// cross products (XX, XY, XZ, YY, YZ, ZZ). All-zero is the initial state.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
#[repr(C)]
pub struct Moments3 {
    pub count: u64,
    pub sums: [f64; 3],
    pub products: [f64; 6],
}
impl Moments3 {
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
pub fn accumulate_histogram_into<T: sealed::Sample>(samples: &[T], bins: &mut [u64]) -> Result<()> {
    if bins.len() != T::BINS {
        return Err(ImageError::Buffer);
    }
    for &x in samples {
        let bin = &mut bins[(x.into() - T::MINIMUM) as usize];
        *bin = bin.checked_add(1).ok_or(ImageError::Overflow)?;
    }
    Ok(())
}
