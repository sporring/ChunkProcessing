use super::{ImageError, Result};

/// Coordinates of ordered histogram bins, including those with zero count.
#[derive(Clone, Copy, Debug)]
pub enum Bins<'a> {
    /// Consecutive exact integer coordinates.
    Integer {
        /// Coordinate of bin zero.
        first: i64,
    },
    /// Equally spaced representatives, with no half-bin adjustment.
    Uniform {
        /// Coordinate of bin zero.
        first: f64,
        /// Positive spacing between bins.
        step: f64,
    },
    /// One strictly increasing finite coordinate per count.
    Explicit(&'a [f64]),
}

/// Immutable histogram with a checked positive total. Queries allocate no storage.
///
/// ```
/// use chunkprocessing::reductions::HistogramView;
/// let h = HistogramView::integer(-1, &[3, 0, 3]).unwrap();
/// assert_eq!(h.otsu().unwrap(), 0.);
/// assert_eq!(h.quantile(0.5).unwrap(), -1.);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct HistogramView<'a> {
    bins: Bins<'a>,
    counts: &'a [u64],
    total: u64,
}

// Select once per query. Each loop has a concrete iterator, with no lookup
// table or per-bin mode check. Skip vacant bins before computing coordinates.
macro_rules! estimate {
    ($h:expr, $operation:ident $(, $arg:expr)*) => {{
        let counts = $h.counts.iter().copied();
        let indices = counts.clone().enumerate().filter(|&(_, m)| m != 0);
        match $h.bins {
            Bins::Integer { first } => {
                let bins = indices.map(|(i, m)| ((first + i as i64) as f64, m));
                $operation(bins, $h.total $(, $arg)*)
            }
            Bins::Uniform { first, step } => {
                let bins = indices.map(|(i, m)| (first + i as f64 * step, m));
                $operation(bins, $h.total $(, $arg)*)
            }
            Bins::Explicit(keys) => {
                let bins = keys.iter().copied().zip(counts).filter(|&(_, m)| m != 0);
                $operation(bins, $h.total $(, $arg)*)
            }
        }
    }};
}

impl<'a> HistogramView<'a> {
    /// Check coordinates, lengths and total count once for this borrow.
    pub fn new(bins: Bins<'a>, counts: &'a [u64]) -> Result<Self> {
        match bins {
            Bins::Explicit(keys) => super::check(keys, counts)?,
            _ if counts.is_empty() => return Err(ImageError::Kernel),
            Bins::Integer { first } => {
                const LIMIT: i64 = 1 << 53;
                if first < -LIMIT || first as i128 + counts.len() as i128 - 1 > LIMIT as i128 {
                    return Err(ImageError::Overflow);
                }
            }
            Bins::Uniform { first, step } => {
                if !first.is_finite() || !step.is_finite() || step <= 0. {
                    return Err(ImageError::Kernel);
                }
                // A positive step can still collapse adjacent Float64 keys.
                let mut previous = first;
                for i in 1..counts.len() {
                    let x = first + i as f64 * step;
                    if !x.is_finite() || x <= previous {
                        return Err(ImageError::Kernel);
                    }
                    previous = x;
                }
            }
        }
        let total = super::checked_mass(counts)?;
        Ok(Self {
            bins,
            counts,
            total,
        })
    }

    /// Borrow consecutive bins within the exact Float64 integer range ±2⁵³.
    pub fn integer(first: i64, counts: &'a [u64]) -> Result<Self> {
        Self::new(Bins::Integer { first }, counts)
    }

    /// Borrow bins with coordinates `first + i * step` in Float64.
    pub fn uniform(first: f64, step: f64, counts: &'a [u64]) -> Result<Self> {
        Self::new(Bins::Uniform { first, step }, counts)
    }

    /// Borrow ordered representatives and matching counts without sorting.
    pub fn explicit(keys: &'a [f64], counts: &'a [u64]) -> Result<Self> {
        Self::new(Bins::Explicit(keys), counts)
    }

    /// Total number of observations including repetitions.
    pub fn total(self) -> u64 {
        self.total
    }

    /// First occupied coordinate reaching rank max(1, ceil(q × total)).
    pub fn quantile(self, q: f64) -> Result<f64> {
        if !(0.0..=1.0).contains(&q) {
            return Err(ImageError::Kernel);
        }
        estimate!(self, quantile, q)
    }

    /// Midpoint at the first split maximizing between-class variance.
    pub fn otsu(self) -> Result<f64> {
        estimate!(self, otsu)
    }

    /// Threshold preserving the first three raw moments of the distribution.
    pub fn moments(self) -> Result<f64> {
        estimate!(self, moments)
    }

    /// Fill a cumulative prefix and reset ranks without rechecking the total.
    pub fn prepare_equalization(self, prefix: &mut [u64], rank: &mut [u64]) -> Result<()> {
        crate::equalization::prepare_checked(self.counts, prefix, rank)
    }
}

fn quantile(it: impl Iterator<Item = (f64, u64)>, n: u64, q: f64) -> Result<f64> {
    // Keep the deciding occurrence even when the total exceeds 2^53.
    let mut rank = if q == 0.5 {
        n.div_ceil(2)
    } else if q == 1. {
        n
    } else {
        ((q * n as f64).ceil() as u64).clamp(1, n)
    };
    for (key, mass) in it {
        if rank <= mass {
            return Ok(key);
        }
        rank -= mass;
    }
    Err(ImageError::Extent)
}

fn otsu(it: impl Iterator<Item = (f64, u64)> + Clone, n: u64) -> Result<f64> {
    let sum: f64 = it.clone().map(|(x, m)| x * m as f64).sum();
    let mut it = it.peekable();
    let mut result = it.peek().unwrap().0;
    let (mut best, mut weight, mut prefix) = (-1., 0u64, 0.);
    while let Some((x, m)) = it.next() {
        let Some(&(next, _)) = it.peek() else { break };
        weight += m;
        prefix += x * m as f64;
        let (a, b) = (weight as f64, (n - weight) as f64);
        let diff = prefix / a - (sum - prefix) / b;
        let score = a * b * diff * diff;
        if !score.is_finite() {
            return Err(ImageError::Overflow);
        }
        if score > best {
            best = score;
            result = x.midpoint(next);
        }
    }
    Ok(result)
}

fn moments(it: impl Iterator<Item = (f64, u64)> + Clone, n: u64) -> Result<f64> {
    let mut sums = [0.; 3];
    for (x, m) in it.clone() {
        if m == n {
            return Ok(x);
        }
        let w = m as f64;
        // Preserve the order of each sum while reading the bins once.
        sums[0] += x * w;
        sums[1] += x.powi(2) * w;
        sums[2] += x.powi(3) * w;
    }
    let n = n as f64;
    let [a, b, c] = sums.map(|x| x / n);
    let den = b - a * a;
    if !den.is_finite() || !c.is_finite() {
        return Err(ImageError::Overflow);
    }
    if den.abs() < 1e-12 {
        return Ok(a);
    }
    let c0 = (a * c - b * b) / den;
    let c1 = (b * a - c) / den;
    let disc = c1 * c1 - 4. * c0;
    if !disc.is_finite() {
        return Err(ImageError::Overflow);
    }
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
    let mut it = it.peekable();
    while let Some((x, m)) = it.next() {
        cumulative += m as f64;
        if cumulative >= target || it.peek().is_none() {
            return Ok(it.peek().map_or(x, |p| x.midpoint(p.0)));
        }
    }
    Err(ImageError::Extent)
}
