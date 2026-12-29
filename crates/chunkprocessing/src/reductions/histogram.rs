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
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::reductions::HistogramView;
/// let h = HistogramView::integer(-1, &[3, 0, 3])?;
/// assert_eq!(h.otsu_threshold()?, 0.);
/// assert_eq!(h.quantile(0.5)?, -1.);
/// # Ok(())
/// # }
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
    /// Borrow a histogram and validate its bin coordinates, lengths and total count once for
    /// subsequent queries.
    ///
    /// # Arguments
    ///
    /// * `bins` — Ordered coordinates or a rule that generates one representative per count.
    /// * `counts` — Bin populations in increasing coordinate order, including empty bins.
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
    ///
    /// # Arguments
    ///
    /// * `first` — Coordinate represented by the first count.
    /// * `counts` — Bin populations in increasing coordinate order, including empty bins.
    pub fn integer(first: i64, counts: &'a [u64]) -> Result<Self> {
        Self::new(Bins::Integer { first }, counts)
    }

    /// Borrow bins with coordinates `first + i * step` in Float64.
    ///
    /// # Arguments
    ///
    /// * `first` — Coordinate represented by the first count.
    /// * `step` — Finite positive spacing between representative coordinates.
    /// * `counts` — Bin populations in increasing coordinate order, including empty bins.
    pub fn uniform(first: f64, step: f64, counts: &'a [u64]) -> Result<Self> {
        Self::new(Bins::Uniform { first, step }, counts)
    }

    /// Borrow ordered representatives and matching counts without sorting.
    ///
    /// # Arguments
    ///
    /// * `keys` — Strictly increasing coordinates, one per count.
    /// * `counts` — Bin populations in increasing coordinate order, including empty bins.
    pub fn explicit(keys: &'a [f64], counts: &'a [u64]) -> Result<Self> {
        Self::new(Bins::Explicit(keys), counts)
    }

    /// Return the total number of observations, counting repeated values separately.
    pub fn total(self) -> u64 {
        self.total
    }

    /// Find the histogram quantile by returning the first occupied coordinate whose cumulative
    /// count reaches `max(1, ceil(q × total))`.
    ///
    /// # Arguments
    ///
    /// * `q` — Fraction from zero to one. One half selects the lower median.
    pub fn quantile(self, q: f64) -> Result<f64> {
        if !(0.0..=1.0).contains(&q) {
            return Err(ImageError::Kernel);
        }
        estimate!(self, quantile, q)
    }

    /// Compute the count-weighted moment of the histogram about a chosen finite center. Use zero
    /// for raw
    /// moments and [Self::central_moment] to center at the histogram mean.
    /// No sample expansion or allocation.
    ///
    /// # Arguments
    ///
    /// * `order` — Nonnegative integer exponent of the centered sample.
    /// * `center` — Finite reference value subtracted before exponentiation. Zero gives raw
    ///   moments.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::reductions::{HistogramView, mean, var, std, skew, kurt};
    /// let h = HistogramView::integer(0, &[1, 0, 1])?;
    /// assert_eq!(h.moment(2, 0.)?, 2.);
    /// assert_eq!(mean!(h)?, 1.);
    /// assert_eq!(var!(h)?, 1.);
    /// assert_eq!(std!(h)?, 1.);
    /// assert_eq!(skew!(h)?, 0.);
    /// assert_eq!(kurt!(h)?, 1.);
    /// # Ok(())
    /// # }
    /// ```
    pub fn moment(self, order: u32, center: f64) -> Result<f64> {
        if !center.is_finite() {
            return Err(ImageError::Kernel);
        }
        if order == 0 {
            return Ok(1.);
        }
        estimate!(self, moment, order, center)
    }

    /// Compute the population moment about the histogram mean. Order two gives the population
    /// variance.
    ///
    /// # Arguments
    ///
    /// * `order` — Nonnegative integer exponent of the centered sample.
    pub fn central_moment(self, order: u32) -> Result<f64> {
        match order {
            0 => Ok(1.),
            1 => Ok(0.),
            _ => estimate!(self, centered, order, false),
        }
    }

    /// Compute a moment after centering the bin coordinates and dividing by the population
    /// standard deviation. A point mass has
    /// no standardized moments and returns [ImageError::Kernel].
    ///
    /// # Arguments
    ///
    /// * `order` — Nonnegative integer exponent of the centered sample.
    pub fn standardized_moment(self, order: u32) -> Result<f64> {
        estimate!(self, centered, order, true)
    }

    /// Find Otsu’s intensity threshold by taking the midpoint at the first split that maximizes
    /// between-class variance.
    ///
    /// The midpoint uses the adjacent occupied coordinates on either side
    /// of the split. Empty bins do not affect it. A single occupied bin
    /// returns its coordinate. A nonfinite score returns [ImageError::Overflow].
    pub fn otsu_threshold(self) -> Result<f64> {
        estimate!(self, otsu_threshold)
    }

    /// Find an intensity threshold that preserves the first three raw moments of the
    /// distribution.
    ///
    /// A single occupied bin returns its coordinate. To compute a numerical
    /// moment about an arbitrary center, use [Self::moment].
    pub fn moments_threshold(self) -> Result<f64> {
        estimate!(self, moments_threshold)
    }

    /// Prepare the histogram for equalization by writing cumulative counts and resetting
    /// occurrence ranks without rechecking the total.
    ///
    /// # Arguments
    ///
    /// * `prefix` — Writable storage with one more entry than bins. The first is set to zero.
    /// * `rank` — Mutable occurrence counter per bin, reset for a new sweep.
    pub fn prepare_equalization(self, prefix: &mut [u64], rank: &mut [u64]) -> Result<()> {
        crate::intensity::prepare_checked(self.counts, prefix, rank)
    }
}

/// Return the count-weighted mean of the histogram as a Float64 value.
#[doc(hidden)]
#[macro_export]
macro_rules! __cp_histogram_mean {
    ($hist:expr $(,)?) => {
        ($hist).moment(1, 0.0)
    };
}

/// Compute the population variance of the histogram using the total count as the denominator.
#[doc(hidden)]
#[macro_export]
macro_rules! __cp_histogram_var {
    ($hist:expr $(,)?) => {
        ($hist).central_moment(2)
    };
}

/// Compute the population standard deviation of the histogram.
#[doc(hidden)]
#[macro_export]
macro_rules! __cp_histogram_std {
    ($hist:expr $(,)?) => {
        $crate::reductions::var!($hist).map(f64::sqrt)
    };
}

/// Measure the asymmetry of the histogram using its standardized third moment.
#[doc(hidden)]
#[macro_export]
macro_rules! __cp_histogram_skew {
    ($hist:expr $(,)?) => {
        ($hist).standardized_moment(3)
    };
}

/// Compute Pearson kurtosis from the fourth standardized moment. A Gaussian distribution has
/// kurtosis 3.
#[doc(hidden)]
#[macro_export]
macro_rules! __cp_histogram_kurt {
    ($hist:expr $(,)?) => {
        ($hist).standardized_moment(4)
    };
}

fn power(x: f64, order: u32) -> f64 {
    match order {
        0 => 1.,
        1 => x,
        2 => x * x,
        3 => x * x * x,
        4 => (x * x) * (x * x),
        _ => {
            // Split the exponent to cover the full unsigned range.
            let half = x.powi((order / 2) as i32);
            if order.is_multiple_of(2) {
                half * half
            } else {
                half * half * x
            }
        }
    }
}

fn moment(it: impl Iterator<Item = (f64, u64)>, n: u64, order: u32, center: f64) -> Result<f64> {
    // Compensate for cancellation in odd moments. Weight before summing
    // so a large count alone cannot overflow a finite representative.
    let mut sum: f64 = 0.;
    let mut correction = 0.;
    for (x, count) in it {
        let term = power(x - center, order) * (count as f64 / n as f64);
        let next = sum + term;
        correction += if sum.abs() >= term.abs() {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    let result = sum + correction;
    if result.is_finite() {
        Ok(result)
    } else {
        Err(ImageError::Overflow)
    }
}

fn centered(
    it: impl Iterator<Item = (f64, u64)> + Clone,
    n: u64,
    order: u32,
    standardize: bool,
) -> Result<f64> {
    // Keep the mean relative to an occupied bin. Adjacent integer keys
    // near 2^53 can have a midpoint that rounds to either endpoint.
    let origin = it.clone().next().unwrap().0;
    let shifted = it.map(|(x, m)| (x - origin, m));
    let mean = moment(shifted.clone(), n, 1, 0.)?;
    if !standardize {
        return moment(shifted, n, order, mean);
    }
    // Normalize before taking powers to avoid forming sigma^3 or sigma^4.
    let scale = shifted
        .clone()
        .map(|(x, _)| (x - mean).abs())
        .fold(0., f64::max);
    if scale == 0. {
        return Err(ImageError::Kernel);
    }
    let scaled = shifted.map(|(x, m)| ((x - mean) / scale, m));
    let sigma = moment(scaled.clone(), n, 2, 0.)?.sqrt();
    match order {
        0 | 2 => Ok(1.),
        1 => Ok(0.),
        _ => moment(scaled.map(|(x, m)| (x / sigma, m)), n, order, 0.),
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

fn otsu_threshold(it: impl Iterator<Item = (f64, u64)> + Clone, n: u64) -> Result<f64> {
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

fn moments_threshold(it: impl Iterator<Item = (f64, u64)> + Clone, n: u64) -> Result<f64> {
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
