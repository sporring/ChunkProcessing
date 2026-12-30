//! Ordered second sweep over caller-owned histogram state.
use super::{Bins, DenseSample, HistogramView, ImageError, Result};
use crate::{Scalar, View, ViewMut};

// Match local indices, even if the caller places the output at a different origin.
fn visit_pairs<T, const D: usize>(
    src: View<T, D>,
    mut dst: ViewMut<T, D>,
    mut visit: impl FnMut(&[T], &mut [T]) -> Result<()>,
) -> Result<()> {
    if src.shape() != dst.shape() {
        return Err(ImageError::Layout);
    }
    let (a, b) = (src.region(), dst.region());
    if let (Some(x), Some(y)) = (src.packed(a), dst.packed_mut(b)) {
        return visit(x, y);
    }
    for (p, q) in a.rows().zip(b.rows()) {
        visit(src.row(p), dst.row_mut(q))?;
    }
    Ok(())
}

fn dimensions(counts: &[u64], prefix: &[u64], rank: &[u64]) -> Result<()> {
    if counts.is_empty() || prefix.len() != counts.len() + 1 || rank.len() != counts.len() {
        return Err(ImageError::Buffer);
    }
    Ok(())
}

impl<K: SparseKey> HistogramView<'_, K> {
    /// Prepare one ordered equalization sweep using the already validated counts.
    ///
    /// * `prefix` — One more entry than bins. Receives cumulative counts starting at zero.
    /// * `rank` — One occurrence counter per bin. All counters are reset to zero.
    pub fn prepare_equalization(self, prefix: &mut [u64], rank: &mut [u64]) -> Result<()> {
        let counts = self.counts;
        dimensions(counts, prefix, rank)?;
        prefix[0] = 0;
        for (i, &c) in counts.iter().enumerate() {
            prefix[i + 1] = prefix[i] + c;
        }
        rank.fill(0);
        Ok(())
    }
}

pub fn prepared_total<T: DenseSample>(prefix: &[u64], rank: &[u64]) -> Result<u64> {
    if prefix.len() != T::BINS + 1 || rank.len() != T::BINS {
        return Err(ImageError::Buffer);
    }
    let total = prefix[T::BINS];
    if prefix[0] != 0 || total == 0 {
        return Err(ImageError::Kernel);
    }
    Ok(total)
}

pub fn validate(counts: &[u64], prefix: &[u64], rank: &[u64]) -> Result<()> {
    dimensions(counts, prefix, rank)?;
    if prefix[0] != 0 || prefix[counts.len()] == 0 {
        return Err(ImageError::Kernel);
    }
    // CPU tuning: independent checks let the compiler vectorize large domains.
    // Reject descending prefixes separately so a wrapped sum cannot pass.
    let mut invalid = false;
    for (i, (&c, &j)) in counts.iter().zip(rank).enumerate() {
        let (start, end) = (prefix[i], prefix[i + 1]);
        invalid |= (end < start) | (end.wrapping_sub(start) != c) | ((j != 0) & (j >= c));
    }
    if invalid {
        return Err(ImageError::Kernel);
    }
    Ok(())
}

// Return the integer part of this occurrence's mass. Validation guarantees
// rank < count for occupied bins, so both additions fit even at u64::MAX.
pub(super) fn advance(start: u64, count: u64, rank: &mut u64) -> u64 {
    let j = *rank;
    if count != 0 {
        *rank = if j + 1 == count { 0 } else { j + 1 };
    }
    start + j
}

fn next_mass(start: u64, count: u64, rank: &mut u64) -> f64 {
    let whole = advance(start, count, rank);
    // CPU numerics: round the integer once before applying the half-rank.
    whole as f64 + if count == 0 { 0.0 } else { 0.5 }
}

struct Mapping<'a> {
    counts: &'a [u64],
    prefix: &'a [u64],
    rank: &'a mut [u64],
    low: f64,
    high: f64,
    scale: f64,
}
impl<'a> Mapping<'a> {
    fn new(
        counts: &'a [u64],
        prefix: &'a [u64],
        rank: &'a mut [u64],
        [low, high]: [f64; 2],
    ) -> Self {
        Self {
            counts,
            prefix,
            rank,
            low,
            high,
            scale: (high - low) / prefix[counts.len()] as f64,
        }
    }
    fn value(&self, mass: f64) -> f64 {
        // CPU numerics: one f64 FMA, no intermediate Float32 rounding.
        mass.mul_add(self.scale, self.low)
            .clamp(self.low, self.high)
    }
    fn next(&mut self, i: usize) -> f64 {
        let mass = next_mass(self.prefix[i], self.counts[i], &mut self.rank[i]);
        self.value(mass)
    }
    fn midpoint(&self, i: usize) -> f64 {
        self.value(self.prefix[i] as f64 + 0.5 * self.counts[i] as f64)
    }
    fn sparse<T: Scalar>(&mut self, keys: &[T], x: f64) -> f64 {
        let right = keys.partition_point(|&k| k.into() < x);
        if right == keys.len() {
            return self.midpoint(right - 1);
        }
        let hi = keys[right].into();
        if hi == x {
            return self.next(right);
        }
        if right == 0 {
            return self.midpoint(0);
        }
        let lo = keys[right - 1].into();
        let a = self.midpoint(right - 1);
        let b = self.midpoint(right);
        ((x - lo) / (hi - lo)).mul_add(b - a, a).clamp(a, b)
    }
}

impl<'a> HistogramView<'a> {
    /// Borrow one count per possible value of a signed or unsigned 8- or 16-bit pixel.
    ///
    /// * `counts` — Exactly 256 or 65,536 entries, starting at the minimum of `T`.
    pub fn dense<T: DenseSample>(counts: &'a [u64]) -> Result<Self> {
        if counts.len() != T::BINS {
            return Err(ImageError::Buffer);
        }
        Self::integer(i64::from(T::MINIMUM), counts)
    }

    /// Equalize a dense integer image over its full type range, checking every bin before writing.
    ///
    /// * `src` — Samples in logical order. The histogram must span the full range of `T`.
    /// * `prefix` — Cumulative counts from [Self::prepare_equalization].
    /// * `rank` — One mutable occurrence counter per bin. Carry across consecutive views.
    /// * `dst` — Same shape as `src`. Strides and origins may differ.
    pub fn equalize_dense_into<T: DenseSample, const D: usize>(
        self,
        src: View<T, D>,
        prefix: &[u64],
        rank: &mut [u64],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        self.check_dense::<T>()?;
        validate(self.counts, prefix, rank)?;
        self.apply_dense(src, prefix, rank, [T::LOW.into(), T::HIGH.into()], dst)
    }

    fn check_dense<T: DenseSample>(self) -> Result<()> {
        if self.counts.len() != T::BINS {
            return Err(ImageError::Buffer);
        }
        if !matches!(self.bins, Bins::Integer {first} if first == i64::from(T::MINIMUM)) {
            return Err(ImageError::Kernel);
        }
        Ok(())
    }

    /// Equalize the next image in O(samples) using the cumulative counts from
    /// [Self::prepare_equalization]. This associated function needs only the
    /// prepared state, so the original histogram can be released.
    /// Keep the prefix immutable, preserving rank in stream order. Only visited
    /// bins are checked. On error discard the destination and advancing ranks.
    ///
    /// # Arguments
    ///
    /// * `src` — Input view in X-fastest order, skipping padding and unused capacity.
    /// * `prefix` — Cumulative counts starting at zero, with one more entry than bins.
    /// * `rank` — One mutable occurrence counter per bin. Preserve across successive views and
    ///   restart for each new sweep.
    /// * `dst` — Same shape as `src`. Strides and origins may differ.
    pub fn equalize_prepared_dense_into<T: DenseSample, const D: usize>(
        src: View<T, D>,
        prefix: &[u64],
        rank: &mut [u64],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        let total = prepared_total::<T>(prefix, rank)?;
        let (low, high): (f64, f64) = (T::LOW.into(), T::HIGH.into());
        let scale = (high - low) / total as f64;
        visit_pairs(src, dst, |src, dst| {
            for (&x, d) in src.iter().zip(dst) {
                let i = x.bin();
                let (start, end, j) = (prefix[i], prefix[i + 1], rank[i]);
                let count = end.checked_sub(start).ok_or(ImageError::Kernel)?;
                if end > total || (j != 0 && j >= count) {
                    return Err(ImageError::Kernel);
                }
                let mass = next_mass(start, count, &mut rank[i]);
                // CPU numerics: match Mapping::next including UInt64 rounding.
                *d = T::nearest(mass.mul_add(scale, low).clamp(low, high));
            }
            Ok(())
        })
    }

    // The owned Equalizer validates once at creation and keeps its state private.
    fn apply_dense<T: DenseSample, const D: usize>(
        self,
        src: View<T, D>,
        prefix: &[u64],
        rank: &mut [u64],
        domain: [f64; 2],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        let mut m = Mapping::new(self.counts, prefix, rank, domain);
        visit_pairs(src, dst, |src, dst| {
            for (&x, d) in src.iter().zip(dst) {
                *d = T::nearest(m.next(x.bin()));
            }
            Ok(())
        })
    }
}

fn domain(low: f64, high: f64) -> Result<[f64; 2]> {
    if !(high - low).is_finite() {
        return Err(ImageError::Kernel);
    }
    Ok([low, high])
}

/// Sparse model keys with a type-specific interpolation and rounding rule.
#[expect(
    private_bounds,
    reason = "only validated histogram keys may enter replay"
)]
pub trait SparseKey: Replay {}
impl<K: Replay> SparseKey for K {}

pub(super) trait Replay: Copy + PartialOrd {
    fn finite_key(self) -> bool {
        true
    }

    fn replay(
        src: &[Self],
        keys: &[Self],
        counts: &[u64],
        prefix: &[u64],
        rank: &mut [u64],
        dst: &mut [Self],
    ) -> Result<()>;
}

impl<T: Scalar + PartialOrd> Replay for T {
    fn finite_key(self) -> bool {
        self.into().is_finite()
    }

    fn replay(
        src: &[T],
        keys: &[T],
        counts: &[u64],
        prefix: &[u64],
        rank: &mut [u64],
        dst: &mut [T],
    ) -> Result<()> {
        let mut m = Mapping::new(
            counts,
            prefix,
            rank,
            domain(keys[0].into(), keys[keys.len() - 1].into())?,
        );
        for (&sample, d) in src.iter().zip(dst) {
            let x = sample.into();
            *d = if x.is_finite() {
                T::nearest(m.sparse(keys, x))
            } else {
                sample
            };
        }
        Ok(())
    }
}
impl<K: SparseKey> HistogramView<'_, K> {
    /// Equalize exact key matches and interpolate between neighboring key midpoints.
    /// Only exact matches advance ranks. Int64 and UInt64 use exact rational masses
    /// and one nearest-even rounding at the final store.
    ///
    /// * `src` — Samples of the same type as the keys supplied to [Self::explicit].
    /// * `prefix` — Cumulative counts from [Self::prepare_equalization].
    /// * `rank` — One occurrence counter per key, carried across consecutive views.
    /// * `dst` — Same shape as `src`. Nonfinite samples pass through unchanged.
    pub fn equalize_keys_into<const D: usize>(
        self,
        src: View<K, D>,
        prefix: &[u64],
        rank: &mut [u64],
        dst: ViewMut<K, D>,
    ) -> Result<()> {
        let Bins::Explicit(keys) = self.bins else {
            return Err(ImageError::Kernel);
        };
        validate(self.counts, prefix, rank)?;
        visit_pairs(src, dst, |x, y| {
            K::replay(x, keys, self.counts, prefix, rank, y)
        })
    }
}

impl HistogramView<'_> {
    /// Equalize intensities using the histogram coordinates as inclusive left edges.
    /// Samples below the first edge use the first bin. Each finite sample advances
    /// the rank of its bin if the bin has a nonzero count.
    ///
    /// * `src` — Active input samples in logical order.
    /// * `prefix` — Cumulative counts from [Self::prepare_equalization].
    /// * `rank` — One occurrence counter per bin, carried across consecutive views.
    /// * `dst` — Same shape as `src`. Nonfinite samples pass through unchanged.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{statistics::HistogramView, Shape, View, ViewMut};
    /// let h = HistogramView::explicit(&[0., 10.], &[2, 2])?;
    /// let (mut prefix, mut rank) = ([0; 3], [0; 2]);
    /// h.prepare_equalization(&mut prefix, &mut rank)?;
    /// let shape = Shape::new([3])?;
    /// let src = View::new(&[0., 5., 0.], shape)?;
    /// let mut dst = [0.; 3];
    /// h.equalize_bins_into(src, &prefix, &mut rank, ViewMut::new(&mut dst, shape)?)?;
    /// assert_eq!(dst, [1.25, 3.75, 1.25]); // true
    /// rank.fill(0);
    /// h.equalize_keys_into(src, &prefix, &mut rank, ViewMut::new(&mut dst, shape)?)?;
    /// assert_eq!(dst, [1.25, 5., 3.75]); // true
    /// # Ok(())
    /// # }
    /// ```
    pub fn equalize_bins_into<T: Scalar, const D: usize>(
        self,
        src: View<T, D>,
        prefix: &[u64],
        rank: &mut [u64],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        validate(self.counts, prefix, rank)?;
        let last = self.counts.len() - 1;
        fn replay<T: Scalar, const D: usize>(
            src: View<T, D>,
            mut m: Mapping,
            index: impl Fn(f64) -> usize,
            dst: ViewMut<T, D>,
        ) -> Result<()> {
            visit_pairs(src, dst, |src, dst| {
                for (&sample, d) in src.iter().zip(dst) {
                    let x = sample.into();
                    *d = if x.is_finite() {
                        T::nearest(m.next(index(x)))
                    } else {
                        sample
                    };
                }
                Ok(())
            })
        }
        let mapping = |rank, ends| Mapping::new(self.counts, prefix, rank, ends);
        match self.bins {
            Bins::Explicit(edges) => replay(
                src,
                mapping(rank, domain(edges[0], edges[last])?),
                |x| edges[1..].partition_point(|&e| e <= x),
                dst,
            ),
            Bins::Integer { first } => replay(
                src,
                mapping(rank, [first as f64, (first + last as i64) as f64]),
                |x| {
                    (x.floor() as i64)
                        .saturating_sub(first)
                        .clamp(0, last as i64) as usize
                },
                dst,
            ),
            Bins::Uniform { first, step } => {
                let edge = |i: usize| first + i as f64 * step;
                // Compare generated edges directly. A rounded quotient can put exact ties in the preceding bin.
                replay(
                    src,
                    mapping(rank, domain(first, edge(last))?),
                    |x| {
                        let (mut lo, mut hi) = (0, last);
                        while lo < hi {
                            let mid = lo + (hi - lo).div_ceil(2);
                            if edge(mid) <= x {
                                lo = mid;
                            } else {
                                hi = mid - 1;
                            }
                        }
                        lo
                    },
                    dst,
                )
            }
        }
    }
}
/// A dense integer histogram with owned prefix and rank buffers for repeated equalization.
/// Construct it with [HistogramView::equalizer].
pub struct Equalizer<'a> {
    histogram: HistogramView<'a>,
    prefix: Vec<u64>,
    rank: Vec<u64>,
    domain: [f64; 2],
}

impl<'a> HistogramView<'a> {
    /// Prepare a dense histogram for repeated equalization to a custom output range.
    /// The plan borrows the counts and owns its prefix and occurrence ranks.
    ///
    /// * `[low, high]` — Increasing finite output endpoints with a finite difference.
    pub fn equalizer(self, [low, high]: [f64; 2]) -> Result<Equalizer<'a>> {
        let n = self.counts.len();
        if !matches!(
            (self.bins, n),
            (Bins::Integer { first: 0 }, 256 | 65536)
                | (Bins::Integer { first: -128 }, 256)
                | (Bins::Integer { first: -32768 }, 65536)
        ) || low >= high
            || !(high - low).is_finite()
        {
            return Err(ImageError::Kernel);
        }
        let mut prefix = crate::types::filled(n + 1, 0)?;
        let mut rank = crate::types::filled(n, 0)?;
        self.prepare_equalization(&mut prefix, &mut rank)?;
        Ok(Equalizer {
            histogram: self,
            prefix,
            rank,
            domain: [low, high],
        })
    }
}
impl Equalizer<'_> {
    /// Restart equalization with the same histogram by clearing each bin’s occurrence rank.
    pub fn reset(&mut self) {
        self.rank.fill(0)
    }
    /// Equalize the next image without allocating, continuing from the previous
    /// occurrence ranks. Bin zero is the minimum of T.
    /// Use the same sample type throughout each ordered sweep.
    ///
    /// # Arguments
    ///
    /// * `src` — Input view in X-fastest order, skipping padding and unused capacity.
    /// * `dst` — Same shape as `src`. Strides and origins may differ.
    pub fn apply<T: DenseSample, const D: usize>(
        &mut self,
        src: View<T, D>,
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        self.histogram.check_dense::<T>()?;
        self.histogram
            .apply_dense(src, &self.prefix, &mut self.rank, self.domain, dst)
    }
}
