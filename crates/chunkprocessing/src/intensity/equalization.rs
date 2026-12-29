//! Ordered second sweep over caller-owned histogram state.
use crate::{reductions::DenseSample, region::Result, ImageError, Scalar};

fn dimensions(counts: &[u64], prefix: &[u64], rank: &[u64]) -> Result<()> {
    if counts.is_empty() || prefix.len() != counts.len() + 1 || rank.len() != counts.len() {
        return Err(ImageError::Buffer);
    }
    Ok(())
}

/// Prepare a histogram for repeated equalization by writing `counts.len() + 1` cumulative counts
/// and resetting one occurrence rank per bin.
///
/// # Arguments
///
/// * `counts` — Bin populations in increasing coordinate order, including empty bins.
/// * `prefix` — Writable counts.len() + 1 entries. Entry zero is initialized to zero.
/// * `rank` — One counter per bin, reset to zero.
pub fn prepare_equalization(counts: &[u64], prefix: &mut [u64], rank: &mut [u64]) -> Result<()> {
    dimensions(counts, prefix, rank)?;
    crate::reductions::checked_mass(counts)?;
    initialize(counts, prefix, rank);
    Ok(())
}

pub(crate) fn prepare_checked(counts: &[u64], prefix: &mut [u64], rank: &mut [u64]) -> Result<()> {
    dimensions(counts, prefix, rank)?;
    initialize(counts, prefix, rank);
    Ok(())
}

fn initialize(counts: &[u64], prefix: &mut [u64], rank: &mut [u64]) {
    prefix[0] = 0;
    for (i, &c) in counts.iter().enumerate() {
        prefix[i + 1] = prefix[i] + c;
    }
    rank.fill(0);
}

pub(super) fn validate(counts: &[u64], prefix: &[u64], rank: &[u64]) -> Result<()> {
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

/// Equalize image intensities using a histogram with one bin per possible input value. Preserve
/// ranks across spans in logical order.
///
/// # Arguments
///
/// * `src` — Active input samples in logical order, excluding unused capacity.
/// * `counts` — Bin populations in increasing coordinate order, including empty bins.
/// * `prefix` — Cumulative counts starting at zero, with one more entry than bins.
/// * `rank` — One mutable occurrence counter per bin. Preserve across successive spans and
///   restart for each new sweep.
/// * `dst` — Writable result storage with one element per active input position.
pub fn equalize_dense_into<T: DenseSample>(
    src: &[T],
    counts: &[u64],
    prefix: &[u64],
    rank: &mut [u64],
    dst: &mut [T],
) -> Result<()> {
    validate(counts, prefix, rank)?;
    apply_dense(
        src,
        counts,
        prefix,
        rank,
        [T::LOW.into(), T::HIGH.into()],
        dst,
    )
}

/// Equalize the next input slice in O(samples) using the cumulative counts from
/// [prepare_equalization].
/// Keep the prefix immutable, preserving rank in stream order. Only visited
/// bins are checked. On error discard the destination and advancing ranks.
///
/// # Arguments
///
/// * `src` — Active input samples in logical order, excluding unused capacity.
/// * `prefix` — Cumulative counts starting at zero, with one more entry than bins.
/// * `rank` — One mutable occurrence counter per bin. Preserve across successive spans and
///   restart for each new sweep.
/// * `dst` — Writable result storage with one element per active input position.
pub fn equalize_prepared_dense_into<T: DenseSample>(
    src: &[T],
    prefix: &[u64],
    rank: &mut [u64],
    dst: &mut [T],
) -> Result<()> {
    if prefix.len() != T::BINS + 1 || rank.len() != T::BINS || src.len() != dst.len() {
        return Err(ImageError::Buffer);
    }
    let total = prefix[T::BINS];
    if prefix[0] != 0 || total == 0 {
        return Err(ImageError::Kernel);
    }
    let (low, high): (f64, f64) = (T::LOW.into(), T::HIGH.into());
    let scale = (high - low) / total as f64;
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
}

// The owned Equalizer validates once at creation and keeps its state private.
pub(crate) fn apply_dense<T: DenseSample>(
    src: &[T],
    counts: &[u64],
    prefix: &[u64],
    rank: &mut [u64],
    domain: [f64; 2],
    dst: &mut [T],
) -> Result<()> {
    if counts.len() != T::BINS || src.len() != dst.len() {
        return Err(ImageError::Buffer);
    }
    let mut m = Mapping::new(counts, prefix, rank, domain);
    for (&x, d) in src.iter().zip(dst) {
        *d = T::nearest(m.next(x.bin()));
    }
    Ok(())
}

fn domain<K: Scalar>(keys: &[K], bins: usize) -> Result<[f64; 2]> {
    if keys.len() != bins || bins == 0 {
        return Err(ImageError::Buffer);
    }
    let lo = keys[0].into();
    let mut hi = lo;
    for &x in &keys[1..] {
        let v = x.into();
        if !v.is_finite() || v <= hi {
            return Err(ImageError::Kernel);
        }
        hi = v;
    }
    if !(hi - lo).is_finite() {
        return Err(ImageError::Kernel);
    }
    Ok([lo, hi])
}

/// Sparse model keys with a type-specific interpolation and rounding rule.
pub trait SparseKey: Copy {
    #[doc(hidden)]
    fn replay(
        src: &[Self],
        keys: &[Self],
        counts: &[u64],
        prefix: &[u64],
        rank: &mut [u64],
        dst: &mut [Self],
    ) -> Result<()>;
}

impl<T: Scalar> SparseKey for T {
    fn replay(
        src: &[T],
        keys: &[T],
        counts: &[u64],
        prefix: &[u64],
        rank: &mut [u64],
        dst: &mut [T],
    ) -> Result<()> {
        validate(counts, prefix, rank)?;
        if src.len() != dst.len() {
            return Err(ImageError::Buffer);
        }
        let mut m = Mapping::new(counts, prefix, rank, domain(keys, counts.len())?);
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
/// Equalize image intensities using a sparse histogram, interpolating between sorted keys.
/// For Int64 and UInt64 use exact integer keys and rational masses,
/// with one nearest-even rounding at the final destination.
///
/// # Arguments
///
/// * `src` — Active input samples in logical order, excluding unused capacity.
/// * `keys` — Strictly increasing coordinates, one per count.
/// * `counts` — Bin populations in increasing coordinate order, including empty bins.
/// * `prefix` — Cumulative counts starting at zero, with one more entry than bins.
/// * `rank` — One mutable occurrence counter per bin. Preserve across successive spans and
///   restart for each new sweep.
/// * `dst` — Writable result storage with one element per active input position.
pub fn equalize_keys_into<T: SparseKey>(
    src: &[T],
    keys: &[T],
    counts: &[u64],
    prefix: &[u64],
    rank: &mut [u64],
    dst: &mut [T],
) -> Result<()> {
    T::replay(src, keys, counts, prefix, rank, dst)
}

/// Equalize image intensities using bins defined by their left edges and caller-owned occurrence
/// ranks.
///
/// # Arguments
///
/// * `src` — Active input samples in logical order, excluding unused capacity.
/// * `edges` — Increasing left edges in input intensity units.
/// * `counts` — Bin populations in increasing coordinate order, including empty bins.
/// * `prefix` — Cumulative counts starting at zero, with one more entry than bins.
/// * `rank` — One mutable occurrence counter per bin. Preserve across successive spans and
///   restart for each new sweep.
/// * `dst` — Writable result storage with one element per active input position.
pub fn equalize_bins_into<T: Scalar>(
    src: &[T],
    edges: &[f64],
    counts: &[u64],
    prefix: &[u64],
    rank: &mut [u64],
    dst: &mut [T],
) -> Result<()> {
    if src.len() != dst.len() {
        return Err(ImageError::Buffer);
    }
    validate(counts, prefix, rank)?;
    let mut m = Mapping::new(counts, prefix, rank, domain(edges, counts.len())?);
    for (&sample, d) in src.iter().zip(dst) {
        let x = sample.into();
        *d = if x.is_finite() {
            T::nearest(m.next(edges[1..].partition_point(|&e| e <= x)))
        } else {
            sample
        };
    }
    Ok(())
}
