//! Exact sparse histogram replay for signed and unsigned 64-bit keys.
use super::{
    equalization::{advance, validate},
    ImageError, Result, SparseKey,
};
use crate::{wide::Words, Integer64};

macro_rules! sparse {
    ($t:ty) => {
        impl SparseKey for $t {
            fn replay(
                src: &[Self],
                keys: &[Self],
                counts: &[u64],
                prefix: &[u64],
                rank: &mut [u64],
                dst: &mut [Self],
            ) -> Result<()> {
                replay(src, keys, counts, prefix, rank, dst)
            }
        }
    };
}
sparse!(u64);
sparse!(i64);

fn replay<T: Integer64>(
    src: &[T],
    keys: &[T],
    counts: &[u64],
    prefix: &[u64],
    rank: &mut [u64],
    dst: &mut [T],
) -> Result<()> {
    validate(counts, prefix, rank)?;
    if src.len() != dst.len() || keys.len() != counts.len() {
        return Err(ImageError::Buffer);
    }
    if keys.windows(2).any(|p| p[0] >= p[1]) {
        return Err(ImageError::Kernel);
    }
    let low = keys[0].into();
    let width = (keys[keys.len() - 1].into() - low) as u64;
    let total = 2 * u128::from(prefix[keys.len()]);
    let midpoint = |i: usize| 2 * u128::from(prefix[i]) + u128::from(counts[i]);
    for (&x, d) in src.iter().zip(dst) {
        let i = keys.partition_point(|&k| k < x);
        // All masses are doubled to keep the half-rank exact.
        let value = if i < keys.len() && keys[i] == x {
            let count = counts[i];
            let whole = advance(prefix[i], count, &mut rank[i]);
            let mass = 2 * u128::from(whole) + u128::from(count != 0);
            scale(low, width, total, mass, 0, 1, 0)
        } else if i == 0 || i == keys.len() {
            scale(low, width, total, midpoint(i.saturating_sub(1)), 0, 1, 0)
        } else {
            let a = (keys[i].into() - x.into()) as u64;
            let b = (x.into() - keys[i - 1].into()) as u64;
            scale(low, width, total, midpoint(i - 1), midpoint(i), a, b)
        };
        *d = T::try_from(value).map_err(|_| ImageError::Overflow)?;
    }
    Ok(())
}

// CPU numerics: scale an interpolated mass without converting the key,
// rank or output to floating point. The integer part includes the signed
// domain offset before applying the half-even parity test.
fn scale(low: i128, width: u64, total: u128, left: u128, right: u128, a: u64, b: u64) -> i128 {
    let narrow = || {
        let mass = left
            .checked_mul(a.into())?
            .checked_add(right.checked_mul(b.into())?)?;
        Some((
            mass.checked_mul(width.into())?,
            total.checked_mul((a + b).into())?,
        ))
    };
    let (floor, half) = if let Some((num, den)) = narrow() {
        let rem = num % den;
        (low + (num / den) as i128, rem.cmp(&(den - rem)))
    } else {
        let (q, h) = large(width, total, left, right, a, b);
        (low + i128::from(q), h)
    };
    floor + i128::from(half.is_gt() || (half.is_eq() && floor & 1 != 0))
}

// 65-bit doubled mass × 64-bit key gap × 64-bit range needs at most
// 193 bits. The quotient is bounded by the range, hence 64 steps suffice.
#[inline(never)]
fn large(
    width: u64,
    total: u128,
    left: u128,
    right: u128,
    a: u64,
    b: u64,
) -> (u64, std::cmp::Ordering) {
    type W = Words<4>;
    let mut rem = W::from_u128(left)
        .mul(a)
        .add(W::from_u128(right).mul(b))
        .mul(width);
    let den = W::from_u128(total).mul(a + b);
    let mut q = 0;
    for bit in (0..64).rev() {
        let divisor = den.shift(bit);
        if rem.cmp(&divisor).is_ge() {
            rem = rem.sub(divisor);
            q |= 1u64 << bit;
        }
    }
    (q, rem.mul(2).cmp(&den))
}
