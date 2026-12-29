//! Fixed-capacity unsigned intermediates for exact sample arithmetic.
//! Callers prove the bit bound before choosing N. No dynamic precision or heap.
use crate::OrderedSample;

mod sealed {
    pub trait Integer {}
    impl Integer for i64 {}
    impl Integer for u64 {}
}

/// A signed or unsigned 64-bit pixel. The signed difference of two fits in i128.
pub(crate) trait Integer64:
    sealed::Integer + OrderedSample + Ord + Into<i128> + TryFrom<i128>
{
}
impl Integer64 for i64 {}
impl Integer64 for u64 {}

#[derive(Clone, Copy)]
pub(crate) struct Words<const N: usize>(pub(crate) [u64; N]);

impl<const N: usize> Words<N> {
    pub(crate) fn from_u128(v: u128) -> Self {
        let mut a = [0; N];
        a[0] = v as u64;
        a[1] = (v >> 64) as u64;
        Self(a)
    }

    pub(crate) fn cmp(&self, b: &Self) -> std::cmp::Ordering {
        self.0.iter().rev().cmp(b.0.iter().rev())
    }

    pub(crate) fn add(mut self, b: Self) -> Self {
        let mut carry = 0;
        for (x, y) in self.0.iter_mut().zip(b.0) {
            let v = u128::from(*x) + u128::from(y) + carry;
            *x = v as u64;
            carry = v >> 64;
        }
        debug_assert_eq!(carry, 0);
        self
    }

    pub(crate) fn sub(mut self, b: Self) -> Self {
        let mut borrow = 0;
        for (x, y) in self.0.iter_mut().zip(b.0) {
            let v = i128::from(*x) - i128::from(y) + borrow;
            *x = v as u64;
            borrow = v >> 64;
        }
        debug_assert_eq!(borrow, 0);
        self
    }

    pub(crate) fn mul(mut self, m: u64) -> Self {
        let mut carry = 0;
        for x in &mut self.0 {
            let v = u128::from(*x) * u128::from(m) + carry;
            *x = v as u64;
            carry = v >> 64;
        }
        debug_assert_eq!(carry, 0);
        self
    }

    pub(crate) fn shift(self, bits: usize) -> Self {
        let (words, tail) = (bits / 64, bits % 64);
        let mut out = [0; N];
        for i in words..N {
            out[i] = self.0[i - words] << tail;
            if tail != 0 && i > words {
                out[i] |= self.0[i - words - 1] >> (64 - tail);
            }
        }
        Self(out)
    }
}
