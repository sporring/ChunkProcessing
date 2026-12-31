use crate::{region::Result, types::Logic, View, ViewMut};
use std::ops::{BitAnd, BitOr, BitXor, Not};

impl Logic {
    #[inline]
    pub(crate) fn combine<T>(self, a: T, b: T) -> T
    where
        T: BitAnd<Output = T> + BitOr<Output = T> + BitXor<Output = T> + Not<Output = T>,
    {
        match self {
            Self::And => a & b,
            Self::Or => a | b,
            Self::Xor => a ^ b,
            Self::Difference => a & !b,
        }
    }
}

impl<const D: usize> View<'_, u8, D> {
    /// Combine corresponding bits in two byte images, preserving all eight bits.
    /// For example, AND of 2 and 1 is 0. For foreground masks use
    /// [crate::BinaryView::logic_into], where both values are true.
    ///
    /// * `rhs` — Second byte image with the same shape.
    /// * `op` — Bitwise operation. Difference computes `self & !rhs`.
    /// * `dst` — Matching byte output. All views must be contiguous at the origin.
    pub fn bitwise_into(self, rhs: Self, op: Logic, dst: ViewMut<u8, D>) -> Result<()> {
        let shape = self.shape();
        let a = self.into_packed()?;
        let b = rhs.packed_for(shape)?;
        let out = dst.packed_for(shape)?;
        for ((&x, &y), d) in a.iter().zip(b).zip(out) {
            *d = op.combine(x, y);
        }
        Ok(())
    }

    /// Invert all eight bits in each input byte. For example, 1 becomes 254.
    /// To complement a mask use [crate::BinaryView::not_into].
    ///
    /// * `dst` — Matching byte output. Both views must be contiguous at the origin.
    pub fn bitwise_not_into(self, dst: ViewMut<u8, D>) -> Result<()> {
        super::pointwise::map_into(self.into_packed()?, dst.packed_for(self.shape())?, u8::not)
    }
}
