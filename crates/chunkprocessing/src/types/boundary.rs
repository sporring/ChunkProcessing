/// How to read samples outside the physical array.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Reflect and repeat the edge sample.
    Reflect,
    /// Reflect about the edge sample without repeating it.
    Mirror,
    /// Clamp each coordinate to the nearest valid index.
    Nearest,
    /// Repeat periodically along this axis.
    Wrap,
    /// Supply the configured constant for exterior samples.
    Constant,
}

impl Mode {
    /// Map a position plus a signed offset on a nonempty axis to a source index.
    /// Return None for a constant exterior so the caller can supply the fill value.
    #[inline]
    pub(crate) fn boundary(self, p: usize, delta: i64, len: usize) -> Option<usize> {
        if let Some(q) = isize::try_from(delta)
            .ok()
            .and_then(|d| p.checked_add_signed(d))
            .filter(|&q| q < len)
        {
            return Some(q);
        }
        let q = p as i128 + delta as i128;
        let n = len as i128;
        Some(match self {
            Self::Constant => return None,
            Self::Nearest => q.clamp(0, n - 1),
            Self::Wrap => q.rem_euclid(n),
            Self::Mirror if len == 1 => 0,
            Self::Reflect | Self::Mirror => {
                let period = 2 * (n - i128::from(self == Self::Mirror));
                let i = q.rem_euclid(period);
                i.min(period - i - i128::from(self == Self::Reflect))
            }
        } as usize)
    }
}
