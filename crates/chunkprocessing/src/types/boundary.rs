/// Map samples outside the physical image. Interior chunk seams use real neighbors.
/// A rectangular window in global coordinates must span any axis that wraps.
/// For streamed local filters, the caller can instead supply wrapped neighbors
/// in order, number the borrowed views locally and request only the center.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Treat exterior samples as zero, regardless of the configured fill value.
    Zero,
    /// Reflect and repeat the edge sample.
    Reflect,
    /// Reflect about the edge sample without repeating it.
    Mirror,
    /// Clamp each coordinate to the nearest valid index.
    Nearest,
    /// Repeat the axis periodically. On an axis of length four,
    /// position −1 reads index 3 and position 4 reads index 0.
    Periodic,
    /// Supply the configured exterior value, or zero when no value is specified.
    Constant,
}

impl Boundary {
    // The full-XY kernels currently specialize only zero and nearest edges.
    pub(crate) fn replicate_xy(self) -> Result<bool, crate::ImageError> {
        match self {
            Self::Zero => Ok(false),
            Self::Nearest => Ok(true),
            _ => Err(crate::ImageError::Kernel),
        }
    }

    /// Map a signed sample position to an index on the physical image axis.
    ///
    /// Positions inside the axis keep their index. Outside it, `Zero` and `Constant` return
    /// `None` so the caller can supply the fill value, and `Reflect` folds the position
    /// back into the image, repeating each edge sample. An empty axis always
    /// returns `None`.
    ///
    /// # Arguments
    ///
    /// * `index` — Signed sample position before applying the exterior rule.
    /// * `length` — Physical length of this axis. Zero has no valid sample.
    ///
    /// ```
    /// use chunkprocessing::Boundary;
    /// assert_eq!(Boundary::Periodic.map(-1, 4), Some(3));
    /// assert_eq!(Boundary::Zero.map(-1, 4), None);
    /// assert_eq!(Boundary::Reflect.map(-1, 4), Some(0));
    /// assert_eq!(Boundary::Reflect.map(4, 4), Some(3));
    /// assert_eq!(Boundary::Reflect.map(5, 4), Some(2));
    /// ```
    #[inline]
    pub fn map(self, index: i128, length: u64) -> Option<u64> {
        let n = i128::from(length);
        if (0..n).contains(&index) {
            return Some(index as u64);
        }
        if n == 0 {
            return None;
        }
        self.exterior(index, length)
    }

    // CPU tuning: both callers have already checked the interior. Keep
    // the fast usize offset path free of duplicate wide range checks.
    #[inline]
    fn exterior(self, index: i128, length: u64) -> Option<u64> {
        let n = i128::from(length);
        Some(match self {
            Self::Zero | Self::Constant => return None,
            Self::Nearest => index.clamp(0, n - 1),
            Self::Periodic => index.rem_euclid(n),
            Self::Mirror if length == 1 => 0,
            Self::Reflect | Self::Mirror => {
                let period = 2 * (n - i128::from(self == Self::Mirror));
                let i = index.rem_euclid(period);
                i.min(period - i - i128::from(self == Self::Reflect))
            }
        } as u64)
    }

    #[inline]
    pub(crate) fn fill<T: Default>(self, constant: T) -> T {
        if self == Self::Zero {
            T::default()
        } else {
            constant
        }
    }

    #[inline]
    pub(crate) fn uses_fill(self) -> bool {
        matches!(self, Self::Zero | Self::Constant)
    }

    #[inline]
    pub(crate) fn wraps(self, start: u64, end: u64, radius: u64, length: u64) -> bool {
        self == Self::Periodic && (start < radius || length - end < radius)
    }

    /// Map a position plus a signed offset on a nonempty axis to a source index.
    /// Return None for a constant exterior so the caller can supply the fill value.
    #[inline]
    pub(crate) fn offset(self, p: usize, delta: i64, len: usize) -> Option<usize> {
        if let Some(q) = isize::try_from(delta)
            .ok()
            .and_then(|d| p.checked_add_signed(d))
            .filter(|&q| q < len)
        {
            return Some(q);
        }
        self.exterior(p as i128 + delta as i128, len as u64)
            .map(|i| i as usize)
    }
}
