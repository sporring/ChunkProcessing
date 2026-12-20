//! Global sample coordinates are independent of addressable local storage.
use std::array::from_fn;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageError {
    Rank,
    Extent,
    Overflow,
    Bounds,
    Layout,
    Buffer,
    Axis,
    Window,
    Coverage,
    Kernel,
    Workspace,
}

pub(crate) type Result<T> = std::result::Result<T, ImageError>;

/// Positive extents in logical axis order (X last).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape<const D: usize>([u64; D]);

impl<const D: usize> Shape<D> {
    pub fn new(extents: [u64; D]) -> Result<Self> {
        if !(1..=4).contains(&D) {
            return Err(ImageError::Rank);
        }
        if extents.contains(&0) {
            return Err(ImageError::Extent);
        }
        Ok(Self(extents))
    }
    pub fn extents(self) -> [u64; D] {
        self.0
    }

    /// Only call this when the complete shape must be locally addressable.
    pub fn elements(self) -> Result<usize> {
        self.0
            .into_iter()
            .try_fold(1usize, |n, d| n.checked_mul(usize::try_from(d).ok()?))
            .ok_or(ImageError::Overflow)
    }
}

/// Half-open box in the global sample grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region<const D: usize> {
    pub(crate) start: [u64; D],
    pub(crate) end: [u64; D],
}
impl<const D: usize> Region<D> {
    pub fn new(origin: [u64; D], extents: [u64; D]) -> Result<Self> {
        Shape::new(extents)?;
        let mut end = origin;
        for i in 0..D {
            end[i] = origin[i]
                .checked_add(extents[i])
                .ok_or(ImageError::Overflow)?;
        }
        Ok(Self { start: origin, end })
    }
    pub fn origin(self) -> [u64; D] {
        self.start
    }
    pub fn end(self) -> [u64; D] {
        self.end
    }
    pub fn shape(self) -> Shape<D> {
        Shape(from_fn(|i| self.end[i] - self.start[i]))
    }
    pub fn intersection(self, other: Self) -> Option<Self> {
        let start = from_fn(|i| self.start[i].max(other.start[i]));
        let end = from_fn(|i| self.end[i].min(other.end[i]));
        (0..D)
            .all(|i| start[i] < end[i])
            .then_some(Self { start, end })
    }
    pub fn expand(self, halo: Halo<D>, domain: Shape<D>) -> Result<Self> {
        if (0..D).any(|i| self.end[i] > domain.0[i]) {
            return Err(ImageError::Bounds);
        }
        Ok(Self {
            start: from_fn(|i| self.start[i].saturating_sub(halo.before[i])),
            end: from_fn(|i| self.end[i].saturating_add(halo.after[i]).min(domain.0[i])),
        })
    }

    /// One point at the beginning of each X row, in storage order.
    pub(crate) fn rows(self) -> impl Iterator<Item = [u64; D]> {
        std::iter::successors(Some(self.start), move |&point| {
            let mut next = point;
            for i in (0..D - 1).rev() {
                next[i] += 1;
                if next[i] < self.end[i] {
                    return Some(next);
                }
                next[i] = self.start[i];
            }
            None
        })
    }
}

/// Independent lower and upper support along each axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Halo<const D: usize> {
    before: [u64; D],
    after: [u64; D],
}
impl<const D: usize> Halo<D> {
    pub fn new(before: [u64; D], after: [u64; D]) -> Self {
        Self { before, after }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    Zero,
    Reflect,
}
impl Boundary {
    /// None denotes an exterior zero or a length-zero axis.
    #[inline]
    pub fn map(self, index: i128, length: u64) -> Option<u64> {
        if length == 0 {
            return None;
        }
        let n = i128::from(length);
        match self {
            Self::Zero => (0..n).contains(&index).then_some(index as u64),
            Self::Reflect => {
                let p = index.rem_euclid(2 * n);
                Some(p.min(2 * n - 1 - p) as u64)
            }
        }
    }
}
