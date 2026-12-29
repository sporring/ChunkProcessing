//! Consecutive, independently borrowed full XY planes.
use crate::{region::Result, ImageError};
use std::{marker::PhantomData, ops::Range};

/// A borrowed interval of full XY planes in a logical ZYX volume.
///
/// Entry zero is at `first_z`. A kernel selects its own support for each
/// global output Z. Reuse this window while all its inputs remain live.
///
/// ```
/// use chunkprocessing::{Ball, PlaneWindow};
/// let planes: [&[u8]; 3] = [&[0, 0], &[1, 0], &[0, 1]];
/// let src = PlaneWindow::new([100, 1, 2], 40, &planes).unwrap();
/// let line = Ball::new(1).unwrap().approximate().decompose().nth(2).unwrap(); // +Z
/// let mut dst = [0; 2];
/// line.dilate(src, 40, &mut dst).unwrap();
/// assert_eq!(dst, [1, 0]);
/// line.dilate(src, 41, &mut dst).unwrap();
/// assert_eq!(dst, [1, 1]);
/// ```
#[derive(Debug)]
pub struct PlaneWindow<'a, T, P = &'a [T]> {
    dims: [usize; 3],
    first_z: usize,
    planes: &'a [P],
    sample: PhantomData<&'a T>,
}

// Only the borrow is copied, even when the owner is a Vec.
impl<T, P> Copy for PlaneWindow<'_, T, P> {}
impl<T, P> Clone for PlaneWindow<'_, T, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> PlaneWindow<'a, T> {
    /// Borrow consecutive slices starting at global `first_z`.
    ///
    /// # Arguments
    ///
    /// * `dims` — Logical depth, height and width in pixels.
    /// * `first_z` — Global Z of the first borrowed plane.
    /// * `planes` — Borrowed full XY planes in increasing global Z order.
    pub fn new(dims: [usize; 3], first_z: usize, planes: &'a [&'a [T]]) -> Result<Self> {
        Self::from_owners(dims, first_z, planes)
    }
}

impl<'a, T, P: AsRef<[T]>> PlaneWindow<'a, T, P> {
    /// Borrow an existing table of owners or descriptors without repacking.
    /// Each owner must expose the same immutable slice throughout the borrow.
    /// Validation reads the lengths once and never scans sample values.
    ///
    /// # Arguments
    ///
    /// * `dims` — Logical depth, height and width in pixels.
    /// * `first_z` — Global Z of the first borrowed plane.
    /// * `planes` — Borrowed full XY planes in increasing global Z order.
    pub fn from_owners(dims: [usize; 3], first_z: usize, planes: &'a [P]) -> Result<Self> {
        let [depth, h, w] = dims;
        if dims.contains(&0) {
            return Err(ImageError::Extent);
        }
        let area = h.checked_mul(w).ok_or(ImageError::Overflow)?;
        if planes.is_empty() {
            return Err(ImageError::Window);
        }
        if first_z
            .checked_add(planes.len())
            .ok_or(ImageError::Overflow)?
            > depth
        {
            return Err(ImageError::Bounds);
        }
        if planes.iter().any(|p| p.as_ref().len() != area) {
            return Err(ImageError::Buffer);
        }
        Ok(Self {
            dims,
            first_z,
            planes,
            sample: PhantomData,
        })
    }

    /// Logical depth, height and width, including any unavailable planes.
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Global Z coordinates of the available planes.
    pub fn range(&self) -> Range<usize> {
        self.first_z..self.first_z + self.planes.len()
    }

    /// Borrow the original samples at global Z, if available.
    ///
    /// # Arguments
    ///
    /// * `z` — Global plane coordinate, relative to the full stack.
    pub fn plane(&self, z: usize) -> Option<&'a [T]> {
        self.planes
            .get(z.checked_sub(self.first_z)?)
            .map(AsRef::as_ref)
    }

    /// Select support once per output, before entering the kernel.
    pub(crate) fn require(&self, range: Range<usize>) -> Result<&'a [P]> {
        let start = range
            .start
            .checked_sub(self.first_z)
            .ok_or(ImageError::Coverage)?;
        self.planes
            .get(start..range.end - self.first_z)
            .ok_or(ImageError::Coverage)
    }
}
