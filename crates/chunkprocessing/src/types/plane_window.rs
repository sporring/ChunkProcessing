//! Consecutive, independently borrowed full XY planes.
use crate::{region::Result, ImageError, Shape};
use std::{marker::PhantomData, ops::Range};

// Shared by pixel and packed planes. The area is in storage elements.
fn validate_planes<T, P: AsRef<[T]>>(
    depth: usize,
    area: usize,
    first_z: usize,
    planes: &[P],
) -> Result<()> {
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
    Ok(())
}

fn select<P>(planes: &[P], first_z: usize, range: Range<usize>) -> Result<&[P]> {
    let start = range
        .start
        .checked_sub(first_z)
        .ok_or(ImageError::Coverage)?;
    planes
        .get(start..range.end - first_z)
        .ok_or(ImageError::Coverage)
}

/// A borrowed interval of full XY planes in a logical ZYX volume.
///
/// Entry zero is at `first_z`. A kernel selects its own support for each
/// global output Z. Reuse this window while all its inputs remain live.
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use chunkprocessing::{Shape, Ball, PlaneWindow};
/// let planes: [&[u8]; 3] = [&[0, 0], &[1, 0], &[0, 1]];
/// let src = PlaneWindow::new(Shape::new([100, 1, 2])?, 40, &planes)?;
/// let line = Ball::new(1)?.approximate().decompose().nth(2).ok_or("missing Z pass")?; // +Z
/// let mut dst = [0; 2];
/// line.dilate(src, 40, &mut dst)?;
/// assert_eq!(dst, [1, 0]);
/// line.dilate(src, 41, &mut dst)?;
/// assert_eq!(dst, [1, 1]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct PlaneWindow<'a, T, P = &'a [T]> {
    shape: Shape<3>,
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
    /// * `shape` — Logical depth, height and width in pixels.
    /// * `first_z` — Global Z of the first borrowed plane.
    /// * `planes` — Borrowed full XY planes in increasing global Z order.
    #[inline]
    pub fn new(shape: Shape<3>, first_z: usize, planes: &'a [&'a [T]]) -> Result<Self> {
        Self::from_owners(shape, first_z, planes)
    }
}

impl<'a, T, P: AsRef<[T]>> PlaneWindow<'a, T, P> {
    /// Borrow an existing table of owners or descriptors without repacking.
    /// Each owner must expose the same immutable slice throughout the borrow.
    /// Validation reads the lengths once and never scans sample values.
    ///
    /// # Arguments
    ///
    /// * `shape` — Logical depth, height and width in pixels.
    /// * `first_z` — Global Z of the first borrowed plane.
    /// * `planes` — Borrowed full XY planes in increasing global Z order.
    #[inline]
    pub fn from_owners(shape: Shape<3>, first_z: usize, planes: &'a [P]) -> Result<Self> {
        let [depth, h, w] = shape.extents();
        let depth = usize::try_from(depth).map_err(|_| ImageError::Overflow)?;
        let area = Shape::new([h, w])?.elements()?;
        validate_planes(depth, area, first_z, planes)?;
        Ok(Self {
            shape,
            first_z,
            planes,
            sample: PhantomData,
        })
    }

    /// Logical depth, height and width, including any unavailable planes.
    pub fn shape(&self) -> Shape<3> {
        self.shape
    }

    // Construction checked each axis. The full volume need not fit in memory.
    pub(crate) fn plane_extents(&self) -> [usize; 3] {
        self.shape.extents().map(|n| n as usize)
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
        select(self.planes, self.first_z, range)
    }
}

/// Independently borrowed packed XY planes in a logical ZYX volume.
///
/// Each row uses `ceil(width / 64)` values of type `u64`, where width counts
/// pixels. Construction checks plane sizes and global coordinates without
/// reading the pixels. A morphology pass checks padding only in its support.
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use chunkprocessing::{Ball, BinaryViewMut, PackedPlaneWindow, Shape};
/// let shape = Shape::new([100, 1, 65])?;
/// let planes: [&[u64]; 2] = [&[1, 0], &[0, 1]];
/// let src = PackedPlaneWindow::new(shape, 40, &planes)?;
/// let mut packed_mask = [0u64; 2];
/// let dst = BinaryViewMut::packed(&mut packed_mask, Shape::new([1, 65])?)?;
/// let ball = Ball::new(1)?.approximate();
/// let z_pass = ball.decompose().nth(2).ok_or("missing Z pass")?;
/// z_pass.dilate_packed(src, 40, dst)?;
/// assert_eq!(packed_mask, [1, 1]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct PackedPlaneWindow<'a, P = &'a [u64]> {
    shape: Shape<3>,
    first_z: usize,
    planes: &'a [P],
}

impl<P> Copy for PackedPlaneWindow<'_, P> {}
impl<P> Clone for PackedPlaneWindow<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

// CPU tuning: inline the two construction paths so callers can share
// shape checks with the destination, especially for single-word rows.
impl<'a> PackedPlaneWindow<'a> {
    /// Borrow consecutive packed planes without copying their data.
    ///
    /// # Arguments
    ///
    /// * `shape` — Full ZYX volume dimensions in pixels.
    /// * `first_z` — Global Z of the first borrowed plane.
    /// * `planes` — Complete packed XY slices in increasing Z order.
    #[inline]
    pub fn new(shape: Shape<3>, first_z: usize, planes: &'a [&'a [u64]]) -> Result<Self> {
        Self::from_owners(shape, first_z, planes)
    }
}

impl<'a, P: AsRef<[u64]>> PackedPlaneWindow<'a, P> {
    /// Borrow a table of owners whose slices remain stable throughout the call.
    ///
    /// # Arguments
    ///
    /// * `shape` — Full ZYX volume dimensions in pixels.
    /// * `first_z` — Global Z of the first borrowed plane.
    /// * `planes` — Complete packed XY planes in increasing Z order.
    #[inline]
    pub fn from_owners(shape: Shape<3>, first_z: usize, planes: &'a [P]) -> Result<Self> {
        let [depth, h, w] = shape.extents();
        let depth = usize::try_from(depth).map_err(|_| ImageError::Overflow)?;
        // Only a single plane needs to be locally addressable.
        let area = super::binary::packed_len(Shape::new([h, w])?)?;
        validate_planes(depth, area, first_z, planes)?;
        Ok(Self {
            shape,
            first_z,
            planes,
        })
    }

    /// Logical volume dimensions in pixels, including unavailable planes.
    pub fn shape(&self) -> Shape<3> {
        self.shape
    }

    /// Global Z coordinates of the available planes.
    pub fn range(&self) -> Range<usize> {
        self.first_z..self.first_z + self.planes.len()
    }

    pub(crate) fn require(&self, range: Range<usize>) -> Result<&'a [P]> {
        select(self.planes, self.first_z, range)
    }
}
