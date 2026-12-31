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
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{PlaneWindow, Shape};
/// let planes: [&[u16]; 2] = [&[7, 9], &[3, 5]];
/// let src = PlaneWindow::new(Shape::new([100, 1, 2])?, 40, &planes)?;
/// assert_eq!(src.range(), 40..42); // true
/// assert_eq!(src.plane(41), Some(planes[1])); // true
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
    /// Borrow consecutive XY planes starting at global `first_z`.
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

    /// Return the depth, height and width of the full volume, including planes outside this
    /// window.
    pub fn shape(&self) -> Shape<3> {
        self.shape
    }

    // Construction checked each axis. The full volume need not fit in memory.
    pub(crate) fn plane_extents(&self) -> [usize; 3] {
        self.shape.extents().map(|n| n as usize)
    }

    /// Return the half-open range of global Z indices covered by the borrowed planes.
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

/// Borrow consecutive binary XY planes without copying or changing their storage.
///
/// Use [Self::bytes] for canonical 0/1 bytes or [Self::packed] for one bit per
/// pixel. The logical shape is always in pixels. Both support the same
/// [ball passes](crate::BallPass) with a matching [destination](crate::BinaryViewMut).
/// Reuse the window for every output whose required planes are available.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{Ball, BinaryPlaneWindow, BinaryViewMut, Shape};
/// let shape = Shape::new([100, 1, 65])?;
/// let planes: [&[u64]; 2] = [&[1, 0], &[0, 1]];
/// let src = BinaryPlaneWindow::packed(shape, 40, &planes)?;
/// let mut mask = [0u64; 2];
/// let dst = BinaryViewMut::packed(&mut mask, Shape::new([1, 65])?)?;
/// let z_pass = Ball::new(1)?.approximate().decompose().nth(2).ok_or(chunkprocessing::ImageError::Kernel)?;
/// z_pass.dilate(src, 40, dst)?;
/// assert_eq!(mask, [1, 1]); // true
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct BinaryPlaneWindow<'a, B = &'a [u8], P = &'a [u64]> {
    shape: Shape<3>,
    first_z: usize,
    planes: BinaryPlanes<'a, B, P>,
}

#[derive(Debug)]
pub(crate) enum BinaryPlanes<'a, B, P> {
    Bytes(&'a [B]),
    Packed(&'a [P]),
}

// Copy only the borrowed table, including for non-Copy owners.
impl<B, P> Copy for BinaryPlanes<'_, B, P> {}
impl<B, P> Clone for BinaryPlanes<'_, B, P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<B, P> Copy for BinaryPlaneWindow<'_, B, P> {}
impl<B, P> Clone for BinaryPlaneWindow<'_, B, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a> BinaryPlaneWindow<'a> {
    /// Borrow full XY planes of canonical 0/1 bytes. Values are not rescanned.
    ///
    /// # Arguments
    ///
    /// * `shape` — Full ZYX volume dimensions in pixels.
    /// * `first_z` — Global Z of the first borrowed plane.
    /// * `planes` — One byte per pixel in increasing plane order.
    #[inline]
    pub fn bytes(shape: Shape<3>, first_z: usize, planes: &'a [&'a [u8]]) -> Result<Self> {
        Self::from_byte_owners(shape, first_z, planes)
    }

    /// Borrow packed XY planes. A pass checks unused high bits only in its support.
    ///
    /// # Arguments
    ///
    /// * `shape` — Full ZYX volume dimensions in pixels.
    /// * `first_z` — Global Z of the first borrowed plane.
    /// * `planes` — Complete planes in increasing Z order. Each row uses
    ///   `ceil(width / 64)` values of type `u64`, low bit first.
    #[inline]
    pub fn packed(shape: Shape<3>, first_z: usize, planes: &'a [&'a [u64]]) -> Result<Self> {
        Self::from_packed_owners(shape, first_z, planes)
    }

    /// Borrow canonical byte masks directly from an existing owner table.
    ///
    /// # Arguments
    ///
    /// * `shape` — Full ZYX volume dimensions in pixels.
    /// * `first_z` — Global Z of the first borrowed plane.
    /// * `planes` — Ordered owners exposing stable slices of 0/1 bytes.
    #[inline]
    pub fn from_byte_owners<B: AsRef<[u8]>>(
        shape: Shape<3>,
        first_z: usize,
        planes: &'a [B],
    ) -> Result<BinaryPlaneWindow<'a, B>> {
        PlaneWindow::<u8, B>::from_owners(shape, first_z, planes)?;
        Ok(BinaryPlaneWindow {
            shape,
            first_z,
            planes: BinaryPlanes::Bytes(planes),
        })
    }

    /// Borrow packed masks directly from an existing owner table.
    ///
    /// # Arguments
    ///
    /// * `shape` — Full ZYX volume dimensions in pixels.
    /// * `first_z` — Global Z of the first borrowed plane.
    /// * `planes` — Ordered owners exposing stable packed slices as in [Self::packed].
    #[inline]
    pub fn from_packed_owners<P: AsRef<[u64]>>(
        shape: Shape<3>,
        first_z: usize,
        planes: &'a [P],
    ) -> Result<BinaryPlaneWindow<'a, &'a [u8], P>> {
        let [depth, h, w] = shape.extents();
        let depth = usize::try_from(depth).map_err(|_| ImageError::Overflow)?;
        let area = super::binary::packed_len(Shape::new([h, w])?)?;
        validate_planes(depth, area, first_z, planes)?;
        Ok(BinaryPlaneWindow {
            shape,
            first_z,
            planes: BinaryPlanes::Packed(planes),
        })
    }
}

impl<'a, B, P> BinaryPlaneWindow<'a, B, P> {
    /// Return the full mask dimensions in pixels, including planes outside this window.
    pub fn shape(&self) -> Shape<3> {
        self.shape
    }

    /// Return the half-open range of global Z indices covered by the borrowed planes.
    pub fn range(&self) -> Range<usize> {
        let n = match self.planes {
            BinaryPlanes::Bytes(p) => p.len(),
            BinaryPlanes::Packed(p) => p.len(),
        };
        self.first_z..self.first_z + n
    }

    #[inline]
    pub(crate) fn require(&self, range: Range<usize>) -> Result<BinaryPlanes<'a, B, P>> {
        match self.planes {
            BinaryPlanes::Bytes(p) => select(p, self.first_z, range).map(BinaryPlanes::Bytes),
            BinaryPlanes::Packed(p) => select(p, self.first_z, range).map(BinaryPlanes::Packed),
        }
    }
}
