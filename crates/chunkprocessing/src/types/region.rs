//! Global sample coordinates are independent of addressable local storage.
use std::array::from_fn;

/// A validation or storage failure in a numerical operation.
///
/// Use `Result<T, ImageError>` to propagate failures with `?` across
/// image views, morphology, convolution and other numerical operations.
/// Match on the variant to decide how to recover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageError {
    /// Unsupported number of dimensions.
    Rank,
    /// An extent or count is outside its allowed range.
    Extent,
    /// A coordinate, count or allocation size is unrepresentable.
    Overflow,
    /// A requested coordinate or region is outside the domain.
    Bounds,
    /// Strides, ordering or shape violate the layout contract.
    Layout,
    /// A supplied slice has the wrong length.
    Buffer,
    /// An axis index is out of range.
    Axis,
    /// The input pieces do not form a valid window.
    Window,
    /// Input data needed for an output location is missing.
    Coverage,
    /// The kernel or numerical parameters are invalid.
    Kernel,
    /// The structuring element does not support the requested radius.
    Radius,
    /// Temporary storage is insufficient or could not be reserved.
    Workspace,
}

impl std::fmt::Display for ImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Rank => "unsupported number of image axes",
            Self::Extent => "image extent or count outside the allowed range",
            Self::Overflow => {
                "coordinate, element count or storage size exceeds the supported range"
            }
            Self::Bounds => "position or region outside the image",
            Self::Layout => "incompatible image layout or shape",
            Self::Buffer => "invalid buffer length",
            Self::Axis => "axis outside the supported range",
            Self::Window => "invalid input window",
            Self::Coverage => "input window does not cover the required region",
            Self::Kernel => "invalid kernel or numerical parameter",
            Self::Radius => "ball radius exceeds 32 pixels",
            Self::Workspace => "insufficient workspace",
        })
    }
}

impl std::error::Error for ImageError {}

pub(crate) type Result<T> = std::result::Result<T, ImageError>;

/// The lengths of one to four logical axes, X last.
///
/// Rust infers `D` from the length of the array passed to [Self::new].
/// A plane of shape `[height, width]` has type `Shape<2>`. A volume
/// of shape `[1, height, width]` has type `Shape<3>` and retains its Z axis.
/// The full pixel count only needs to fit in `usize` for resident storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape<const D: usize>([u64; D]);

impl<const D: usize> Shape<D> {
    /// Validate one to four positive extents in logical axis order.
    ///
    /// # Arguments
    ///
    /// * `extents` — Positive axis lengths in logical array order, last axis fastest.
    pub fn new(extents: [u64; D]) -> Result<Self> {
        if !(1..=4).contains(&D) {
            return Err(ImageError::Rank);
        }
        if extents.contains(&0) {
            return Err(ImageError::Extent);
        }
        Ok(Self(extents))
    }
    /// Return the length of each image axis in logical order.
    pub fn extents(self) -> [u64; D] {
        self.0
    }

    /// Local dimensions for an array whose complete element count fits in usize.
    pub(crate) fn local_extents(self) -> Result<[usize; D]> {
        self.elements()?;
        Ok(self.0.map(|n| n as usize))
    }

    /// Return the total number of elements in the shape by multiplying all axis lengths.
    /// For example, a volume of shape `[2, 3, 4]` contains 24 voxels.
    /// Return [ImageError::Overflow] if the count exceeds `usize::MAX`.
    pub fn elements(self) -> Result<usize> {
        self.0
            .into_iter()
            .try_fold(1usize, |n, d| n.checked_mul(usize::try_from(d).ok()?))
            .ok_or(ImageError::Overflow)
    }
}

/// A box in the global sample grid, closed at the origin and open at the end.
///
/// On every axis, a sample belongs to the region when
/// `origin[i] <= coordinate[i] < end[i]`. For example, a region starting at
/// X = 5 with width 3 contains X = 5, 6 and 7. A region starting at X = 8
/// can touch it without sharing a sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region<const D: usize> {
    pub(crate) start: [u64; D],
    pub(crate) end: [u64; D],
}
impl<const D: usize> Region<D> {
    /// Create a region from its inclusive origin and shape. The exclusive end
    /// is the origin plus the shape's extents. Return an error on overflow.
    ///
    /// # Arguments
    ///
    /// * `origin` — Inclusive lower coordinates in the global image.
    /// * `shape` — Logical dimensions of this region, X last.
    pub fn new(origin: [u64; D], shape: Shape<D>) -> Result<Self> {
        let extents = shape.extents();
        let mut end = origin;
        for i in 0..D {
            end[i] = origin[i]
                .checked_add(extents[i])
                .ok_or(ImageError::Overflow)?;
        }
        Ok(Self { start: origin, end })
    }
    /// Return the inclusive lower coordinate of the region on each axis.
    pub fn origin(self) -> [u64; D] {
        self.start
    }
    /// Return the exclusive upper coordinate of the region on each axis.
    pub fn end(self) -> [u64; D] {
        self.end
    }
    /// Return the shape of the region, measured in samples along each axis.
    pub fn shape(self) -> Shape<D> {
        Shape(from_fn(|i| self.end[i] - self.start[i]))
    }
    /// Return the region of shared samples, or `None` if there are none.
    /// If one region ends where the other begins on any axis, they share
    /// no samples, even if they overlap on every other axis.
    ///
    /// # Arguments
    ///
    /// * `other` — Second region in the same global coordinate system.
    pub fn intersection(self, other: Self) -> Option<Self> {
        let start = from_fn(|i| self.start[i].max(other.start[i]));
        let end = from_fn(|i| self.end[i].min(other.end[i]));
        (0..D)
            .all(|i| start[i] < end[i])
            .then_some(Self { start, end })
    }
    /// Extend both sides by the requested halo and clip to the physical domain.
    ///
    /// # Arguments
    ///
    /// * `halo` — Required lower and upper support along each axis.
    /// * `domain` — Full physical image shape, including parts outside the borrowed region.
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
    /// Specify lower and upper support independently for each axis.
    ///
    /// # Arguments
    ///
    /// * `before` — Number of preceding samples along each axis.
    /// * `after` — Number of following samples along each axis.
    pub fn new(before: [u64; D], after: [u64; D]) -> Self {
        Self { before, after }
    }
}

// Adapt spatial descriptors to existing ZYX loops. A missing axis has
// extent one, offset zero and no filter support. Never infer rank from depth.
#[inline]
pub(crate) fn spatial<T: Copy, const D: usize>(a: [T; D], z: T) -> Result<[T; 3]> {
    match *a.as_slice() {
        [y, x] => Ok([z, y, x]),
        [z, y, x] => Ok([z, y, x]),
        _ => Err(ImageError::Rank),
    }
}
impl<const D: usize> Shape<D> {
    #[inline]
    pub(crate) fn spatial(self) -> Result<Shape<3>> {
        Ok(Shape(spatial(self.0, 1)?))
    }
}
impl From<Shape<2>> for Shape<3> {
    fn from(Shape([y, x]): Shape<2>) -> Self {
        Shape([1, y, x])
    }
}

// Infallible builders accept only spatial arrays.
pub(crate) fn axes3<T: Copy, const D: usize>(a: [T; D], z: T) -> [T; 3] {
    const { assert!(D == 2 || D == 3, "use YX or ZYX axis parameters") };
    if D == 2 {
        [z, a[0], a[1]]
    } else {
        [a[0], a[1], a[2]]
    }
}

pub(crate) fn spatial_order<const D: usize>(axes: [usize; D]) -> Result<[usize; 3]> {
    match *axes.as_slice() {
        [a, b] if a < 2 && b < 2 => Ok([0, a + 1, b + 1]),
        [a, b, c] => Ok([a, b, c]),
        _ => Err(ImageError::Axis),
    }
}
