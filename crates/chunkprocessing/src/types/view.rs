//! A typed slice is the entire borrow. Layout bounds the reachable samples.
use crate::region::Result;
use crate::{ImageError, Region, Shape, Window};

#[derive(Clone, Copy, Debug)]
struct Layout<const D: usize> {
    region: Region<D>,
    strides: [usize; D],
}

impl<const D: usize> Layout<D> {
    #[inline]
    fn new(shape: Shape<D>, strides: Option<[usize; D]>, len: usize) -> Result<Self> {
        let region = Region::new([0; D], shape)?;
        let extents = shape.extents();
        let mut pitch = [0; D];
        let mut span = 1usize;
        for i in (0..D).rev() {
            let stride = strides.map_or(span, |s| s[i]);
            if stride < span || (i == D - 1 && stride != 1) {
                return Err(ImageError::Layout);
            }
            let steps = usize::try_from(extents[i] - 1).map_err(|_| ImageError::Overflow)?;
            span = steps
                .checked_mul(stride)
                .and_then(|v| span.checked_add(v))
                .ok_or(ImageError::Overflow)?;
            pitch[i] = stride;
        }
        if span > len {
            return Err(ImageError::Buffer);
        }
        Ok(Self {
            region,
            strides: pitch,
        })
    }

    #[inline]
    fn spatial(self) -> Result<Layout<3>> {
        use crate::region::spatial;
        let region = Region {
            start: spatial(self.region.start, 0)?,
            end: spatial(self.region.end, 1)?,
        };
        // An oversized loan must still take the dense path. Use the actual
        // plane span for the unused Z stride, independent of pool capacity.
        let stride = if D == 2 {
            (self.region.shape().extents()[0] as usize - 1) * self.strides[0]
                + self.region.shape().extents()[1] as usize
        } else {
            0
        };
        Ok(Layout {
            region,
            strides: spatial(self.strides, stride)?,
        })
    }

    // A validated subregion is packed if its first and last elements
    // span exactly its sample count. Strides are positive and disjoint.
    fn packed_range(self, region: Region<D>) -> Option<std::ops::Range<usize>> {
        debug_assert_eq!(self.region.intersection(region), Some(region));
        let start = self.range(region.start).start;
        let end = self.range(region.end.map(|n| n - 1)).start + 1;
        (end - start == region.shape().elements().ok()?).then_some(start..end)
    }

    // Only called with a point inside the validated region.
    fn range(self, point: [u64; D]) -> std::ops::Range<usize> {
        let offset: usize = (0..D)
            .map(|i| (point[i] - self.region.start[i]) as usize * self.strides[i])
            .sum();
        offset..offset + (self.region.end[D - 1] - point[D - 1]) as usize
    }
}

/// Borrow a 1D–4D image for reading, with optional gaps between rows, planes or volumes.
#[derive(Clone, Copy, Debug)]
pub struct View<'a, T, const D: usize> {
    data: &'a [T],
    layout: Layout<D>,
}

/// Borrow a 1D–4D image for writing. Writes skip padding and unused capacity.
#[derive(Debug)]
pub struct ViewMut<'a, T, const D: usize> {
    data: &'a mut [T],
    layout: Layout<D>,
}

macro_rules! constructors {
    ($slice:ty) => {
        /// Borrow a dense array at the origin. Extra capacity beyond the logical extents is ignored.
        ///
        /// # Arguments
        ///
        /// * `data` — Contiguous samples in row-major order. Supply at least the product of the
        ///   extents. Unused trailing capacity is allowed.
        /// * `shape` — Logical dimensions in pixels, X last. Exclude padding and unused capacity.
        #[inline]
        pub fn new(data: $slice, shape: Shape<D>) -> Result<Self> {
            Ok(Self {
                layout: Layout::new(shape, None, data.len())?,
                data,
            })
        }
        /// Borrow an image with an explicit stride for each axis.
        ///
        /// A stride counts how many elements to advance in the buffer when
        /// one coordinate increases by one. For a ZYX volume with strides
        /// `[12, 5, 1]`, the sample at `[z, y, x]` is at `12*z + 5*y + x`.
        /// The same rule applies in 1D–4D. Use [Self::new] for dense storage.
        ///
        /// # Arguments
        ///
        /// * `data` — One slice from the first sample through at least the last
        ///   sample, including any gaps. Use a subslice to change the starting offset.
        /// * `shape` — Logical dimensions in pixels, X last. Exclude padding and unused capacity.
        /// * `strides` — Steps in elements, in the same axis order as `shape`.
        ///   X must have stride 1. Each outer stride must span all the inner
        ///   axes, including gaps between their samples.
        ///
        /// ```
        /// # fn main() -> Result<(), chunkprocessing::ImageError> {
        /// use chunkprocessing::{Comparison, Shape, View, ViewMut};
        /// let shape = Shape::new([2, 2, 3])?;
        /// let mut data = [0u16; 20];
        /// data[12] = 7; // First sample of the second plane.
        /// let src = View::strided(&data, shape, [12, 5, 1])?;
        /// let mut mask = [99; 20];
        /// let dst = ViewMut::strided(&mut mask, shape, [12, 5, 1])?;
        /// src.compare_into(5, Comparison::Greater, dst)?;
        /// // Row and its padding.
        /// assert_eq!(&mask[12..17], &[1, 0, 0, 99, 99]); // true
        /// // Gap between planes.
        /// assert_eq!(&mask[8..12], &[99; 4]); // true
        /// # Ok(())
        /// # }
        /// ```
        pub fn strided(data: $slice, shape: Shape<D>, strides: [usize; D]) -> Result<Self> {
            Ok(Self {
                layout: Layout::new(shape, Some(strides), data.len())?,
                data,
            })
        }
        /// Relocate in the logical domain without moving the data pointer.
        ///
        /// # Arguments
        ///
        /// * `origin` — Inclusive lower coordinates in the global image.
        pub fn at(mut self, origin: [u64; D]) -> Result<Self> {
            self.layout.region = Region::new(origin, self.shape())?;
            Ok(self)
        }
        /// Return the image dimensions covered by this view, excluding padding and unused
        /// capacity.
        pub fn shape(&self) -> crate::Shape<D> {
            self.region().shape()
        }
        /// Return the global region covered by this view.
        pub fn region(&self) -> Region<D> {
            self.layout.region
        }
    };
}
impl<'a, T, const D: usize> View<'a, T, D> {
    #[inline]
    pub(crate) fn spatial(self) -> Result<View<'a, T, 3>> {
        let layout = self.layout.spatial()?;
        Ok(View {
            layout,
            data: self.data,
        })
    }

    constructors!(&'a [T]);
    /// Return only the active extent of a complete contiguous image.
    pub(crate) fn into_packed(self) -> Result<&'a [T]> {
        if self.region().origin() != [0; D] {
            return Err(ImageError::Bounds);
        }
        self.packed(self.region()).ok_or(ImageError::Layout)
    }
    pub(crate) fn packed_for(self, shape: Shape<D>) -> Result<&'a [T]> {
        if self.shape() != shape {
            return Err(ImageError::Layout);
        }
        self.into_packed()
    }
    pub(crate) fn packed(&self, region: Region<D>) -> Option<&'a [T]> {
        Some(&self.data[self.layout.packed_range(region)?])
    }
    pub(crate) fn row(&self, p: [u64; D]) -> &'a [T] {
        &self.data[self.layout.range(p)]
    }
}
impl<'a, T, const D: usize> ViewMut<'a, T, D> {
    #[inline]
    pub(crate) fn spatial(self) -> Result<ViewMut<'a, T, 3>> {
        let layout = self.layout.spatial()?;
        Ok(ViewMut {
            layout,
            data: self.data,
        })
    }

    constructors!(&'a mut [T]);
    /// Consume the exclusive borrow so the returned span cannot include pool tails.
    pub(crate) fn into_packed(self) -> Result<&'a mut [T]> {
        if self.region().origin() != [0; D] {
            return Err(ImageError::Bounds);
        }
        let range = self
            .layout
            .packed_range(self.region())
            .ok_or(ImageError::Layout)?;
        Ok(&mut self.data[range])
    }
    // Check an automatic call before reserving scratch, keeping the view for the kernel.
    pub(crate) fn check_packed(&self, shape: Shape<D>) -> Result<()> {
        if self.shape() != shape {
            return Err(ImageError::Layout);
        }
        if self.region().origin() != [0; D] {
            return Err(ImageError::Bounds);
        }
        self.layout
            .packed_range(self.region())
            .ok_or(ImageError::Layout)?;
        Ok(())
    }
    pub(crate) fn packed_for(self, shape: crate::Shape<D>) -> Result<&'a mut [T]> {
        if self.shape() != shape {
            return Err(ImageError::Layout);
        }
        self.into_packed()
    }
    pub(crate) fn packed_mut(&mut self, region: Region<D>) -> Option<&mut [T]> {
        Some(&mut self.data[self.layout.packed_range(region)?])
    }
    pub(crate) fn row_mut(&mut self, p: [u64; D]) -> &mut [T] {
        &mut self.data[self.layout.range(p)]
    }
}

impl Layout<3> {
    fn dense_len(self) -> Option<usize> {
        let [d, h, w] = self.region.shape().extents().map(|n| n as usize);
        (self.strides == [h * w, w, 1]).then_some(d * h * w)
    }
}

impl<'a, T> View<'a, T, 3> {
    pub(crate) fn dense_data(&self) -> Option<&'a [T]> {
        Some(&self.data[..self.layout.dense_len()?])
    }

    pub(crate) fn has_full_planes(&self, shape: [u64; 3]) -> bool {
        self.region().end()[1..] == shape[1..] && self.layout.strides[1] as u64 == shape[2]
    }

    // Window::full_planes has checked each owner before the first write.
    pub(crate) fn plane(&self, z: u64, shape: [u64; 3]) -> &'a [T] {
        debug_assert!(self.has_full_planes(shape));
        let offset = self.layout.range([z, 0, 0]).start;
        &self.data[offset..offset + shape[1] as usize * shape[2] as usize]
    }
}

impl<T> ViewMut<'_, T, 3> {
    pub(crate) fn dense_data_mut(&mut self) -> Option<&mut [T]> {
        Some(&mut self.data[..self.layout.dense_len()?])
    }
}

// Complete views must start at the global origin. Only shape-preserving
// operations additionally require equal extents.
#[inline]
pub(crate) fn whole<'a, T: Copy, U, const D: usize>(
    src: View<'a, T, D>,
    dst: &ViewMut<U, D>,
) -> Result<Window<'a, T, D>> {
    if dst.region().origin() != [0; D] {
        return Err(ImageError::Bounds);
    }
    Window::singleton(src.shape(), src)
}

#[inline]
pub(crate) fn matching<'a, T: Copy, U, const D: usize>(
    src: View<'a, T, D>,
    dst: &ViewMut<U, D>,
) -> Result<Window<'a, T, D>> {
    let window = whole(src, dst)?;
    if src.shape() != dst.shape() {
        return Err(ImageError::Layout);
    }
    Ok(window)
}
