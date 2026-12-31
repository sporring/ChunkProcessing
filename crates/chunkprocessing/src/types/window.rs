//! A validated, gap-free local rectangle of independently borrowed views.
use crate::region::Result;
use crate::{Halo, ImageError, Region, Shape, View};

#[derive(Clone, Copy, Debug)]
enum Storage<'a, T, const D: usize> {
    Singleton(View<'a, T, D>),
    Slabs {
        axis: usize,
        // Zero marks unequal slab lengths. Valid slabs are nonempty.
        step: u64,
        views: &'a [View<'a, T, D>],
    },
    Grid {
        cell: [u64; D],
        counts: [usize; D],
        views: &'a [View<'a, T, D>],
    },
}

/// Borrowed rectangular coverage within a logical domain. A kernel may read across adjacent owners.
#[derive(Clone, Copy, Debug)]
pub struct Window<'a, T, const D: usize> {
    domain: Shape<D>,
    coverage: Region<D>,
    storage: Storage<'a, T, D>,
}

impl<'a, T: Copy, const D: usize> Window<'a, T, D> {
    /// Return the shape of the full image, including locations outside this window.
    pub fn shape(&self) -> Shape<D> {
        self.domain
    }
    /// Return the global region covered by the borrowed input buffers.
    pub fn region(&self) -> Region<D> {
        self.coverage
    }

    /// Borrow an entire contiguous image or volume as a single window,
    /// without copying its samples. The window covers the full logical
    /// domain and starts at the origin.
    ///
    /// # Arguments
    ///
    /// * `data` — Backing storage in logical order.
    /// * `shape` — Full image dimensions in pixels, X last.
    #[inline]
    pub fn whole(data: &'a [T], shape: Shape<D>) -> Result<Self> {
        Self::singleton(shape, View::new(data, shape)?)
    }

    /// Borrow exactly one view as a window, without copying its samples.
    ///
    /// The view can be contiguous or strided. It may cover the entire image
    /// or a subregion at a global offset. Use [Self::whole] when a contiguous
    /// buffer covers the full domain at the origin.
    ///
    /// # Arguments
    ///
    /// * `domain` — Full physical image shape, including parts outside the borrowed region.
    /// * `view` — One borrowed view whose global region lies inside the domain.
    #[inline]
    pub fn singleton(domain: Shape<D>, view: View<'a, T, D>) -> Result<Self> {
        let coverage = view.region();
        if (0..D).any(|i| coverage.end[i] > domain.extents()[i]) {
            return Err(ImageError::Bounds);
        }
        Ok(Self {
            domain,
            coverage,
            storage: Storage::Singleton(view),
        })
    }

    /// Borrow consecutive views along one axis. Their other extents and origins must agree.
    /// A one-view list uses the same representation as [Self::singleton].
    ///
    /// # Arguments
    ///
    /// * `domain` — Full physical image shape, including parts outside the borrowed region.
    /// * `axis` — Zero-based partition axis in array order.
    /// * `views` — Views in increasing coordinate order. Gaps and overlaps are rejected.
    pub fn slabs(domain: Shape<D>, axis: usize, views: &'a [View<'a, T, D>]) -> Result<Self> {
        if axis >= D {
            return Err(ImageError::Axis);
        }
        let first = *views.first().ok_or(ImageError::Window)?;
        if views.len() == 1 {
            return Self::singleton(domain, first);
        }
        let mut coverage = first.region();
        let mut step = coverage.end[axis] - coverage.start[axis];
        for v in &views[1..] {
            let r = v.region();
            for i in 0..D {
                if i == axis {
                    if r.start[i] != coverage.end[i] {
                        return Err(ImageError::Window);
                    }
                } else if r.start[i] != coverage.start[i] || r.end[i] != coverage.end[i] {
                    return Err(ImageError::Window);
                }
            }
            if r.end[axis] - r.start[axis] != step {
                step = 0;
            }
            coverage.end[axis] = r.end[axis];
        }
        if (0..D).any(|i| coverage.end[i] > domain.extents()[i]) {
            return Err(ImageError::Bounds);
        }
        Ok(Self {
            domain,
            coverage,
            storage: Storage::Slabs { axis, step, views },
        })
    }

    /// Borrow a regular grid in row-major order with X cells varying fastest.
    /// The first and last cells determine the local table's bounding rectangle.
    /// A valid one-cell grid uses the same representation as [Self::singleton].
    ///
    /// # Arguments
    ///
    /// * `domain` — Full physical image shape, including parts outside the borrowed region.
    /// * `cell` — Nominal grid cell dimensions. Edge cells may be clipped.
    /// * `views` — One view per local cell, ordered with X varying fastest.
    pub fn grid(domain: Shape<D>, cell: Shape<D>, views: &'a [View<'a, T, D>]) -> Result<Self> {
        let cell = cell.extents();
        let start = views.first().ok_or(ImageError::Window)?.region().start;
        let end = views.last().unwrap().region().end;
        let mut counts = [0; D];
        let mut total = 1usize;
        for i in 0..D {
            if start[i] >= end[i] || start[i] % cell[i] != 0 || end[i] > domain.extents()[i] {
                return Err(ImageError::Window);
            }
            let n = (end[i] - start[i]).div_ceil(cell[i]);
            counts[i] = usize::try_from(n).map_err(|_| ImageError::Overflow)?;
            total = total.checked_mul(counts[i]).ok_or(ImageError::Overflow)?;
        }
        if total != views.len() {
            return Err(ImageError::Window);
        }
        for (mut slot, view) in views.iter().enumerate() {
            let r = view.region();
            for i in (0..D).rev() {
                // counts ensures this origin is strictly below end.
                let origin = start[i] + (slot % counts[i]) as u64 * cell[i];
                let limit = origin.saturating_add(cell[i]).min(domain.extents()[i]);
                if r.start[i] != origin || r.end[i] != limit {
                    return Err(ImageError::Window);
                }
                slot /= counts[i];
            }
        }
        if total == 1 {
            return Self::singleton(domain, views[0]);
        }
        Ok(Self {
            domain,
            coverage: Region { start, end },
            storage: Storage::Grid {
                cell,
                counts,
                views,
            },
        })
    }

    /// Borrow consecutive samples along X, starting at the given global coordinate.
    ///
    /// The first sample is the value at `p`. The slice ends at the right edge
    /// of the view containing `p`, even when the logical row continues in
    /// another view. To continue, advance X by the returned length and call
    /// again. Returns `None` outside the window's [coverage](Self::region).
    ///
    /// # Arguments
    ///
    /// * `p` — Global coordinates in array order, such as `[z, y, x]` for a volume.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{Shape, View, Window};
    /// let parts = [
    ///     View::new(&[10, 20, 30], Shape::new([1, 3])?)?,
    ///     View::new(&[40, 50], Shape::new([1, 2])?)?.at([0, 3])?,
    /// ];
    /// let window = Window::slabs(Shape::new([1, 5])?, 1, &parts)?;
    /// assert_eq!(window.row_from([0, 1]), Some(&[20, 30][..])); // true
    /// assert_eq!(window.row_from([0, 3]), Some(&[40, 50][..])); // true
    /// assert_eq!(window.row_from([0, 5]), None); // true
    /// # Ok(())
    /// # }
    /// ```
    pub fn row_from(&self, p: [u64; D]) -> Option<&'a [T]> {
        (0..D)
            .all(|i| self.coverage.start[i] <= p[i] && p[i] < self.coverage.end[i])
            .then(|| self.span(p))
    }

    pub(crate) fn require(&self, output: Region<D>, radius: [u64; D]) -> Result<Region<D>> {
        let need = output.expand(Halo::new(radius, radius), self.domain)?;
        if need.intersection(self.coverage) != Some(need) {
            return Err(ImageError::Coverage);
        }
        Ok(need)
    }

    // Rectangular coverage can reach both physical ends only by spanning
    // the whole wrapped axis. Check it before any owner lookup or write.
    pub(crate) fn require_boundary<B: Copy>(
        &self,
        output: Region<D>,
        mut radius: [u64; D],
        boundary: crate::Boundary<B>,
    ) -> Result<Region<D>> {
        if matches!(boundary, crate::Boundary::Periodic) {
            for (axis, r) in radius.iter_mut().enumerate() {
                let n = self.domain.extents()[axis];
                if output.end[axis] > n {
                    return Err(ImageError::Bounds);
                }
                if boundary.wraps(output.start[axis], output.end[axis], *r, n) {
                    *r = n;
                }
            }
        }
        self.require(output, radius)
    }

    // Operations call require once before entering their row loops.
    pub(crate) fn span(&self, p: [u64; D]) -> &'a [T] {
        self.view_at(p).row(p)
    }

    pub(crate) fn view_at(&self, p: [u64; D]) -> &View<'a, T, D> {
        match &self.storage {
            Storage::Singleton(view) => view,
            Storage::Slabs { axis, step, views } => {
                // CPU tuning: equal slabs permit direct indexing, including
                // for a local list whose first coordinate is nonzero.
                let idx = if *step == 0 {
                    views.partition_point(|v| v.region().end[*axis] <= p[*axis])
                } else {
                    ((p[*axis] - self.coverage.start[*axis]) / step) as usize
                };
                &views[idx]
            }
            Storage::Grid {
                cell,
                counts,
                views,
            } => {
                let mut slot = 0;
                for i in 0..D {
                    slot = slot * counts[i] + ((p[i] - self.coverage.start[i]) / cell[i]) as usize;
                }
                &views[slot]
            }
        }
    }

    /// Compare samples in the destination region with a scalar threshold.
    ///
    /// Read directly from the borrowed views. The destination may be strided
    /// and may span several input views. Missing coverage fails before writing.
    ///
    /// # Arguments
    ///
    /// * `level` — Threshold in the source sample type.
    /// * `comparison` — Compare each source sample with `level`.
    /// * `dst` — Byte view whose global region selects the output. Passing
    ///   samples write 1 and all others write 0.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{Comparison, Shape, ViewMut, Window};
    /// let input = Window::whole(&[4u16, 5, 6, 7], Shape::new([4])?)?;
    /// let mut mask = [0; 2];
    /// let dst = ViewMut::new(&mut mask, Shape::new([2])?)?.at([1])?;
    /// input.compare_into(5, Comparison::Greater, dst)?;
    /// assert_eq!(mask, [0, 1]); // true
    /// # Ok(())
    /// # }
    /// ```
    pub fn compare_into(
        self,
        level: T,
        comparison: crate::Comparison,
        dst: crate::ViewMut<u8, D>,
    ) -> Result<()>
    where
        T: PartialOrd,
    {
        self.map_runs(dst, |s, d| {
            super::threshold::run(s, level, comparison, d).expect("equal run lengths");
        })
    }

    /// Map equal-length runs at matching global coordinates. Validate
    /// the complete input before the first destination write.
    pub(crate) fn map_runs<U>(
        &self,
        mut dst: crate::ViewMut<U, D>,
        mut apply: impl FnMut(&[T], &mut [U]),
    ) -> Result<()> {
        let region = dst.region();
        self.require(region, [0; D])?;
        // CPU tuning (notes/CPU.md): traverse each owner once. A packed intersection is
        // one run, even if it covers several planes.
        let mut visit = |v: &View<T, D>, part: Region<D>| {
            if let (Some(input), Some(out)) = (v.packed(part), dst.packed_mut(part)) {
                apply(input, out);
                return;
            }
            let width = (part.end[D - 1] - part.start[D - 1]) as usize;
            for p in part.rows() {
                apply(&v.row(p)[..width], &mut dst.row_mut(p)[..width]);
            }
        };
        match &self.storage {
            Storage::Singleton(view) => visit(view, region),
            Storage::Slabs { axis, views, .. } => {
                let first = views.partition_point(|v| v.region().end[*axis] <= region.start[*axis]);
                for v in &views[first..] {
                    let Some(part) = region.intersection(v.region()) else {
                        break;
                    };
                    visit(v, part);
                }
            }
            Storage::Grid { .. } => {
                for p in region.rows() {
                    self.visit_shifted(p, 0, dst.row_mut(p), &mut apply);
                }
            }
        }
        Ok(())
    }

    /// Every reachable X row lies in one owner, possibly at a nonzero origin.
    pub(crate) fn whole_rows(&self) -> bool {
        match &self.storage {
            Storage::Singleton(_) => true,
            Storage::Slabs { axis, .. } => *axis != D - 1,
            Storage::Grid { counts, .. } => counts[D - 1] == 1,
        }
    }

    /// Match a shifted source row to a destination row, clipping the physical
    /// exterior. The callback sees only equal-length contiguous slices.
    pub(crate) fn visit_shifted<U>(
        &self,
        mut p: [u64; D],
        shift: i128,
        dst: &mut [U],
        mut apply: impl FnMut(&[T], &mut [U]),
    ) {
        let x = D - 1;
        let start = i128::from(p[x]) + shift;
        let lo = (-start).max(0).min(dst.len() as i128) as usize;
        let hi =
            (i128::from(self.domain.extents()[x]) - start).clamp(0, dst.len() as i128) as usize;
        let mut offset = lo;
        while offset < hi {
            p[x] = (start + offset as i128) as u64;
            let src = self.span(p);
            let n = src.len().min(hi - offset);
            apply(&src[..n], &mut dst[offset..offset + n]);
            offset += n;
        }
    }

    #[inline]
    pub(crate) fn leading_slabs(&self) -> Option<&'a [View<'a, T, D>]> {
        match &self.storage {
            Storage::Slabs { axis: 0, views, .. } => Some(views),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn singleton_view(&self) -> Option<&View<'a, T, D>> {
        match &self.storage {
            Storage::Singleton(view) => Some(view),
            _ => None,
        }
    }
}

impl<'a, T: Copy> Window<'a, T, 3> {
    // CPU tuning: after require(), check each owner of full XY planes once.
    // A singleton window needs just one check, regardless of depth.
    // Pitched Z is fine. Split or padded rows need the general row kernel.
    pub(crate) fn full_planes(&self, support: Region<3>) -> Option<impl Fn(u64) -> &'a [T] + '_> {
        let shape = self.domain.extents();
        let mut z = support.start[0];
        while z < support.end[0] {
            let view = self.view_at([z, 0, 0]);
            if !view.has_full_planes(shape) {
                return None;
            }
            z = view.region().end[0];
        }
        Some(move |z| self.view_at([z, 0, 0]).plane(z, shape))
    }
}
