//! A validated, gap-free local rectangle of independently borrowed views.
use crate::region::Result;
use crate::{Halo, ImageError, Region, Shape, View};
use std::array::from_fn;

#[derive(Clone, Copy, Debug)]
enum Storage<'a, T, const D: usize> {
    Dense(View<'a, T, D>),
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
    /// Shape of the entire logical domain, including locations outside local coverage.
    pub fn shape(&self) -> Shape<D> {
        self.domain
    }
    /// Global region actually available through these borrows.
    pub fn region(&self) -> Region<D> {
        self.coverage
    }

    /// Borrow a dense slice covering the entire logical domain at origin zero.
    #[inline]
    pub fn whole(data: &'a [T], extents: [u64; D]) -> Result<Self> {
        let view = View::new(data, extents)?;
        Self::dense(view.shape(), view)
    }

    /// Borrow one view located inside a possibly larger logical domain.
    #[inline]
    pub fn dense(domain: Shape<D>, view: View<'a, T, D>) -> Result<Self> {
        let coverage = view.region();
        if (0..D).any(|i| coverage.end[i] > domain.extents()[i]) {
            return Err(ImageError::Bounds);
        }
        Ok(Self {
            domain,
            coverage,
            storage: Storage::Dense(view),
        })
    }

    /// Borrow consecutive views along one axis. Their other extents and origins must agree.
    pub fn slabs(domain: Shape<D>, axis: usize, views: &'a [View<'a, T, D>]) -> Result<Self> {
        if axis >= D {
            return Err(ImageError::Axis);
        }
        let first = *views.first().ok_or(ImageError::Window)?;
        if views.len() == 1 {
            return Self::dense(domain, first);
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
    pub fn grid(domain: Shape<D>, cell: [u64; D], views: &'a [View<'a, T, D>]) -> Result<Self> {
        Shape::new(cell)?;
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
            return Self::dense(domain, views[0]);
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

    /// A borrowed suffix of one owner's row. Never crosses an allocation.
    pub fn row(&self, p: [u64; D]) -> Option<&'a [T]> {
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

    // Operations call require once before entering their row loops.
    pub(crate) fn span(&self, p: [u64; D]) -> &'a [T] {
        self.view_at(p).row(p)
    }

    pub(crate) fn view_at(&self, p: [u64; D]) -> &View<'a, T, D> {
        match &self.storage {
            Storage::Dense(view) => view,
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

    /// Map equal-length runs at matching global coordinates. Validate
    /// the complete input before the first destination write.
    pub(crate) fn map_runs<U>(
        &self,
        mut dst: crate::ViewMut<U, D>,
        mut apply: impl FnMut(&[T], &mut [U]),
    ) -> Result<()> {
        let region = dst.region();
        self.require(region, [0; D])?;
        // CPU tuning (docs/CPU.md): traverse each owner once. A packed intersection is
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
            Storage::Dense(view) => visit(view, region),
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
            Storage::Dense(_) => true,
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
}

/// Radius one on selected axes. At this radius the reflected sample is
/// the edge itself, so ignoring its duplicate preserves the exact maximum.
///
/// # Errors
///
/// Returns [ImageError::Coverage] if the window omits required interior
/// neighbors. Physical edges are determined by [Window::shape].
///
/// # Examples
///
/// ```
/// use chunkprocessing::{maximum_windowed_into, ImageError, ViewMut, Window};
/// # fn main() -> Result<(), ImageError> {
/// let input = Window::whole(&[1u16, 2, 8, 3, 5, 1], [2, 3])?;
/// let mut dst = [0; 6];
/// maximum_windowed_into(input, [false, true], ViewMut::new(&mut dst, [2, 3])?)?;
/// assert_eq!(dst, [2, 8, 8, 5, 5, 5]);
/// # Ok(())
/// # }
/// ```
pub fn maximum_windowed_into<const D: usize, T: crate::OrderedSample>(
    src: Window<T, D>,
    axes: [bool; D],
    dst: crate::ViewMut<T, D>,
) -> Result<()> {
    extrema_output_windowed_into::<D, false, T, T>(src, axes, dst)
}

/// Radius-one minimum on selected axes with reflected physical boundaries.
pub fn minimum_windowed_into<const D: usize, T: crate::OrderedSample>(
    src: Window<T, D>,
    axes: [bool; D],
    dst: crate::ViewMut<T, D>,
) -> Result<()> {
    extrema_output_windowed_into::<D, true, T, T>(src, axes, dst)
}

/// Use lossless rank storage in the destination until the last reduction.
pub fn extrema_output_windowed_into<
    const D: usize,
    const MIN: bool,
    T: crate::OrderedSample,
    U: crate::RankStorage<T>,
>(
    src: Window<T, D>,
    axes: [bool; D],
    mut dst: crate::ViewMut<U, D>,
) -> Result<()> {
    let radius = axes.map(u64::from);
    let region = dst.region();
    src.require(region, radius)?;
    let shape = src.shape().extents();
    let x = D - 1;
    // Slabs and regular grids have identical X partitions on every row.
    let full_rows = region.start[x] == 0
        && region.end[x] == shape[x]
        && src.view_at(region.start).region().end[x] == shape[x];
    // CPU tuning (docs/CPU.md): a leading-axis slab owns every transverse row at a
    // given coordinate. Resolve its radius-one support once per plane.
    match &src.storage {
        Storage::Slabs { axis: 0, views, .. } if D >= 3 && full_rows => {
            let mut index = views.partition_point(|v| v.region().end[0] <= region.start[0]);
            for z in region.start[0]..region.end[0] {
                // Consecutive planes can cross at most one owner boundary.
                if z == views[index].region().end[0] {
                    index += 1;
                }
                let center = &views[index];
                let mut owners = [center; 3];
                // Coverage was checked above, so any required adjacent
                // owner exists. Other neighbors stay in the center slab.
                if axes[0] && z > 0 && z == center.region().start[0] {
                    owners[0] = &views[index - 1];
                }
                if axes[0] && z + 1 < shape[0] && z + 1 == center.region().end[0] {
                    owners[2] = &views[index + 1];
                }
                let mut plane = region;
                plane.start[0] = z;
                plane.end[0] = z + 1;
                extrema_rows::<D, MIN, _, _>(&src, plane, axes, &mut dst, true, |q| {
                    owners[(q[0] + 1 - z) as usize].row(q)
                });
            }
        }
        Storage::Dense(view) if full_rows => {
            extrema_rows::<D, MIN, _, _>(&src, region, axes, &mut dst, true, |q| view.row(q))
        }
        _ => extrema_rows::<D, MIN, _, _>(&src, region, axes, &mut dst, full_rows, |q| src.span(q)),
    }
    Ok(())
}

fn extrema_rows<
    'a,
    const D: usize,
    const MIN: bool,
    T: crate::OrderedSample + 'a,
    U: crate::RankStorage<T>,
>(
    src: &Window<'a, T, D>,
    region: Region<D>,
    axes: [bool; D],
    dst: &mut crate::ViewMut<U, D>,
    full_rows: bool,
    row: impl Fn([u64; D]) -> &'a [T],
) {
    let shape = src.shape().extents();
    let radius = axes.map(u64::from);
    let x = D - 1;
    let combine = |a: T, b: T| {
        if MIN {
            a.lower(b)
        } else {
            a.higher(b)
        }
    };
    for p in region.rows() {
        let out = dst.row_mut(p);
        let identity = if MIN { T::GREATEST } else { T::LEAST };
        let rows = Region {
            start: from_fn(|i| {
                if i == x {
                    p[i]
                } else {
                    p[i].saturating_sub(radius[i])
                }
            }),
            end: from_fn(|i| (p[i] + 1).saturating_add(radius[i]).min(shape[i])),
        };
        let mut left = identity;
        let mut right = identity;
        if full_rows {
            // CPU tuning (docs/CPU.md): grouping is independent of the X-last
            // reduction. Compare with one row per iteration on each target.
            // Combine three neighbors per destination load/store. Repeating
            // the last available row in a short group preserves the maximum.
            // The center is always present. Initialize from the first
            // group directly, without filling or loading a neutral row.
            let mut lines = rows.rows().map(&row);
            let a = lines.next().expect("nonempty output row support");
            let b = lines.next().unwrap_or(a);
            let c = lines.next().unwrap_or(b);
            for (((dst, &a), &b), &c) in out.iter_mut().zip(a).zip(b).zip(c) {
                *dst = U::save(combine(a, combine(b, c)));
            }
            while let Some(a) = lines.next() {
                let b = lines.next().unwrap_or(a);
                let c = lines.next().unwrap_or(b);
                for (((dst, &a), &b), &c) in out.iter_mut().zip(a).zip(b).zip(c) {
                    *dst = U::save(combine(combine(dst.load(), a), combine(b, c)));
                }
            }
        } else {
            out.fill(U::save(identity));
            for mut q in rows.rows() {
                // First reduce across the other axes, including the two X
                // neighbors outside a partial output. Never pad at a cell edge.
                src.visit_shifted(q, 0, out, |s, d| {
                    for (to, &v) in d.iter_mut().zip(s) {
                        *to = U::save(combine(to.load(), v))
                    }
                });
                if axes[x] && p[x] > 0 {
                    q[x] = p[x] - 1;
                    left = combine(left, src.span(q)[0]);
                }
                if axes[x] && region.end[x] < shape[x] {
                    q[x] = region.end[x];
                    right = combine(right, src.span(q)[0]);
                }
            }
        }
        if axes[x] {
            // CPU tuning (docs/CPU.md): this in-place loop vectorized on M1.
            // Carry the original left neighbor across vector tails and keep
            // the real halo on each side while overwriting the row.
            let last = out.len() - 1;
            for i in 0..last {
                let center = out[i].load();
                out[i] = U::finish(combine(combine(left, center), out[i + 1].load()));
                left = center;
            }
            out[last] = U::finish(combine(combine(left, out[last].load()), right));
        } else {
            for v in out {
                *v = U::finish(v.load());
            }
        }
    }
}

impl<'a, T: Copy> Window<'a, T, 3> {
    // CPU tuning: after require(), check each owner of full XY planes once.
    // A dense or singleton window needs just one check, regardless of depth.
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

/// Compare only the requested output region and write byte 0 or 1 for each sample.
pub fn threshold_windowed_into<const D: usize, T: Copy + PartialOrd>(
    src: Window<T, D>,
    level: T,
    comparison: crate::Comparison,
    dst: crate::ViewMut<u8, D>,
) -> Result<()> {
    src.map_runs(dst, |s, d| {
        crate::threshold::run(s, level, comparison, d).expect("equal run lengths");
    })
}
