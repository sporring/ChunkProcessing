//! A validated, gap-free local rectangle of independently borrowed views.
use crate::region::Result;
use crate::{Halo, ImageError, ImageView, Region, Shape};
use std::array::from_fn;

#[derive(Clone, Copy, Debug)]
enum Storage<'a, T, const D: usize> {
    Dense(ImageView<'a, T, D>),
    Slabs {
        axis: usize,
        views: &'a [ImageView<'a, T, D>],
    },
    Grid {
        cell: [u64; D],
        counts: [usize; D],
        views: &'a [ImageView<'a, T, D>],
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Window<'a, T, const D: usize> {
    domain: Shape<D>,
    coverage: Region<D>,
    storage: Storage<'a, T, D>,
}

impl<'a, T: Copy, const D: usize> Window<'a, T, D> {
    pub fn shape(&self) -> Shape<D> {
        self.domain
    }
    pub fn region(&self) -> Region<D> {
        self.coverage
    }

    pub fn whole(data: &'a [T], extents: [u64; D]) -> Result<Self> {
        Self::dense(Shape::new(extents)?, ImageView::new(data, extents)?)
    }

    pub fn dense(domain: Shape<D>, view: ImageView<'a, T, D>) -> Result<Self> {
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

    pub fn slabs(domain: Shape<D>, axis: usize, views: &'a [ImageView<'a, T, D>]) -> Result<Self> {
        if axis >= D {
            return Err(ImageError::Axis);
        }
        let first = *views.first().ok_or(ImageError::Window)?;
        if views.len() == 1 {
            return Self::dense(domain, first);
        }
        let mut coverage = first.region();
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
            coverage.end[axis] = r.end[axis];
        }
        if (0..D).any(|i| coverage.end[i] > domain.extents()[i]) {
            return Err(ImageError::Bounds);
        }
        Ok(Self {
            domain,
            coverage,
            storage: Storage::Slabs { axis, views },
        })
    }

    /// The first and last cells determine the local table's bounding rectangle.
    pub fn grid(
        domain: Shape<D>,
        cell: [u64; D],
        views: &'a [ImageView<'a, T, D>],
    ) -> Result<Self> {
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

    pub(crate) fn view_at(&self, p: [u64; D]) -> &ImageView<'a, T, D> {
        match &self.storage {
            Storage::Dense(view) => view,
            Storage::Slabs { axis, views } => {
                let idx = views.partition_point(|v| v.region().end[*axis] <= p[*axis]);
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
pub fn maximum_into<const D: usize>(
    src: Window<u16, D>,
    axes: [bool; D],
    mut dst: crate::ImageViewMut<u16, D>,
) -> Result<()> {
    let radius = axes.map(u64::from);
    let region = dst.region();
    src.require(region, radius)?;
    let shape = src.shape().extents();
    let x = D - 1;
    let rx = radius[x] as i128;
    for p in region.rows() {
        let out = dst.row_mut(p);
        out.fill(0);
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
        for q in rows.rows() {
            // Resolve a full row only once and combine all three X samples
            // while the same output vector is in registers.
            if axes[x] && out.len() >= 2 && out.len() as u64 == shape[x] {
                let line = src.span(q);
                if line.len() == out.len() {
                    let last = line.len() - 1;
                    out[0] = out[0].max(line[0]).max(line[1]);
                    for (dst, triple) in out[1..last].iter_mut().zip(line.windows(3)) {
                        *dst = (*dst).max(triple[0]).max(triple[1]).max(triple[2]);
                    }
                    out[last] = out[last].max(line[last - 1]).max(line[last]);
                    continue;
                }
            }
            for dx in -rx..=rx {
                src.visit_shifted(q, dx, out, |s, d| {
                    for (to, &v) in d.iter_mut().zip(s) {
                        *to = (*to).max(v)
                    }
                });
            }
        }
    }
    Ok(())
}

pub fn threshold_window_into<const D: usize>(
    src: Window<u16, D>,
    level: u16,
    comparison: crate::Comparison,
    mut dst: crate::ImageViewMut<u8, D>,
) -> Result<()> {
    src.require(dst.region(), [0; D])?;
    for p in dst.region().rows() {
        src.visit_shifted(p, 0, dst.row_mut(p), |s, d| {
            crate::threshold_into(s, level, comparison, d).expect("equal row lengths");
        });
    }
    Ok(())
}
