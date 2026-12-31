use super::draw::{cells, Primitive};
use crate::{region::Result, Curve, Point3, SurfaceMesh};

/// Planes touched by a batch before clipping to a particular destination.
/// Bounds include possible negative indices and are both zero for an empty batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZSpan {
    /// Lowest touched plane, inclusive.
    pub first_plane: i64,
    /// One beyond the highest touched plane, including faces that span many layers.
    pub end_plane: i64,
    /// Whether the first touched planes are nondecreasing. End planes may be unordered.
    pub is_sorted: bool,
}

/// Check or prepare XYZ geometry for a forward sweep through output planes.
/// Untransformed detector batches from layer Z can go directly to planes Z
/// and Z+1 with [super::Draw]. Neither drawing nor detection requires sorting.
pub trait ZOrder {
    /// Inspect a primitive slice, curve or mesh in one pass without mutation.
    /// Use the bounds to skip disjoint output slabs or retire a completed batch.
    fn z_order(&self) -> Result<ZSpan>;

    /// Order complete records by first touched plane without allocating.
    /// Validate the entire batch first. Already ordered batches remain unchanged.
    /// Otherwise equal keys may change order. Vertex order is preserved.
    fn sort_by_z_in_place(&mut self) -> Result<ZSpan>;
}

fn planes(p: &impl Primitive<3>) -> std::ops::Range<i64> {
    let [a, b, c] = p.vertices().map(|v| v[2]);
    cells(a.min(b).min(c), a.max(b).max(c))
}

impl<P: Primitive<3>> ZOrder for [P] {
    fn z_order(&self) -> Result<ZSpan> {
        let mut span = ZSpan {
            first_plane: 0,
            end_plane: 0,
            is_sorted: true,
        };
        let mut previous = i64::MIN;
        for (i, p) in self.iter().enumerate() {
            p.validate()?;
            let r = planes(p);
            if i == 0 || r.start < span.first_plane {
                span.first_plane = r.start;
            }
            if i == 0 || r.end > span.end_plane {
                span.end_plane = r.end;
            }
            span.is_sorted &= previous <= r.start;
            previous = r.start;
        }
        Ok(span)
    }
    fn sort_by_z_in_place(&mut self) -> Result<ZSpan> {
        let mut span = self.z_order()?;
        if !span.is_sorted {
            self.sort_unstable_by_key(|p| planes(p).start);
            span.is_sorted = true;
        }
        Ok(span)
    }
}

impl ZOrder for Curve<Point3<f64>> {
    fn z_order(&self) -> Result<ZSpan> {
        self.segments.z_order()
    }
    fn sort_by_z_in_place(&mut self) -> Result<ZSpan> {
        self.segments.sort_by_z_in_place()
    }
}

impl ZOrder for SurfaceMesh<f64> {
    fn z_order(&self) -> Result<ZSpan> {
        self.triangles.z_order()
    }
    fn sort_by_z_in_place(&mut self) -> Result<ZSpan> {
        self.triangles.sort_by_z_in_place()
    }
}
