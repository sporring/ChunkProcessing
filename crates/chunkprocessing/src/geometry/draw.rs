use super::CriticalPoint;
use crate::{
    region::Result, Curve, ImageError, Line, Point2, Point3, SurfaceMesh, Triangle, ViewMut,
};
use std::ops::Range;

/// Paint the cells touched by points, segments or triangular faces.
/// Import this trait to draw a primitive, a slice of primitives, a curve or a surface mesh.
/// Points use Float64 coordinates or integer grid indices (`usize`).
/// A [CriticalPoint] is drawn at its position. Segments, triangles, curves
/// and meshes use Float64 vertices.
/// Coordinates are XY or XYZ sample centers. Touching a shared face, edge
/// or corner marks every incident cell. A mesh draws its surface only.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{geometry::Draw, Line, Point2, Shape, ViewMut};
/// let line = Line { a: Point2 { x: 0., y: 0. }, b: Point2 { x: 2., y: 2. } };
/// let mut pixels = [0u8; 9];
/// line.draw_into(5, ViewMut::new(&mut pixels, Shape::new([3,3])?)?)?;
/// assert_eq!(pixels, [5,5,0, 5,5,5, 0,5,5]); // true
/// # Ok(())
/// # }
/// ```
pub trait Draw<const D: usize> {
    /// Set intersected pixels or voxels without clearing the rest of the image.
    /// Use finite coordinates of magnitude at most 2^52. A batch is validated
    /// before writing. There is no heap scratch or implicit closing of curves.
    ///
    /// * `value` — Replacement sample, copied exactly on every hit.
    /// * `dst` — Existing YX or ZYX image, optionally strided. Position tiles
    ///   with [ViewMut::at]. Exclusive ends may be at most 2^52. Draw a single
    ///   XY plane into a depth-one view at its global Z index.
    fn draw_into<T: Copy>(&self, value: T, dst: ViewMut<T, D>) -> Result<()>;
}

const LIMIT: u64 = 1 << 52;
type Vertex = [f64; 3];

pub(super) trait Primitive<const D: usize> {
    fn vertices(&self) -> [Vertex; 3];
    fn validate(&self) -> Result<()> {
        for v in self.vertices().into_iter().flatten() {
            if !v.is_finite() {
                return Err(ImageError::Kernel);
            }
            if v.abs() > LIMIT as f64 {
                return Err(ImageError::Bounds);
            }
        }
        Ok(())
    }
}

macro_rules! primitive {
    ($dim:literal,$ty:ty,|$p:ident| $vertices:expr) => {
        impl Primitive<$dim> for $ty {
            fn vertices(&self) -> [Vertex; 3] {
                let $p = self;
                $vertices
            }
        }
        impl Draw<$dim> for $ty {
            fn draw_into<T: Copy>(&self, value: T, dst: ViewMut<T, $dim>) -> Result<()> {
                std::slice::from_ref(self).draw_into(value, dst)
            }
        }
    };
}
primitive!(2, Point2<f64>, |p| [[p.x, p.y, 0.]; 3]);
primitive!(2, Point2<usize>, |p| [[p.x as f64, p.y as f64, 0.]; 3]);
primitive!(3, Point3<f64>, |p| [p.xyz(); 3]);
primitive!(3, Point3<usize>, |p| [p.xyz().map(|n| n as f64); 3]);
primitive!(3, CriticalPoint, |p| [p.position.xyz(); 3]);
primitive!(2, Line<Point2<f64>>, |l| [
    [l.a.x, l.a.y, 0.],
    [l.b.x, l.b.y, 0.],
    [l.b.x, l.b.y, 0.]
]);
primitive!(3, Line<Point3<f64>>, |l| [l.a.xyz(), l.b.xyz(), l.b.xyz()]);
primitive!(3, Triangle<f64>, |t| [t.a.xyz(), t.b.xyz(), t.c.xyz()]);

impl<P, const D: usize> Draw<D> for Curve<P>
where
    Line<P>: Primitive<D>,
{
    fn draw_into<T: Copy>(&self, value: T, dst: ViewMut<T, D>) -> Result<()> {
        self.segments.draw_into(value, dst)
    }
}
impl Draw<3> for SurfaceMesh<f64> {
    fn draw_into<T: Copy>(&self, value: T, dst: ViewMut<T, 3>) -> Result<()> {
        self.triangles.draw_into(value, dst)
    }
}

impl<P: Primitive<D>, const D: usize> Draw<D> for [P] {
    fn draw_into<T: Copy>(&self, value: T, mut dst: ViewMut<T, D>) -> Result<()> {
        let region = dst.region();
        if region.end().into_iter().any(|n| n > LIMIT) {
            return Err(ImageError::Bounds);
        }
        for p in self {
            p.validate()?;
        }
        for p in self {
            raster(p.vertices(), value, &mut dst);
        }
        Ok(())
    }
}

// Compare against the half-integer directly. Adding 0.5 before floor can
// round the representable value just below a face onto that face.
pub(super) fn cells(lo: f64, hi: f64) -> Range<i64> {
    let a = lo.floor() as i64;
    let b = hi.floor() as i64;
    (a + i64::from(lo > a as f64 + 0.5))..(b + i64::from(hi >= b as f64 + 0.5) + 1)
}

fn clip(bounds: [f64; 2], view: Range<u64>) -> Range<u64> {
    if bounds[0] > bounds[1] || bounds[1] < -0.5 || bounds[0] > LIMIT as f64 {
        return 0..0;
    }
    let r = cells(bounds[0].max(-1.), bounds[1].min(LIMIT as f64));
    view.start.max(r.start.max(0) as u64)..view.end.min(r.end.max(0) as u64)
}

fn extent(v: &[Vertex; 3], axis: usize) -> [f64; 2] {
    let [a, b, c] = v.map(|p| p[axis]);
    [a.min(b).min(c), a.max(b).max(c)]
}

// Span of a projected triangle (or segment) in one unit-wide strip.
// Endpoints are either original vertices or edge crossings of the two faces.
fn strip(v: &[Vertex; 3], axis: usize, at: u64, out: usize) -> [f64; 2] {
    let lo = at as f64 - 0.5;
    let hi = at as f64 + 0.5;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut add = |x: f64| {
        min = min.min(x);
        max = max.max(x);
    };
    for i in 0..3 {
        let (mut a, mut b) = (v[i], v[(i + 1) % 3]);
        if lo <= a[axis] && a[axis] <= hi {
            add(a[out]);
        }
        if a[axis] > b[axis] {
            std::mem::swap(&mut a, &mut b);
        }
        for t in [lo, hi] {
            if a[axis] < t && t < b[axis] {
                let delta = b[axis] - a[axis];
                let x = if t - a[axis] <= b[axis] - t {
                    a[out] + (t - a[axis]) * (b[out] - a[out]) / delta
                } else {
                    b[out] + (b[axis] - t) * (a[out] - b[out]) / delta
                };
                add(x);
            }
        }
    }
    [min, max]
}

fn raster<T: Copy, const D: usize>(v: [Vertex; 3], value: T, dst: &mut ViewMut<T, D>) {
    let region = dst.region();
    let bounds = |i: usize| region.start[i]..region.end[i];
    let zs = if D == 3 {
        clip(extent(&v, 2), bounds(0))
    } else {
        0..1
    };
    if zs.is_empty() {
        return;
    }
    let xs = clip(extent(&v, 0), bounds(D - 1));
    let ys = clip(extent(&v, 1), bounds(D - 2));
    if xs.is_empty() || ys.is_empty() {
        return;
    }
    if v[0] == v[1] && v[1] == v[2] {
        for z in zs {
            for y in ys.clone() {
                paint(dst, z, y, xs.clone(), value);
            }
        }
        return;
    }

    // The box axes and nine edge cross axes amount to overlap in all
    // three coordinate projections. Only the triangle normal remains.
    // A fixed anchor makes the normal independent of the starting vertex.
    let i = if v[0] <= v[1] && v[0] <= v[2] {
        0
    } else if v[1] <= v[2] {
        1
    } else {
        2
    };
    let (a, b, c) = (v[i], v[(i + 1) % 3], v[(i + 2) % 3]);
    let [u, w] = [b, c].map(|p| [p[0] - a[0], p[1] - a[1], p[2] - a[2]]);
    let nx = u[1] * w[2] - u[2] * w[1];
    let ny = u[2] * w[0] - u[0] * w[2];
    let nz = u[0] * w[1] - u[1] * w[0];
    let radius = (ny.abs() + nz.abs()) * 0.5;
    for z in zs {
        let rows = if D == 3 {
            clip(strip(&v, 2, z, 1), ys.clone())
        } else {
            ys.clone()
        };
        let columns = if D == 3 {
            clip(strip(&v, 2, z, 0), xs.clone())
        } else {
            xs.clone()
        };
        for y in rows {
            let mut range = clip(strip(&v, 1, y, 0), columns.clone());
            if nx != 0. && !range.is_empty() {
                let d = ny * (a[1] - y as f64) + nz * (a[2] - z as f64);
                let x0 = a[0] + (d - radius) / nx;
                let x1 = a[0] + (d + radius) / nx;
                range = clip([x0.min(x1), x0.max(x1)], range);
            }
            if !range.is_empty() {
                paint(dst, z, y, range, value);
            }
        }
    }
}

fn paint<T: Copy, const D: usize>(
    dst: &mut ViewMut<T, D>,
    z: u64,
    y: u64,
    x: Range<u64>,
    value: T,
) {
    let mut p = [0; D];
    if D == 3 {
        p[0] = z;
    }
    p[D - 2] = y;
    p[D - 1] = x.start;
    dst.row_mut(p)[..(x.end - x.start) as usize].fill(value);
}
