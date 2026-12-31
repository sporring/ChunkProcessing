use crate::{region::Result, ImageError, Line, Point2, Point3, Triangle};

type P = Point3<f64>;
type F = Triangle<f64>;
type V = [f64; 3];

fn sub(a: P, b: P) -> V {
    [a.x - b.x, a.y - b.y, a.z - b.z]
}
fn cross([a, b, c]: V, [x, y, z]: V) -> V {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}
fn dot([a, b, c]: V, [x, y, z]: V) -> f64 {
    a * x + b * y + c * z
}
fn normal(t: F) -> V {
    cross(sub(t.b, t.a), sub(t.c, t.a))
}
fn along(a: P, b: P, t: f64) -> P {
    if t == 0. {
        return a;
    }
    if t == 1. {
        return b;
    }
    P {
        x: a.x + t * (b.x - a.x),
        y: a.y + t * (b.y - a.y),
        z: a.z + t * (b.z - a.z),
    }
}

/// Find the XY crossing of two closed straight segments.
/// Endpoints count. Parallel, collinear and zero-length pairs return None.
///
/// * `a`, `b` — Finite segments in the same Cartesian coordinate system.
pub fn intersect_lines(a: Line<Point2<f64>>, b: Line<Point2<f64>>) -> Option<Point2<f64>> {
    let diff = |p: Point2<f64>, q: Point2<f64>| [p.x - q.x, p.y - q.y];
    let det = |[x, y]: [f64; 2], [u, v]: [f64; 2]| x * v - y * u;
    let (r, s, d) = (diff(a.b, a.a), diff(b.b, b.a), diff(b.a, a.a));
    let den = det(r, s);
    if den == 0. || !den.is_finite() {
        return None;
    }
    let (t, u) = (det(d, s) / den, det(d, r) / den);
    if !(0. ..=1.).contains(&t) || !(0. ..=1.).contains(&u) {
        return None;
    }
    Some(if t == 1. {
        a.b
    } else if u == 0. {
        b.a
    } else if u == 1. {
        b.b
    } else {
        Point2 {
            x: a.a.x + t * r[0],
            y: a.a.y + t * r[1],
        }
    })
}

/// Locate a transverse crossing of a finite XYZ segment and a triangular face.
/// Include the perimeter and endpoints. Ignore coplanar segments and collapsed faces.
///
/// * `line` — Closed segment in the coordinate system of `face`.
/// * `face` — Finite triangle in either winding order.
pub fn intersect_line_triangle(
    line: Line<Point3<f64>>,
    face: Triangle<f64>,
) -> Option<Point3<f64>> {
    let n = normal(face);
    let a = dot(n, sub(line.a, face.a));
    let b = dot(n, sub(line.b, face.a));
    if a == b || (a > 0. && b > 0.) || (a < 0. && b < 0.) {
        return None;
    }
    let p = along(line.a, line.b, a / (a - b));
    let inside = |u, v| dot(cross(sub(v, u), sub(p, u)), n) >= 0.;
    (inside(face.a, face.b) && inside(face.b, face.c) && inside(face.c, face.a)).then_some(p)
}

// Clip one triangle by the other's plane. Sort the two endpoints by
// the most rapidly changing coordinate along the line of intersection.
fn section(t: F, origin: P, n: V, axis: usize) -> Option<[P; 2]> {
    let v = [t.a, t.b, t.c];
    let d = v.map(|p| dot(n, sub(p, origin)));
    let mut pts = [P::default(); 2];
    let mut count = 0;
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let p = if d[i] == 0. {
            v[i]
        } else if (d[i] < 0. && d[j] > 0.) || (d[i] > 0. && d[j] < 0.) {
            along(v[i], v[j], d[i] / (d[i] - d[j]))
        } else {
            continue;
        };
        *pts.get_mut(count)? = p;
        count += 1;
    }
    if count != 2 {
        return None;
    }
    if pts[0].xyz()[axis] > pts[1].xyz()[axis] {
        pts.swap(0, 1)
    }
    Some(pts)
}

/// Return the segment common to two nonparallel triangular faces.
/// Ignore coplanar overlap, collapsed faces and point contacts. Order
/// endpoints by increasing coordinate along the dominant direction.
///
/// * `a`, `b` — Finite XYZ triangles in a common coordinate system.
pub fn intersect_triangles(a: Triangle<f64>, b: Triangle<f64>) -> Option<Line<Point3<f64>>> {
    for i in 0..3 {
        let bounds = |f: F| {
            let (x, y, z) = (f.a.xyz()[i], f.b.xyz()[i], f.c.xyz()[i]);
            (x.min(y).min(z), x.max(y).max(z))
        };
        let (l, r) = bounds(a);
        let (s, t) = bounds(b);
        if r < s || t < l {
            return None;
        }
    }
    let (m, n) = (normal(a), normal(b));
    let dirs = cross(m, n).map(f64::abs);
    let mut axis = 0;
    for i in 1..3 {
        if dirs[i] > dirs[axis] {
            axis = i
        }
    }
    if dirs[axis] == 0. || !dirs[axis].is_finite() {
        return None;
    }
    let [l, r] = section(a, b.a, n, axis)?;
    let [s, t] = section(b, a.a, m, axis)?;
    let a = if l.xyz()[axis] >= s.xyz()[axis] { l } else { s };
    let b = if r.xyz()[axis] <= t.xyz()[axis] { r } else { t };
    (a.xyz()[axis] < b.xyz()[axis]).then_some(Line { a, b })
}

/// Visit XY crossings of two curves in segment-pair order without allocating.
/// Shared endpoints may appear several times. See [intersect_lines].
///
/// * `a`, `b` — Borrowed segment lists or streamed parts of two curves.
pub fn intersect_curves<'a>(
    a: &'a [Line<Point2<f64>>],
    b: &'a [Line<Point2<f64>>],
) -> impl Iterator<Item = Point2<f64>> + 'a {
    a.iter()
        .flat_map(move |&x| b.iter().filter_map(move |&y| intersect_lines(x, y)))
}

/// Visit transverse hits in face order, retaining repeated shared-edge hits.
///
/// * `line` — Closed XYZ segment.
/// * `faces` — Borrowed triangle batch in the same coordinates.
pub fn intersect_line_surface(
    line: Line<Point3<f64>>,
    faces: &[Triangle<f64>],
) -> impl Iterator<Item = Point3<f64>> + '_ {
    faces
        .iter()
        .filter_map(move |&f| intersect_line_triangle(line, f))
}

/// Visit intersection segments of two surfaces without a global vertex table.
/// Each pair of faces contributes at most one segment. Preselect spatially
/// overlapping batches to limit the number of pair tests.
///
/// * `a`, `b` — Borrowed XYZ face batches. Shared edges can yield repeated segments.
pub fn intersect_surfaces<'a>(
    a: &'a [Triangle<f64>],
    b: &'a [Triangle<f64>],
) -> impl Iterator<Item = Line<Point3<f64>>> + 'a {
    a.iter()
        .flat_map(move |&x| b.iter().filter_map(move |&y| intersect_triangles(x, y)))
}

/// Progress through two borrowed primitive lists in left-major order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntersectionBatch {
    /// Number of points or segments in the output prefix.
    pub written: usize,
    /// First untested pair, or None when every pair has been examined.
    pub next_pair: Option<usize>,
}

/// Write XY crossings of two segment lists into a reusable buffer.
/// Visit every right segment for each left segment. Keep repeated endpoint hits.
///
/// * `a`, `b` — Finite XY segments in the same coordinate system.
/// * `first_pair` — Zero or [IntersectionBatch::next_pair] for these lists.
/// * `dst` — Space for at least one point. Only the written prefix changes.
pub fn intersect_lines_into(
    a: &[Line<Point2<f64>>],
    b: &[Line<Point2<f64>>],
    first_pair: usize,
    dst: &mut [Point2<f64>],
) -> Result<IntersectionBatch> {
    pairs(a, b, first_pair, intersect_lines, dst)
}

/// Write transverse crossings between XYZ segments and a surface, in segment then face order.
///
/// * `lines` — Finite XYZ segments, including both endpoints.
/// * `faces` — Finite triangles. A shared edge can give multiple hits.
/// * `first_pair` — Zero or [IntersectionBatch::next_pair] for these lists.
/// * `dst` — Space for at least one XYZ point.
pub fn intersect_line_surface_into(
    lines: &[Line<Point3<f64>>],
    faces: &[Triangle<f64>],
    first_pair: usize,
    dst: &mut [Point3<f64>],
) -> Result<IntersectionBatch> {
    pairs(lines, faces, first_pair, intersect_line_triangle, dst)
}

/// Write the transverse intersection segments of two surfaces in face-pair order.
///
/// * `a`, `b` — Finite triangles in the same XYZ coordinates. See [intersect_triangles].
/// * `first_pair` — Zero or [IntersectionBatch::next_pair] for these lists.
/// * `dst` — Space for at least one XYZ segment.
pub fn intersect_surfaces_into(
    a: &[Triangle<f64>],
    b: &[Triangle<f64>],
    first_pair: usize,
    dst: &mut [Line<Point3<f64>>],
) -> Result<IntersectionBatch> {
    pairs(a, b, first_pair, intersect_triangles, dst)
}

fn pairs<A: Copy, B: Copy, C>(
    a: &[A],
    b: &[B],
    first: usize,
    hit: impl Fn(A, B) -> Option<C>,
    dst: &mut [C],
) -> Result<IntersectionBatch> {
    let count = a.len().checked_mul(b.len()).ok_or(ImageError::Overflow)?;
    super::validate_batch(first, count, dst.len(), 1)?;
    let mut written = 0;
    if count > 0 {
        let mut start = first % b.len();
        for (i, &left) in a.iter().enumerate().skip(first / b.len()) {
            for (j, &right) in b.iter().enumerate().skip(start) {
                if let Some(value) = hit(left, right) {
                    dst[written] = value;
                    written += 1;
                    if written == dst.len() {
                        let next = i * b.len() + j + 1;
                        return Ok(IntersectionBatch {
                            written,
                            next_pair: (next < count).then_some(next),
                        });
                    }
                }
            }
            start = 0;
        }
    }
    Ok(IntersectionBatch {
        written,
        next_pair: None,
    })
}
