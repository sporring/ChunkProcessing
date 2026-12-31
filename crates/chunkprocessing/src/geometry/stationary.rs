use super::{append, surface::TETS};
use crate::{
    derivatives::finite_difference::gradient_vertex,
    linear_algebra::eigenvalues3,
    region::Result,
    resampling::hessian::{sample, support},
    ImageError, PlaneWindow, Point3, Scalar, View,
};

/// Select the polarity of a grid search or describe a stationary point's Hessian.
/// Grid searches accept Unknown, Maximum and Minimum. Hessian classification
/// always returns a measured kind, including Degenerate for a zero eigenvalue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u64)]
pub enum CriticalKind {
    /// Accept either strict peak or strict trough, with an absolute threshold.
    #[default]
    Unknown = 0,
    /// All Hessian eigenvalues are negative.
    Maximum = 1,
    /// All Hessian eigenvalues are positive.
    Minimum = 2,
    /// The Hessian has both positive and negative eigenvalues.
    Saddle = 3,
    /// At least one Hessian eigenvalue is zero to working precision.
    /// The cutoff is 128 times Float64 epsilon times the largest absolute eigenvalue.
    Degenerate = 4,
}

/// A stationary location with the eigenvalues of the sampled intensity Hessian.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct CriticalPoint {
    /// Fractional XYZ sample coordinates relative to the global image origin.
    pub position: Point3<f64>,
    /// Interpolated Hessian eigenvalues in descending algebraic order.
    pub eigenvalues: [f64; 3],
    /// Local classification using the signs of the three eigenvalues.
    pub kind: CriticalKind,
}

/// Progress through complete cells of a volume or one Z layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtremaBatch {
    /// Number of initialized points in the destination prefix.
    pub written: usize,
    /// Next cell or interior grid sample in the same scan, or None when complete.
    pub next_cell: Option<usize>,
}

impl<T: Scalar> View<'_, T, 3> {
    /// Locate subpixel peaks, troughs, saddles and degenerate stationary points.
    /// Solve for a simultaneous zero of the centered XYZ partials in each
    /// tetrahedron, then classify the interpolated Hessian. No threshold or
    /// discrete peak is required. Flat regions and singular systems are skipped.
    /// Cells need a real one-sample halo on every face. Images with fewer than
    /// four samples along any axis give no hits.
    ///
    /// * `self` — Finite contiguous ZYX scalar samples at local origin zero.
    ///   Only the result vector allocates. Use [PlaneWindow::extrema_plane_into] for streaming.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{geometry::CriticalKind, Shape, View};
    /// let data: [f64; 64] = std::array::from_fn(|i| {
    ///     let [x, y, z] = [i % 4, i / 4 % 4, i / 16].map(|v| v as f64);
    ///     (x-1.25).powi(2) + (y-1.5).powi(2) + (z-1.75).powi(2)
    /// });
    /// let hits = View::new(&data, Shape::new([4; 3])?)?.extrema()?;
    /// assert_eq!(hits[0].position.xyz(), [1.25, 1.5, 1.75]); // true
    /// assert_eq!(hits[0].kind, CriticalKind::Minimum); // true
    /// # Ok(())
    /// # }
    /// ```
    pub fn extrema(self) -> Result<Vec<CriticalPoint>> {
        let mut points = Vec::new();
        volume(self, 0, usize::MAX, |p| append(&mut points, p))?;
        Ok(points)
    }

    /// Scan a full volume for subpixel stationary points using fixed output storage.
    ///
    /// * `self` — Same contiguous scalar volume as [Self::extrema].
    /// * `first_cell` — Start at zero, then resume at [ExtremaBatch::next_cell].
    /// * `dst` — Space for at least six [CriticalPoint] records. Discard failed batches.
    pub fn extrema_into<D: From<CriticalPoint>>(
        self,
        first_cell: usize,
        dst: &mut [D],
    ) -> Result<ExtremaBatch> {
        let capacity = dst.len();
        let mut out = dst.iter_mut();
        volume(self, first_cell, capacity, |p| {
            *out.next().ok_or(ImageError::Buffer)? = p.into();
            Ok(())
        })
    }
}

impl<T: Scalar, P: AsRef<[T]>> PlaneWindow<'_, T, P> {
    /// Locate subpixel stationary points between two consecutive planes.
    /// No derivative fields or heap storage are required. Results are in
    /// global XYZ coordinates. Each cell belongs to exactly one layer.
    ///
    /// * `self` — Full XY planes at z−1, z, z+1 and z+2, borrowed independently.
    /// * `z` — Global lower plane of the cell layer, from 1 to depth−3 inclusive.
    /// * `first_cell` — Zero or the previous continuation for this layer.
    /// * `dst` — At least six [CriticalPoint] records. Discard a failed batch.
    pub fn extrema_plane_into<D: From<CriticalPoint>>(
        self,
        z: usize,
        first_cell: usize,
        dst: &mut [D],
    ) -> Result<ExtremaBatch> {
        let dims = self.plane_extents();
        if z == 0 || z > dims[0].saturating_sub(3) {
            return Err(ImageError::Bounds);
        }
        let planes = support(self, z)?;
        let capacity = dst.len();
        let mut out = dst.iter_mut();
        scan(
            dims,
            z,
            1,
            |_| planes,
            first_cell,
            capacity,
            |p| {
                *out.next().ok_or(ImageError::Buffer)? = p.into();
                Ok(())
            },
        )
    }
}

fn volume<T: Scalar>(
    src: View<T, 3>,
    first: usize,
    capacity: usize,
    emit: impl FnMut(CriticalPoint) -> Result<()>,
) -> Result<ExtremaBatch> {
    let dims @ [d, h, w] = src.shape().local_extents()?;
    let data = src.into_packed()?;
    let a = h * w;
    scan(
        dims,
        1,
        d.saturating_sub(3),
        |z| std::array::from_fn(|i| &data[(z + i - 1) * a..(z + i) * a]),
        first,
        capacity,
        emit,
    )
}

type Triple = [f64; 3];
const CORNERS: [Triple; 8] = [
    [0., 0., 0.],
    [1., 0., 0.],
    [1., 1., 0.],
    [0., 1., 0.],
    [0., 0., 1.],
    [1., 0., 1.],
    [1., 1., 1.],
    [0., 1., 1.],
];
const TIE: f64 = 256. * f64::EPSILON;
const RESIDUAL: f64 = 2048. * f64::EPSILON;

fn scan<'a, T: Scalar + 'a>(
    dims @ [d, h, w]: [usize; 3],
    base: usize,
    layers: usize,
    planes: impl Fn(usize) -> [&'a [T]; 4],
    first: usize,
    capacity: usize,
    mut emit: impl FnMut(CriticalPoint) -> Result<()>,
) -> Result<ExtremaBatch> {
    if capacity < 6 {
        return Err(ImageError::Buffer);
    }
    if dims.iter().any(|&v| v as u64 > 1u64 << 52) {
        return Err(ImageError::Bounds);
    }
    let nx = w.saturating_sub(3);
    let per = nx * h.saturating_sub(3);
    let total = per * layers;
    if first > 0 && first >= total {
        return Err(ImageError::Bounds);
    }
    let mut batch = ExtremaBatch {
        written: 0,
        next_cell: None,
    };
    if total == 0 {
        return Ok(batch);
    }
    let mut start = first % per;
    for layer in first / per..layers {
        let z = base + layer;
        let p = planes(z);
        let mut x0 = 1 + start % nx;
        for y in 1 + start / nx..h - 2 {
            // Share the four left gradients with the preceding cell.
            let column = |x: usize| {
                let i = y * w + x;
                [(i, 1), (i + w, 1), (i, 2), (i + w, 2)].map(|(i, k)| gradient_vertex(&p, w, i, k))
            };
            let mut left = column(x0);
            for x in x0..w - 2 {
                if capacity - batch.written < 6 {
                    batch.next_cell = Some(layer * per + (y - 1) * nx + x - 1);
                    return Ok(batch);
                }
                let right = column(x + 1);
                let [a, d0, e, h0] = left;
                let [b, c, f, g] = right;
                left = right;
                let gradients = [a, b, c, d0, e, f, g, h0];
                if !T::IS_INTEGER && gradients.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(ImageError::Kernel);
                }
                if !crosses(&gradients) {
                    continue;
                }
                let mut hits = [[0.; 3]; 6];
                let mut n = 0;
                for tet in TETS {
                    let values = tet.map(|i| gradients[i]);
                    if !crosses(&values) {
                        continue;
                    }
                    let Some(weights) = solve(values) else {
                        continue;
                    };
                    let mut r = [0.; 3];
                    for (i, t) in tet.into_iter().zip(weights) {
                        for (dst, coord) in r.iter_mut().zip(CORNERS[i]) {
                            *dst += t * coord;
                        }
                    }
                    for v in &mut r {
                        if *v <= TIE {
                            *v = 0.
                        } else if *v >= 1. - TIE {
                            *v = 1.
                        }
                    }
                    let position = Point3 {
                        x: x as f64 + r[0],
                        y: y as f64 + r[1],
                        z: z as f64 + r[2],
                    };
                    // Apply ownership after rounding to the reported global position.
                    if (position.x == (x + 1) as f64 && x < w - 3)
                        || (position.y == (y + 1) as f64 && y < h - 3)
                        || (position.z == (z + 1) as f64 && z < d - 3)
                    {
                        continue;
                    }
                    if hits[..n]
                        .iter()
                        .any(|a: &Triple| a.iter().zip(r).all(|(a, b)| (a - b).abs() <= RESIDUAL))
                    {
                        continue;
                    }
                    hits[n] = r;
                    n += 1;
                    let eigenvalues = eigenvalues3(sample(&p, dims, position)?)?;
                    let kind = classify(eigenvalues);
                    emit(CriticalPoint {
                        position,
                        eigenvalues,
                        kind,
                    })?;
                    batch.written += 1;
                }
            }
            x0 = 1;
        }
        start = 0;
    }
    Ok(batch)
}

#[inline]
fn crosses<const N: usize, const D: usize>(v: &[[f64; D]; N]) -> bool {
    (0..D).all(|i| {
        let mut lo = v[0][i];
        let mut hi = lo;
        for g in &v[1..] {
            lo = lo.min(g[i]);
            hi = hi.max(g[i]);
        }
        lo <= 0. && hi >= 0. && lo != hi
    })
}

// Solve the affine system in barycentric coordinates. Normalize each
// gradient component independently before subtraction and pivoting.
fn solve<const D: usize, const N: usize>(v: [[f64; D]; N]) -> Option<[f64; N]> {
    debug_assert_eq!(N, D + 1);
    let mut a = [[0.; N]; D];
    for (i, row) in a.iter_mut().enumerate() {
        let scale = v.iter().map(|g| g[i].abs()).fold(0., f64::max);
        if scale == 0. {
            return None;
        }
        let b = v[0][i] / scale;
        for (c, g) in row.iter_mut().zip(&v[1..]) {
            *c = g[i] / scale - b;
        }
        row[D] = -b;
    }
    let original = a;
    for i in 0..D {
        for j in i + 1..D {
            if a[j][i].abs() > a[i][i].abs() {
                a.swap(i, j)
            }
        }
        if a[i][i].abs() <= 128. * f64::EPSILON {
            return None;
        }
        for j in i + 1..D {
            let f = a[j][i] / a[i][i];
            for k in i + 1..N {
                a[j][k] -= f * a[i][k];
            }
        }
    }
    let mut t = [0.; N];
    for i in (0..D).rev() {
        let mut b = a[i][D];
        for j in i + 1..D {
            b -= a[i][j] * t[j + 1];
        }
        t[i + 1] = b / a[i][i];
    }
    t[0] = 1. - t[1..].iter().sum::<f64>();
    for w in &mut t {
        if !(-TIE..=1. + TIE).contains(w) {
            return None;
        }
        if *w <= TIE {
            *w = 0.
        }
    }
    let sum = t.iter().sum::<f64>();
    t = t.map(|w| w / sum);
    for row in original {
        let v: f64 = row.iter().zip(&t[1..]).map(|(a, b)| a * b).sum();
        if (v - row[D]).abs() > RESIDUAL {
            return None;
        }
    }
    Some(t)
}

fn classify<const D: usize>(e: [f64; D]) -> CriticalKind {
    let largest = e[0];
    let smallest = e[D - 1];
    let eps = 128. * f64::EPSILON * largest.abs().max(smallest.abs());
    if e.iter().any(|v| v.abs() <= eps) {
        CriticalKind::Degenerate
    } else if smallest > 0. {
        CriticalKind::Minimum
    } else if largest < 0. {
        CriticalKind::Maximum
    } else {
        CriticalKind::Saddle
    }
}

/// A stationary point of an XY image classified by the interpolated Hessian.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CriticalPoint2 {
    /// Subpixel XY coordinates in sample units with the first center at (0,0).
    pub position: crate::Point2<f64>,
    /// Two principal curvatures in descending algebraic order.
    pub eigenvalues: [f64; 2],
    /// Local behavior inferred from the curvature signs.
    pub kind: CriticalKind,
}
impl<T: Scalar> View<'_, T, 2> {
    /// Find isolated zeros of the interpolated XY gradient in a packed image.
    /// Search both triangles of every interior cell and classify each hit once.
    /// Images smaller than four samples on either axis have no interior cells.
    pub fn extrema(self) -> Result<Vec<CriticalPoint2>> {
        let mut points = Vec::new();
        scan_xy(self, 0, usize::MAX, |p| append(&mut points, p))?;
        Ok(points)
    }

    /// Write subpixel XY extrema and saddles in YX cell order without allocating.
    /// Start with `first_cell = 0` and resume at the returned `next_cell`.
    /// Reserve at least two records in `dst`. Discard partial output on error.
    pub fn extrema_into<D: From<CriticalPoint2>>(
        self,
        first_cell: usize,
        dst: &mut [D],
    ) -> Result<ExtremaBatch> {
        let capacity = dst.len();
        let mut out = dst.iter_mut();
        scan_xy(self, first_cell, capacity, |p| {
            *out.next().ok_or(ImageError::Buffer)? = p.into();
            Ok(())
        })
    }
}

fn scan_xy<T: Scalar>(
    src: View<T, 2>,
    first: usize,
    capacity: usize,
    mut emit: impl FnMut(CriticalPoint2) -> Result<()>,
) -> Result<ExtremaBatch> {
    use crate::derivatives::finite_difference::wide_first;
    if capacity < 2 {
        return Err(ImageError::Buffer);
    }
    let [h, w] = src.shape().local_extents()?;
    let data = src.into_packed()?;
    let nx = w.saturating_sub(3);
    let total = nx * h.saturating_sub(3);
    if (h.max(w) as u64) > 1u64 << 52 || (first != 0 && first >= total) {
        return Err(ImageError::Bounds);
    }
    let mut batch = ExtremaBatch {
        written: 0,
        next_cell: None,
    };
    if total == 0 {
        return Ok(batch);
    }
    let gradient = |i: usize| {
        [
            wide_first(data[i - 1].into(), data[i + 1].into()),
            wide_first(data[i - w].into(), data[i + w].into()),
        ]
    };
    for y in 1 + first / nx..h - 2 {
        let x0 = if y == 1 + first / nx {
            1 + first % nx
        } else {
            1
        };
        let column = |x: usize| {
            let i = y * w + x;
            [gradient(i), gradient(i + w)]
        };
        let mut left = column(x0);
        for x in x0..w - 2 {
            if capacity - batch.written < 2 {
                batch.next_cell = Some((y - 1) * nx + x - 1);
                return Ok(batch);
            }
            let [a, c] = left;
            left = column(x + 1);
            let [b, d] = left;
            if !T::IS_INTEGER && [a, b, c, d].iter().flatten().any(|v| !v.is_finite()) {
                return Err(ImageError::Kernel);
            }
            if !crosses(&[a, b, c, d]) {
                continue;
            }
            let mut last = None;
            for (middle, reverse) in [(b, false), (c, true)] {
                let Some([_, u, v]) = solve([a, middle, d]) else {
                    continue;
                };
                let snap = |s: f64| {
                    if s <= TIE {
                        0.
                    } else if s >= 1. - TIE {
                        1.
                    } else {
                        s
                    }
                };
                let (mut dx, mut dy) = (snap(u + v), snap(v));
                if reverse {
                    std::mem::swap(&mut dx, &mut dy)
                }
                let position = crate::Point2 {
                    x: x as f64 + dx,
                    y: y as f64 + dy,
                };
                if (position.x == (x + 1) as f64 && x < w - 3)
                    || (position.y == (y + 1) as f64 && y < h - 3)
                {
                    continue;
                }
                if last.is_some_and(|(a, b): (f64, f64)| {
                    (a - dx).abs() <= RESIDUAL && (b - dy).abs() <= RESIDUAL
                }) {
                    continue;
                }
                last = Some((dx, dy));
                let (eigenvalues, _) = src.hessian_at(position)?.eigen()?;
                emit(CriticalPoint2 {
                    position,
                    eigenvalues,
                    kind: classify(eigenvalues),
                })?;
                batch.written += 1;
            }
        }
    }
    Ok(batch)
}
