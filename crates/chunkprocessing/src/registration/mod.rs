//! Point-set registration and pairwise plane alignment.
//!
//! [register_plane] aligns two XY landmark sets, [register] two XYZ sets.
//! Both return a fixed-to-moving map for sampling and its inverse.
//! For pixel-based alignment without landmarks, [fit_plane_translation] estimates
//! the translation to apply to the moving plane.
//! The caller selects plane pairs and retains any transforms needed later.
use crate::{
    linear_algebra::Transform, region::Result, types::filled, Affine2, Affine3, ImageError, Point2,
    Point3, View,
};

fn distance<P: Into<[f64; D]>, const D: usize>(a: P, b: P, units: [f64; D]) -> f64 {
    let (a, b) = (a.into(), b.into());
    let mut sum = 0.;
    for i in 0..D {
        let v = (a[i] - b[i]) * units[i];
        sum += v * v;
    }
    sum.sqrt()
}
fn valid<P: Copy + Into<[f64; D]>, const D: usize>(points: &[P]) -> bool {
    points
        .iter()
        .all(|&p| p.into().into_iter().all(f64::is_finite))
}

/// Write the square matrix of pairwise distances with per-axis unit scales.
///
/// # Arguments
///
/// * `points` — XYZ positions in matrix row order.
/// * `units` — Distance scale for each of X, Y and Z.
/// * `dst` — Square row-major distance matrix, one row and column per point.
pub fn distances_into(points: &[Point3<f64>], units: [f64; 3], dst: &mut [f64]) -> Result<()> {
    distances(points, units, dst)
}

/// Write all pairwise distances between XY positions in a single plane.
/// Supply positive `units` in XY order and exactly n² row-major entries in `dst`.
pub fn distance_plane_into(points: &[Point2<f64>], units: [f64; 2], dst: &mut [f64]) -> Result<()> {
    distances(points, units, dst)
}

fn distances<P: Copy + Into<[f64; D]>, const D: usize>(
    points: &[P],
    units: [f64; D],
    dst: &mut [f64],
) -> Result<()> {
    let n = points.len();
    if n.checked_mul(n) != Some(dst.len()) {
        return Err(ImageError::Buffer);
    }
    if !valid(points) || units.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return Err(ImageError::Kernel);
    }
    for (i, &a) in points.iter().enumerate() {
        dst[i * n + i] = 0.;
        for (j, &b) in points[..i].iter().enumerate() {
            let d = distance(a, b, units);
            dst[i * n + j] = d;
            dst[j * n + i] = d;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Vertex {
    row_price: f64,
    col_price: f64,
    matched: usize,
    prev: usize,
    min: f64,
    visited: bool,
}
enum Matcher {
    Equal(Vec<Vertex>),
    Unequal {
        pairs: Vec<(f64, usize)>,
        left: Vec<f64>,
        right: Vec<f64>,
    },
}
impl Matcher {
    fn new(n: usize, m: usize) -> Result<Self> {
        if n == m {
            Ok(Self::Equal(filled(
                n.checked_add(1).ok_or(ImageError::Overflow)?,
                Vertex::default(),
            )?))
        } else {
            Ok(Self::Unequal {
                pairs: filled(n.checked_mul(m).ok_or(ImageError::Overflow)?, (0., 0))?,
                left: filled(n, 0.)?,
                right: filled(m, 0.)?,
            })
        }
    }
    fn score<P: Copy + Into<[f64; D]>, const D: usize>(&mut self, a: &[P], b: &[P]) -> Result<f64> {
        match self {
            Self::Equal(nodes) => hungarian(a, b, nodes),
            Self::Unequal { pairs, left, right } => {
                left.fill(1. / a.len() as f64);
                right.fill(1. / b.len() as f64);
                for (i, &p) in a.iter().enumerate() {
                    for (j, &q) in b.iter().enumerate() {
                        let d = distance(p, q, [1.; D]);
                        if !d.is_finite() {
                            return Err(ImageError::Overflow);
                        }
                        // Checked product at construction. This index orders ties
                        // exactly like (i, j) without restricting either dimension.
                        let index = i * b.len() + j;
                        pairs[index] = (d, index);
                    }
                }
                pairs.sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
                let mut cost = 0.;
                for &(d, index) in pairs.iter() {
                    let (i, j) = (index / b.len(), index % b.len());
                    let v = left[i].min(right[j]);
                    cost += v * d;
                    left[i] -= v;
                    right[j] -= v;
                }
                Ok(cost)
            }
        }
    }
}

// One-based primal/dual assignment with a dummy column at zero. Evaluate
// Euclidean costs only when a row enters an augmenting path.
fn hungarian<P: Copy + Into<[f64; D]>, const D: usize>(
    a: &[P],
    b: &[P],
    nodes: &mut [Vertex],
) -> Result<f64> {
    nodes.fill(Vertex::default());
    for row in 1..=a.len() {
        nodes[0].matched = row;
        for node in &mut *nodes {
            node.visited = false;
            node.min = f64::INFINITY;
        }
        let mut col = 0;
        loop {
            nodes[col].visited = true;
            let i = nodes[col].matched;
            let mut delta = f64::INFINITY;
            let mut next = 0;
            for j in 1..nodes.len() {
                if nodes[j].visited {
                    continue;
                }
                let v =
                    distance(a[i - 1], b[j - 1], [1.; D]) - nodes[i].row_price - nodes[j].col_price;
                if v < nodes[j].min {
                    nodes[j].min = v;
                    nodes[j].prev = col;
                }
                if nodes[j].min < delta {
                    delta = nodes[j].min;
                    next = j;
                }
            }
            if !delta.is_finite() {
                return Err(ImageError::Overflow);
            }
            for j in 0..nodes.len() {
                if nodes[j].visited {
                    nodes[nodes[j].matched].row_price += delta;
                    nodes[j].col_price -= delta;
                } else {
                    nodes[j].min -= delta;
                }
            }
            col = next;
            if nodes[col].matched == 0 {
                break;
            }
        }
        while col != 0 {
            let parent = nodes[col].prev;
            nodes[col].matched = nodes[parent].matched;
            col = parent;
        }
    }
    Ok(-nodes[0].col_price / a.len() as f64)
}
/// Compute a matching score for two point sets, returning infinity if only one is empty.
///
/// # Arguments
///
/// * `a` — First XYZ point set.
/// * `b` — Second XYZ point set.
pub fn matching_distance(a: &[Point3<f64>], b: &[Point3<f64>]) -> Result<f64> {
    matching(a, b)
}

/// Match two XY point sets by minimum mean assignment for equal sizes, or
/// greedy mass transfer otherwise. Two empty sets score zero, one scores infinity.
pub fn matching_plane_distance(a: &[Point2<f64>], b: &[Point2<f64>]) -> Result<f64> {
    matching(a, b)
}

fn matching<P: Copy + Into<[f64; D]>, const D: usize>(a: &[P], b: &[P]) -> Result<f64> {
    if !valid(a) || !valid(b) {
        return Err(ImageError::Kernel);
    }
    if a.is_empty() || b.is_empty() {
        return Ok(if a.len() == b.len() {
            0.
        } else {
            f64::INFINITY
        });
    }
    Matcher::new(a.len(), b.len())?.score(a, b)
}

/// Parameters of the affine registration search.
pub struct Options {
    /// Iteration count for the search.
    pub iterations: usize,
    /// Initial step for linear coefficients.
    pub linear_step: f64,
    /// Initial step for translation coefficients.
    pub translation_step: f64,
    /// Stopping scale of the search.
    pub minimum: f64,
    /// Step reduction factor.
    pub shrink: f64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            iterations: 200,
            linear_step: 0.05,
            translation_step: 1.,
            minimum: 1e-4,
            shrink: 0.5,
        }
    }
}
/// Result of fitting fixed points to moving points.
pub struct Fit<A = Affine3> {
    /// Affine mapping from fixed to moving coordinates.
    pub forward: A,
    /// Inverse affine map back to fixed coordinates.
    pub inverse: A,
    /// Final matching score.
    pub distance: f64,
    /// Iteration count for the search.
    pub iterations: usize,
    /// Whether the stopping criterion was reached.
    pub converged: bool,
}

/// Fit an affine mapping between the supplied point sets.
///
/// # Arguments
///
/// * `fixed` — Reference point set in XYZ coordinates.
/// * `moving` — Target point set in the corresponding coordinate system.
/// * `options` — Search settings controlling the affine fit and stopping criteria.
pub fn register(fixed: &[Point3<f64>], moving: &[Point3<f64>], options: Options) -> Result<Fit> {
    search::<_, _, 3, 4>(fixed, moving, options, Affine3::inverse)
}

/// Fit an XY affine map between two nonempty, unordered sets of plane landmarks.
/// The initial translation aligns centroids. Each sweep tries four linear
/// coefficients and two offsets using the step sizes in `options`. The best
/// local fit maps `fixed` to `moving`. Pass its forward map to
/// [crate::resampling::affine_plane_into] to sample the moving plane on the fixed grid.
/// Each call is independent. For known pairs with outliers use [register_plane_ransac].
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{registration::{register_plane, Options}, Point2};
/// let fixed = [[0.,0.], [3.,0.], [0.,2.]].map(Point2::from);
/// let moving = [[1.,2.], [1.,4.], [4.,2.]].map(Point2::from);
/// let fit = register_plane(&fixed, &moving, Options::default())?;
/// assert_eq!(fit.forward.into_rows(), [[1.,0.,1.], [0.,1.,2.]]); // true
/// # Ok(())
/// # }
/// ```
pub fn register_plane(
    fixed: &[Point2<f64>],
    moving: &[Point2<f64>],
    options: Options,
) -> Result<Fit<Affine2>> {
    search::<_, _, 2, 3>(fixed, moving, options, Affine2::inverse)
}

// Stable Rust needs the augmented row length C = D + 1 separately.
fn search<P, A, const D: usize, const C: usize>(
    fixed: &[P],
    moving: &[P],
    options: Options,
    inverse: impl Fn(A) -> Result<A>,
) -> Result<Fit<A>>
where
    P: Copy + Into<[f64; D]> + Transform<Map = A>,
    A: Copy + From<[[f64; C]; D]>,
{
    if fixed.is_empty() || moving.is_empty() {
        return Err(ImageError::Extent);
    }
    if !valid(fixed)
        || !valid(moving)
        || options.iterations == 0
        || options.shrink >= 1.
        || [
            options.linear_step,
            options.translation_step,
            options.minimum,
            options.shrink,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
    {
        return Err(ImageError::Kernel);
    }
    let mean = |p: &[P], i: usize| p.iter().map(|&v| v.into()[i]).sum::<f64>() / p.len() as f64;
    let mut forward = [[0.; C]; D];
    for (i, r) in forward.iter_mut().enumerate() {
        r[i] = 1.;
        r[D] = mean(moving, i) - mean(fixed, i);
    }
    let mut work = filled(fixed.len(), fixed[0])?;
    let mut matcher = Matcher::new(moving.len(), fixed.len())?;
    let mut score = |rows| {
        let map = A::from(rows);
        for (dst, &p) in work.iter_mut().zip(fixed) {
            *dst = p;
            dst.transform_in_place(map);
        }
        matcher.score(moving, &work)
    };
    let mut best = score(forward)?;
    let (mut linear, mut shift) = (options.linear_step, options.translation_step);
    let mut iterations = 0;
    while iterations < options.iterations && linear.max(shift) > options.minimum {
        let mut improved = false;
        for k in 0..D * C {
            let (i, j, step) = if k < D * D {
                (k / D, k % D, linear)
            } else {
                (k - D * D, D, shift)
            };
            for delta in [step, -step] {
                let mut candidate = forward;
                candidate[i][j] += delta;
                let d = score(candidate)?;
                if d < best {
                    best = d;
                    forward = candidate;
                    improved = true;
                }
            }
        }
        if !improved {
            linear *= options.shrink;
            shift *= options.shrink;
        }
        iterations += 1;
    }
    let forward = A::from(forward);
    Ok(Fit {
        forward,
        inverse: inverse(forward)?,
        distance: best,
        iterations,
        converged: linear.max(shift) <= options.minimum,
    })
}

/// Fit the integer XY translation that aligns a moving plane to a fixed plane.
/// Return `[dx, dy]` without moving any pixels. A feature one pixel farther
/// right in the moving plane needs a shift of `[-1, 0]`. To resample it
/// on the fixed grid, read the moving plane at `(x - dx, y - dy)`.
///
/// The score is mean squared error over sampled pixels in the overlap.
/// Ties prefer the smallest dy and then the smallest dx.
///
/// # Arguments
///
/// * `fixed` — Contiguous reference plane at the origin, in YX order.
/// * `moving` — Contiguous plane at the origin with the same shape as `fixed`.
/// * `radius` — Maximum absolute displacement in pixels on each axis.
/// * `fraction` — Sampling fraction per axis in (0, 1]. Use 1 for every overlapping pixel.
pub fn fit_plane_translation(
    fixed: View<f32, 2>,
    moving: View<f32, 2>,
    radius: i32,
    fraction: f64,
) -> Result<[i32; 2]> {
    if fixed.shape() != moving.shape() {
        return Err(ImageError::Layout);
    }
    let [h, w] = fixed.shape().local_extents()?;
    let fixed = fixed.into_packed()?;
    let moving = moving.into_packed()?;
    if radius < 0 || !(fraction > 0. && fraction <= 1.) {
        return Err(ImageError::Kernel);
    }
    let step = (1. / fraction.max(1e-6)).round_ties_even() as usize;
    let mut best = f64::INFINITY;
    let mut result = [0, 0];
    let ry = (h - 1).min(radius as usize) as i32;
    let rx = (w - 1).min(radius as usize) as i32;
    for dy in -ry..=ry {
        for dx in -rx..=rx {
            let (mut total, mut count) = (0., 0usize);
            for y in (0..h).step_by(step) {
                let Some(v) = y.checked_add_signed(-dy as isize).filter(|&v| v < h) else {
                    continue;
                };
                for x in (0..w).step_by(step) {
                    let Some(u) = x.checked_add_signed(-dx as isize).filter(|&u| u < w) else {
                        continue;
                    };
                    let diff = f64::from(fixed[y * w + x]) - f64::from(moving[v * w + u]);
                    total += diff * diff;
                    count += 1;
                }
            }
            if count != 0 && total / (count as f64) < best {
                best = total / count as f64;
                result = [dx, dy];
            }
        }
    }
    Ok(result)
}

/// Input and target XY coordinates of one correspondence.
pub type Match2 = (Point2<f64>, Point2<f64>);
/// Affine fit to a set of planar correspondences.
pub struct Fit2 {
    /// Map from the first point of each correspondence to the second.
    pub transform: Affine2,
    /// Number of inlier correspondences.
    pub count: usize,
    /// Residual error for the accepted correspondences.
    pub error: f64,
}

// Two passes avoid the sensitivity of the cross terms to incremental
// mean rounding. No need to materialize the inlier set.
fn fit2(points: impl Iterator<Item = Match2> + Clone) -> Option<Affine2> {
    let mut mean = [0.; 4];
    let mut n = 0.;
    for (Point2 { x, y }, Point2 { x: u, y: v }) in points.clone() {
        n += 1.;
        for (sum, value) in mean.iter_mut().zip([x, y, u, v]) {
            *sum += value;
        }
    }
    if n < 3. {
        return None;
    }
    let mean = mean.map(|v| v / n);
    let mut cov = [[0.; 4]; 2];
    for (Point2 { x, y }, Point2 { x: u, y: v }) in points {
        let p = [x, y, u, v];
        let delta = std::array::from_fn::<_, 4, _>(|i| p[i] - mean[i]);
        for i in 0..2 {
            for j in 0..4 {
                cov[i][j] += delta[i] * delta[j];
            }
        }
    }
    let [[a, b, _, _], [_, c, _, _]] = cov;
    let det = a * c - b * b;
    if !det.is_finite() || det <= f64::EPSILON * a * c {
        return None;
    }
    Some(Affine2::from_rows([2, 3].map(|i| {
        let x = (c * cov[0][i] - b * cov[1][i]) / det;
        let y = (a * cov[1][i] - b * cov[0][i]) / det;
        [x, y, mean[i] - x * mean[0] - y * mean[1]]
    })))
}
/// Fit a planar affine model using caller-selected triples. Return None if no model qualifies.
///
/// # Arguments
///
/// * `matches` — Source and target XY pairs in correspondence order.
/// * `draws` — Triples of correspondence indices defining candidate affine fits.
/// * `max_error` — Maximum fit error for an inlier in coordinate units.
/// * `min_ratio` — Minimum fraction of inliers required to accept a fit.
pub fn register_plane_ransac(
    matches: &[Match2],
    draws: &[[usize; 3]],
    max_error: f64,
    min_ratio: f64,
) -> Result<Option<Fit2>> {
    if draws.is_empty()
        || !max_error.is_finite()
        || max_error < 0.
        || !(min_ratio > 0. && min_ratio <= 1.)
    {
        return Err(ImageError::Kernel);
    }
    if matches.len() < 3 {
        return Ok(None);
    }
    if draws
        .iter()
        .any(|&[i, j, k]| i == j || j == k || i == k || i.max(j).max(k) >= matches.len())
    {
        return Err(ImageError::Bounds);
    }
    let mut best: Option<Fit2> = None;
    let error = |rows: Affine2, (src, dst): Match2| {
        let p = rows.transform(src);
        (p.x - dst.x).hypot(p.y - dst.y)
    };
    for &draw in draws {
        let Some(rows) = fit2(draw.into_iter().map(|i| matches[i])) else {
            continue;
        };
        let (mut count, mut total) = (0, 0.);
        for &pair in matches {
            let d = error(rows, pair);
            if d <= max_error {
                count += 1;
                total += d;
            }
        }
        if count < 3 || count as f64 / (matches.len() as f64) < min_ratio {
            continue;
        }
        let score = total / count as f64;
        if best
            .as_ref()
            .is_none_or(|b| count > b.count || (count == b.count && score < b.error))
        {
            best = Some(Fit2 {
                transform: rows,
                count,
                error: score,
            });
        }
    }
    if let Some(b) = &mut best {
        let inliers = matches
            .iter()
            .copied()
            .filter(|&p| error(b.transform, p) <= max_error);
        if let Some(rows) = fit2(inliers) {
            b.transform = rows;
        }
    }
    Ok(best)
}
