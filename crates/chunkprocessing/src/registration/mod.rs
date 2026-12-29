//! Point-set registration and pairwise section alignment.
use crate::{region::Result, types::filled, ImageError, View};

/// Cartesian point ordered X, Y, Z.
pub type Point = [f64; 3];
/// Three rows of linear coefficients followed by a translation column.
pub type Affine = [[f64; 4]; 3];
fn distance(a: Point, b: Point, units: Point) -> f64 {
    let [x, y, z] = std::array::from_fn(|i| (a[i] - b[i]) * units[i]);
    (x * x + y * y + z * z).sqrt()
}
fn valid(points: &[Point]) -> bool {
    points.iter().flatten().all(|v| v.is_finite())
}

/// Write the square matrix of pairwise distances with per-axis unit scales.
///
/// # Arguments
///
/// * `points` — XYZ positions in matrix row order.
/// * `units` — Distance scale for each of X, Y and Z.
/// * `dst` — Square row-major distance matrix, one row and column per point.
pub fn distances_into(points: &[Point], units: Point, dst: &mut [f64]) -> Result<()> {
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
    fn score(&mut self, a: &[Point], b: &[Point]) -> Result<f64> {
        match self {
            Self::Equal(nodes) => hungarian(a, b, nodes),
            Self::Unequal { pairs, left, right } => {
                left.fill(1. / a.len() as f64);
                right.fill(1. / b.len() as f64);
                for (i, &p) in a.iter().enumerate() {
                    for (j, &q) in b.iter().enumerate() {
                        let d = distance(p, q, [1.; 3]);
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
fn hungarian(a: &[Point], b: &[Point], nodes: &mut [Vertex]) -> Result<f64> {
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
                    distance(a[i - 1], b[j - 1], [1.; 3]) - nodes[i].row_price - nodes[j].col_price;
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
pub fn matching_distance(a: &[Point], b: &[Point]) -> Result<f64> {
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

/// Transform an XYZ point using the supplied affine mapping.
///
/// # Arguments
///
/// * `rows` — Three affine rows acting on XYZ, with a final translation column.
/// * `[x, y, z]` — Coordinates of one point, in XYZ order.
pub fn transform(rows: Affine, [x, y, z]: Point) -> Point {
    rows.map(|[a, b, c, t]| a * x + b * y + c * z + t)
}
/// Invert the linear part and translation, rejecting singular maps.
///
/// # Arguments
///
/// * `rows` — Three affine rows acting on XYZ, with a final translation column.
pub fn inverse(rows: Affine) -> Result<Affine> {
    let [[a, b, c, x], [d, e, f, y], [g, h, i, z]] = rows;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det == 0. || !det.is_finite() {
        return Err(ImageError::Kernel);
    }
    let result = [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ]
    .map(|r| {
        let [u, v, w] = r.map(|t| t / det);
        [u, v, w, -(u * x + v * y + w * z)]
    });
    if !result.iter().flatten().all(|v| v.is_finite()) {
        return Err(ImageError::Kernel);
    }
    Ok(result)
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
pub struct Fit {
    /// Affine mapping from fixed to moving coordinates.
    pub forward: Affine,
    /// Inverse affine map back to fixed coordinates.
    pub inverse: Affine,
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
pub fn register(fixed: &[Point], moving: &[Point], options: Options) -> Result<Fit> {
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
    let mean = |p: &[Point], i: usize| p.iter().map(|v| v[i]).sum::<f64>() / p.len() as f64;
    let mut forward = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];
    for (i, r) in forward.iter_mut().enumerate() {
        r[3] = mean(moving, i) - mean(fixed, i);
    }
    let mut work = filled(fixed.len(), [0.; 3])?;
    let mut matcher = Matcher::new(moving.len(), fixed.len())?;
    let mut score = |rows| {
        for (dst, &p) in work.iter_mut().zip(fixed) {
            *dst = transform(rows, p);
        }
        matcher.score(moving, &work)
    };
    let mut best = score(forward)?;
    let (mut linear, mut shift) = (options.linear_step, options.translation_step);
    let mut iterations = 0;
    while iterations < options.iterations && linear.max(shift) > options.minimum {
        let mut improved = false;
        for k in 0..12 {
            let (i, j, step) = if k < 9 {
                (k / 3, k % 3, linear)
            } else {
                (k - 9, 3, shift)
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
    Ok(Fit {
        forward,
        inverse: inverse(forward)?,
        distance: best,
        iterations,
        converged: linear.max(shift) <= options.minimum,
    })
}

/// Estimate an integer XY translation from a bounded search over two sections.
///
/// # Arguments
///
/// * `fixed` — Contiguous reference plane at the origin, in YX order.
/// * `moving` — Contiguous plane at the origin with the same shape as `fixed`.
/// * `radius` — Maximum absolute displacement in pixels on each axis.
/// * `fraction` — Sampling fraction in (0, 1]. One tests every overlapping pixel.
pub fn slice_shift(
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
pub type Match2 = ([f64; 2], [f64; 2]);
/// Affine fit to a set of planar correspondences.
pub struct Fit2 {
    /// Two affine rows with translation in the last column.
    pub rows: [[f64; 3]; 2],
    /// Number of inlier correspondences.
    pub count: usize,
    /// Residual error for the accepted correspondences.
    pub error: f64,
}

// Two passes avoid the sensitivity of the cross terms to incremental
// mean rounding. No need to materialize the inlier set.
fn fit2(points: impl Iterator<Item = Match2> + Clone) -> Option<[[f64; 3]; 2]> {
    let mut mean = [0.; 4];
    let mut n = 0.;
    for ([x, y], [u, v]) in points.clone() {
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
    for ([x, y], [u, v]) in points {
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
    Some([2, 3].map(|i| {
        let x = (c * cov[0][i] - b * cov[1][i]) / det;
        let y = (a * cov[1][i] - b * cov[0][i]) / det;
        [x, y, mean[i] - x * mean[0] - y * mean[1]]
    }))
}
/// Fit a planar affine model using caller-selected triples. Return None if no model qualifies.
///
/// # Arguments
///
/// * `matches` — Source and target XY pairs in correspondence order.
/// * `draws` — Triples of correspondence indices defining candidate affine fits.
/// * `max_error` — Maximum fit error for an inlier in coordinate units.
/// * `min_ratio` — Minimum fraction of inliers required to accept a fit.
pub fn ransac_2d(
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
    let error = |rows: [[f64; 3]; 2], ([x, y], [u, v]): Match2| {
        let [a, b] = rows.map(|[a, b, c]| a * x + b * y + c);
        (a - u).hypot(b - v)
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
                rows,
                count,
                error: score,
            });
        }
    }
    if let Some(b) = &mut best {
        let inliers = matches
            .iter()
            .copied()
            .filter(|&p| error(b.rows, p) <= max_error);
        if let Some(rows) = fit2(inliers) {
            b.rows = rows;
        }
    }
    Ok(best)
}
