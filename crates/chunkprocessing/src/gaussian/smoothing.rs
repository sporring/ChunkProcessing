use super::{AnalysisSample, Boundary};
use crate::{region::Result, Gaussian, ImageError, Scalar, View, ViewMut};

/// Override the boundary on a dense ZYX Float64 plan with truncating stores.
/// Use [Gaussian::apply] for the plan's own boundary and any arithmetic settings.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `plan` — Gaussian coefficients and active axes for this shape.
/// * `boundary` — Boundary convention for samples outside the image.
/// * `cval` — Exterior sample used by constant extension.
/// * `work` — At least `plan.workspace_len(src.shape())?` elements of the sample type.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn gaussian_with_boundary_into<T: Scalar>(
    src: View<T, 3>,
    plan: &Gaussian,
    boundary: Boundary,
    cval: f64,
    work: &mut [T],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    gaussian_passes(src, plan, boundary, (boundary.fill(cval), None), work, dst)
}

/// One sampled first partial with smoothing on the other active axes.
/// Consume the plan to reuse its tap storage for the odd weights.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `plan` — Gaussian coefficients and active axes for this shape.
/// * `boundary` — Use `Boundary::Reflect` or `Boundary::Nearest`.
/// * `(axis, sigma)` — ZYX axis number and its original scale in samples. Zero is
///   accepted only for an inactive axis and skips that pass.
/// * `work` — At least `plan.workspace_len(src.shape())?` elements of the sample type.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn gaussian_partial_into<T: AnalysisSample>(
    src: View<T, 3>,
    mut plan: Gaussian,
    boundary: Boundary,
    (axis, sigma): (usize, f64),
    work: &mut [T],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    if !matches!(boundary, Boundary::Reflect | Boundary::Nearest)
        || axis >= 3
        || !sigma.is_finite()
        || sigma < 0.
    {
        return Err(ImageError::Kernel);
    }
    let k = &mut plan.weights[axis];
    if k.is_empty() != (sigma == 0.) {
        return Err(ImageError::Kernel);
    }
    let r = k.len() / 2;
    for (i, v) in k[..r].iter_mut().enumerate() {
        *v = *v * (r - i) as f64 / (sigma * sigma);
        if !v.is_finite() {
            return Err(ImageError::Kernel);
        }
    }
    gaussian_passes(src, &plan, boundary, (0., Some(axis)), work, dst)
}

// CPU numerics: positive slope gives a positive result, farthest pair first.
// Both modes supplied here always resolve a physical index.
pub(crate) fn odd_x<T: Scalar>(weights: &[f64], boundary: Boundary, line: &[T], out: &mut [T]) {
    let n = line.len();
    let r = weights.len();
    let left = r.min(n);
    let right = n.saturating_sub(r).max(left);
    for x in (0..left).chain(right..n) {
        let mut sum = 0.;
        let get = |d| line[boundary.offset(x, d, n).unwrap()].into();
        for (i, &wt) in weights.iter().enumerate() {
            let d = (r - i) as i64;
            sum = wt.mul_add(get(d) - get(-d), sum);
        }
        out[x] = T::truncate(sum);
    }
    odd_runs(weights, &mut out[left..right], |d, x| {
        (&line[r + x - d..], &line[r + x + d..])
    });
}

// CPU tuning: share the contiguous pair differences between X, Y and Z.
// The first and last X samples use the selected boundary independently.
#[inline]
fn odd_runs<'a, T: Scalar + 'a>(
    weights: &[f64],
    out: &mut [T],
    spans: impl Fn(usize, usize) -> (&'a [T], &'a [T]),
) {
    for (block, chunk) in out.chunks_mut(64).enumerate() {
        let mut sums = [0.; 64];
        for (i, &wt) in weights.iter().enumerate() {
            let (lo, hi) = spans(weights.len() - i, 64 * block);
            for ((sum, &a), &b) in sums[..chunk.len()]
                .iter_mut()
                .zip(&lo[..chunk.len()])
                .zip(&hi[..chunk.len()])
            {
                *sum = wt.mul_add(b.into() - a.into(), *sum);
            }
        }
        for (v, sum) in chunk.iter_mut().zip(sums) {
            *v = T::truncate(sum);
        }
    }
}

pub(crate) fn odd_columns<T: Scalar>(
    weights: &[f64],
    boundary: Boundary,
    src: &[T],
    pos: usize,
    out: &mut [T],
) {
    let stride = out.len();
    let len = src.len() / stride;
    let r = weights.len();
    let span = |q: usize, x| &src[q * stride + x..];
    if pos >= r && r < len - pos {
        odd_runs(weights, out, |d, x| (span(pos - d, x), span(pos + d, x)));
    } else {
        odd_runs(weights, out, |d, x| {
            let at = |delta| span(boundary.offset(pos, delta, len).unwrap(), x);
            (at(-(d as i64)), at(d as i64))
        });
    }
}

fn gaussian_passes<T: Scalar>(
    src: View<T, 3>,
    plan: &Gaussian,
    boundary: Boundary,
    (cval, derivative): (f64, Option<usize>),
    work: &mut [T],
    mut dst: ViewMut<T, 3>,
) -> Result<()> {
    if !plan.options.dense_compatible() || !cval.is_finite() {
        return Err(ImageError::Kernel);
    }
    let domain = src.shape();
    if boundary == Boundary::Reflect
        && plan.options.boundary == crate::Boundary::Reflect
        && derivative.is_none()
    {
        // Keep the dense layout contract while forwarding the original views.
        if src.packed(src.region()).is_none() || dst.packed_mut(dst.region()).is_none() {
            return Err(ImageError::Layout);
        }
        return plan.apply(src, work, dst);
    }
    let shape = domain.extents().map(|v| v as usize);
    let dst = dst.packed_for(domain)?;
    let src = src.into_packed()?;
    let work = work
        .get_mut(..plan.workspace_len(domain)?)
        .ok_or(ImageError::Workspace)?;
    let column = |axis: usize, src: &[T], pos: usize, out: &mut [T]| {
        let k = &plan.weights[axis];
        if derivative == Some(axis) {
            odd_columns(&k[..k.len() / 2], boundary, src, pos, out);
        } else {
            columns(k, boundary, cval, src, pos, out);
        }
    };
    let row = |x: &[f64], line: &[T], out: &mut [T]| {
        if derivative == Some(2) {
            odd_x(&x[..x.len() / 2], boundary, line, out);
        } else {
            smooth_x(x, boundary, cval, line, out);
        }
    };
    plane_passes(shape, src, dst, work, plan, column, row);
    Ok(())
}

// The caller has checked the dense image lengths and reserved one plane
// per intermediate pass. Keep order and scratch reuse common to both policies.
pub(super) fn plane_passes<T: Scalar>(
    shape: [usize; 3],
    src: &[T],
    dst: &mut [T],
    work: &mut [T],
    plan: &Gaussian,
    column: impl Fn(usize, &[T], usize, &mut [T]),
    row_pass: impl Fn(&[f64], &[T], &mut [T]),
) {
    let w = shape[2];
    let area = shape[1] * shape[2];
    let [z, y, x] = &plan.weights;
    for (p, out) in dst.chunks_exact_mut(area).enumerate() {
        let mut plane = &src[p * area..(p + 1) * area];
        let mut scratch = &mut *work;
        if !z.is_empty() {
            if y.is_empty() && x.is_empty() {
                column(0, src, p, out);
                continue;
            }
            let (tmp, next) = scratch.split_at_mut(area);
            column(0, src, p, tmp);
            plane = tmp;
            scratch = next;
        }
        if !y.is_empty() {
            if x.is_empty() {
                for (i, row) in out.chunks_exact_mut(w).enumerate() {
                    column(1, plane, i, row);
                }
                continue;
            }
            for (i, row) in scratch.chunks_exact_mut(w).enumerate() {
                column(1, plane, i, row);
            }
            plane = scratch;
        }
        if !x.is_empty() {
            for (line, row) in plane.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
                row_pass(x, line, row);
            }
        } else {
            out.copy_from_slice(plane);
        }
    }
}

// CPU numerics: center then symmetric pairs, farthest first. Typed store per pass.
// CPU tuning: share the contiguous interior loop with the reflected path.
pub(crate) fn smooth_x<T: Scalar, U: Scalar>(
    k: &[f64],
    boundary: Boundary,
    cval: f64,
    src: &[T],
    out: &mut [U],
) {
    let r = k.len() / 2;
    let n = src.len();
    let left = r.min(n);
    let right = n.saturating_sub(r).max(left);
    super::reflect_forward(
        k,
        &mut out[left..right],
        |x| &src[r + x..],
        |d, x| {
            let p = r + x;
            (&src[p - d..], &src[p + d..])
        },
    );
    for x in (0..left).chain(right..n) {
        out[x] = smooth_edge(k, boundary, cval, src, x);
    }
}

fn smooth_edge<T: Scalar, U: Scalar>(
    k: &[f64],
    boundary: Boundary,
    cval: f64,
    src: &[T],
    x: usize,
) -> U {
    let r = k.len() / 2;
    let mut sum = k[r].mul_add(src[x].into(), 0.);
    let get = |shift| {
        boundary
            .offset(x, shift, src.len())
            .map_or(cval, |q| src[q].into())
    };
    for (i, &wt) in k[..r].iter().enumerate() {
        let d = (r - i) as i64;
        sum = wt.mul_add(get(-d) + get(d), sum);
    }
    U::truncate(sum)
}

// Caller has checked that the radius is at most the axis length.
#[inline]
pub(super) fn periodic_columns<'a, T: Scalar + 'a, U: Scalar>(
    k: &[f64],
    pos: usize,
    len: usize,
    out: &mut [U],
    span: impl Fn(usize, usize) -> &'a [T],
) {
    // At most one crossing. Avoid division in the two edge bands.
    super::reflect_forward(
        k,
        out,
        |x| span(pos, x),
        |d, x| {
            let a = if d <= pos { pos - d } else { len - (d - pos) };
            let b = if d < len - pos {
                pos + d
            } else {
                d - (len - pos)
            };
            (span(a, x), span(b, x))
        },
    );
}

// One Z plane or Y row. Resolve missing constant spans outside the interior loop.
pub(crate) fn columns<T: Scalar, U: Scalar>(
    k: &[f64],
    boundary: Boundary,
    cval: f64,
    src: &[T],
    pos: usize,
    out: &mut [U],
) {
    const BLOCK: usize = 64;
    let r = k.len() / 2;
    let stride = out.len();
    let len = src.len() / stride;
    // CPU tuning: classify the entire Y row or Z plane once. Interior
    // taps are direct spans, independent of the exterior rule.
    let span = |q: usize, x: usize| &src[q * stride + x..];
    if pos >= r && r < len - pos {
        return super::reflect_forward(
            k,
            out,
            |x| span(pos, x),
            |d, x| (span(pos - d, x), span(pos + d, x)),
        );
    }
    if boundary == Boundary::Periodic && r <= len {
        return periodic_columns(k, pos, len, out, span);
    }
    for (block, chunk) in out.chunks_mut(BLOCK).enumerate() {
        let span = |q: usize| &src[q * stride + block * BLOCK..][..chunk.len()];
        let mut acc = [0.; BLOCK];
        let sums = &mut acc[..chunk.len()];
        for (sum, &v) in sums.iter_mut().zip(span(pos)) {
            *sum = k[r].mul_add(v.into(), 0.);
        }
        for (i, &wt) in k[..r].iter().enumerate() {
            let d = (r - i) as i64;
            let get = |shift| boundary.offset(pos, shift, len).map(span);
            match (get(-d), get(d)) {
                (Some(a), Some(b)) => {
                    for ((sum, &u), &v) in sums.iter_mut().zip(a).zip(b) {
                        *sum = wt.mul_add(u.into() + v.into(), *sum);
                    }
                }
                (Some(a), None) | (None, Some(a)) => {
                    for (sum, &v) in sums.iter_mut().zip(a) {
                        *sum = wt.mul_add(v.into() + cval, *sum);
                    }
                }
                (None, None) => {
                    for sum in &mut *sums {
                        *sum = wt.mul_add(cval + cval, *sum);
                    }
                }
            }
        }
        for (v, &sum) in chunk.iter_mut().zip(sums.iter()) {
            *v = U::truncate(sum);
        }
    }
}

/// Arbitrary pass order and per-axis modes. Borrow the original input on the first
/// pass. Preserve one input line before replacing it on later passes.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `plan` — Gaussian coefficients and active axes for this shape.
/// * `passes` — Axis and boundary pairs in execution order.
/// * `cval` — Exterior sample used by constant extension.
/// * `work` — Reusable line storage. Reserve at least the longest input axis in elements.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn gaussian_lines_into<T: Scalar, U: Scalar>(
    src: View<T, 3>,
    plan: &Gaussian,
    passes: [(usize, Boundary); 3],
    cval: f64,
    work: &mut [U],
    dst: ViewMut<U, 3>,
) -> Result<()> {
    let shape = src.shape().extents().map(|v| v as usize);
    let dst = dst.packed_for(src.shape())?;
    let src = src.into_packed()?;
    let n = src.len();
    if !plan.options.dense_compatible() || !cval.is_finite() {
        return Err(ImageError::Kernel);
    }
    let mut axes = passes.map(|p| p.0);
    axes.sort_unstable();
    if axes != [0, 1, 2] {
        return Err(ImageError::Axis);
    }
    if work.len() < *shape.iter().max().unwrap() {
        return Err(ImageError::Workspace);
    }
    let mut first = true;
    for (axis, boundary) in passes {
        let cval = boundary.fill(cval);
        let k = &plan.weights[axis];
        if k.is_empty() {
            continue;
        }
        let r = k.len() / 2;
        let length = shape[axis];
        let stride = shape[axis + 1..].iter().product::<usize>();
        let line = &mut work[..length];
        // CPU tuning: contiguous blocks for the first strided pass, directly
        // from the original scalar type. Later passes must read before replacing.
        if first && stride > 1 {
            let group = length * stride;
            for (input, output) in src.chunks_exact(group).zip(dst.chunks_exact_mut(group)) {
                for (pos, row) in output.chunks_exact_mut(stride).enumerate() {
                    columns(k, boundary, cval, input, pos, row);
                }
            }
        } else {
            for base in (0..n).step_by(length * stride) {
                for j in base..base + stride {
                    if first {
                        smooth_x(
                            k,
                            boundary,
                            cval,
                            &src[j..j + length],
                            &mut dst[j..j + length],
                        );
                        continue;
                    }
                    for (i, v) in line.iter_mut().enumerate() {
                        *v = dst[j + i * stride];
                    }
                    if stride == 1 {
                        smooth_x(k, boundary, cval, line, &mut dst[j..j + length]);
                        continue;
                    }
                    // CPU numerics: match smooth_x, including farthest pair first.
                    let left = r.min(length);
                    let right = length.saturating_sub(r).max(left);
                    for i in (0..left).chain(right..length) {
                        dst[j + i * stride] = smooth_edge(k, boundary, cval, line, i);
                    }
                    let mut block = [U::default(); 64];
                    for i in (left..right).step_by(block.len()) {
                        let chunk = &mut block[..(right - i).min(64)];
                        super::reflect_forward(
                            k,
                            chunk,
                            |x| &line[i + x..],
                            |d, x| (&line[i + x - d..], &line[i + x + d..]),
                        );
                        for (t, &v) in chunk.iter().enumerate() {
                            dst[j + (i + t) * stride] = v;
                        }
                    }
                }
            }
        }
        first = false;
    }
    if first {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = U::truncate(v.into());
        }
    }
    Ok(())
}
