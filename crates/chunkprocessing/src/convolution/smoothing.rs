use crate::Boundary;
use crate::{region::Result, Gaussian, ImageError, Scalar, View, ViewMut};

// CPU numerics: positive slope gives a positive result, farthest pair first.
// Constant extension contributes the fill for each missing half of a pair.
pub(crate) fn odd_x<T: Scalar, U: Scalar>(
    weights: &[f64],
    boundary: Boundary,
    line: &[T],
    out: &mut [U],
) {
    let n = line.len();
    let r = weights.len();
    let left = r.min(n);
    let right = n.saturating_sub(r).max(left);
    for x in (0..left).chain(right..n) {
        let mut sum = 0.;
        let get = |d| {
            boundary
                .offset(x, d, n)
                .map_or_else(|| boundary.fill(), |q| line[q].into())
        };
        for (i, &wt) in weights.iter().enumerate() {
            let d = (r - i) as i64;
            sum = wt.mul_add(get(d) - get(-d), sum);
        }
        out[x] = U::truncate(sum);
    }
    odd_runs(weights, &mut out[left..right], |d, x| {
        (&line[r + x - d..], &line[r + x + d..])
    });
}

// CPU tuning: share the contiguous pair differences between X, Y and Z.
// The first and last X samples use the selected boundary independently.
#[inline]
fn odd_runs<'a, T: Scalar + 'a, U: Scalar>(
    weights: &[f64],
    out: &mut [U],
    spans: impl Fn(usize, usize) -> (&'a [T], &'a [T]),
) {
    super::fma_run(
        super::float32::<T>() && super::float32::<U>(),
        #[inline(always)]
        || {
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
                    *v = U::truncate(sum);
                }
            }
        },
    );
}

pub(crate) fn odd_columns<T: Scalar, U: Scalar>(
    weights: &[f64],
    boundary: Boundary,
    src: &[T],
    pos: usize,
    out: &mut [U],
) {
    let stride = out.len();
    let len = src.len() / stride;
    let r = weights.len();
    let span = |q: usize, x| &src[q * stride + x..];
    if pos >= r && r < len - pos {
        odd_runs(weights, out, |d, x| (span(pos - d, x), span(pos + d, x)));
    } else if let Boundary::Constant(fill) = boundary {
        super::fma_run(
            super::float32::<T>() && super::float32::<U>(),
            #[inline(always)]
            || {
                for (block, chunk) in out.chunks_mut(64).enumerate() {
                    let mut sums = [0.; 64];
                    for (i, &wt) in weights.iter().enumerate() {
                        let d = (r - i) as i64;
                        let lo = boundary.offset(pos, -d, len).map(|p| span(p, 64 * block));
                        let hi = boundary.offset(pos, d, len).map(|p| span(p, 64 * block));
                        for (j, sum) in sums[..chunk.len()].iter_mut().enumerate() {
                            let sample = |row: Option<&[T]>| row.map_or(fill, |v| v[j].into());
                            *sum = wt.mul_add(sample(hi) - sample(lo), *sum);
                        }
                    }
                    for (v, sum) in chunk.iter_mut().zip(sums) {
                        *v = U::truncate(sum);
                    }
                }
            },
        );
    } else {
        odd_runs(weights, out, |d, x| {
            let at = |delta| span(boundary.offset(pos, delta, len).unwrap(), x);
            (at(-(d as i64)), at(d as i64))
        });
    }
}

pub(crate) fn gaussian_passes<T: Scalar, U: Scalar>(
    src: View<T, 3>,
    plan: &Gaussian,
    derivative: Option<usize>,
    work: &mut [U],
    dst: ViewMut<U, 3>,
) -> Result<()> {
    if !plan.numerics.dense_compatible() || plan.boundaries.iter().any(|b| b.validate().is_err()) {
        return Err(ImageError::Kernel);
    }
    let domain = src.shape();
    let shape = domain.extents().map(|v| v as usize);
    let dst = dst.packed_for(domain)?;
    let src = src.into_packed()?;
    let work = work
        .get_mut(..plan.required_workspace(domain)?)
        .ok_or(ImageError::Workspace)?;
    if plan.is_identity() {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = U::truncate(v.into());
        }
    } else {
        plane_passes(shape, src, dst, work, plan, &Standard { plan, derivative });
    }
    Ok(())
}

// The first active axis reads the original sample type. Subsequent axes
// borrow output-typed planes. Monomorphize both without a conversion image.
pub(super) trait PlaneFilter<S, D> {
    fn column(&self, axis: usize, src: &[S], pos: usize, out: &mut [D]);
    fn row(&self, line: &[S], out: &mut [D]);
}

struct Standard<'a> {
    plan: &'a Gaussian,
    derivative: Option<usize>,
}

impl<S: Scalar, D: Scalar> PlaneFilter<S, D> for Standard<'_> {
    fn column(&self, axis: usize, src: &[S], pos: usize, out: &mut [D]) {
        let k = &self.plan.weights[axis];
        let boundary = self.plan.boundaries[axis];
        if self.derivative == Some(axis) {
            odd_columns(&k[..k.len() / 2], boundary, src, pos, out);
        } else {
            columns(k, boundary, boundary.fill(), src, pos, out);
        }
    }

    fn row(&self, line: &[S], out: &mut [D]) {
        let x = &self.plan.weights[2];
        let boundary = self.plan.boundaries[2];
        if self.derivative == Some(2) {
            odd_x(&x[..x.len() / 2], boundary, line, out);
        } else {
            smooth_x(x, boundary, boundary.fill(), line, out);
        }
    }
}

// The caller has checked the dense lengths, skipped identity and reserved
// one plane per intermediate pass. Resolve the source type outside the rows.
pub(super) fn plane_passes<S, D>(
    shape: [usize; 3],
    src: &[S],
    dst: &mut [D],
    work: &mut [D],
    plan: &Gaussian,
    filter: &(impl PlaneFilter<S, D> + PlaneFilter<D, D>),
) {
    let [_, h, w] = shape;
    let area = h * w;
    let [z, y, x] = &plan.weights;
    for (p, out) in dst.chunks_exact_mut(area).enumerate() {
        if z.is_empty() {
            xy(&src[p * area..(p + 1) * area], out, work, w, plan, filter);
        } else if y.is_empty() && x.is_empty() {
            filter.column(0, src, p, out);
        } else {
            let (tmp, rest) = work.split_at_mut(area);
            filter.column(0, src, p, tmp);
            xy(tmp, out, rest, w, plan, filter);
        }
    }
}

#[inline]
fn xy<S, D>(
    plane: &[S],
    out: &mut [D],
    work: &mut [D],
    w: usize,
    plan: &Gaussian,
    filter: &(impl PlaneFilter<S, D> + PlaneFilter<D, D>),
) {
    if plan.weights[1].is_empty() {
        for (line, row) in plane.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
            filter.row(line, row);
        }
    } else {
        let last = plan.weights[2].is_empty();
        let target = if last { &mut *out } else { &mut *work };
        for (i, row) in target.chunks_exact_mut(w).enumerate() {
            filter.column(1, plane, i, row);
        }
        if !last {
            for (line, row) in work.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
                filter.row(line, row);
            }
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
    super::fma_run(
        super::float32::<T>() && super::float32::<U>(),
        #[inline(always)]
        || {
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
        },
    );
}

/// Smooth along the requested axes in order using one temporary output line.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `plan` — Prepared YX or ZYX Gaussian with Float64 accumulation and truncating stores.
/// * `axes` — A permutation of array axes (YX or ZYX) in execution order. Each axis uses its prepared boundary.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn gaussian_lines_into<T: Scalar, U: Scalar, const D: usize>(
    src: View<T, D>,
    plan: &Gaussian,
    axes: [usize; D],
    dst: ViewMut<U, D>,
) -> Result<()> {
    dst.check_packed(src.shape())?;
    src.into_packed()?;
    let n = *src.shape().local_extents()?.iter().max().unwrap();
    let mut work = crate::types::filled(n, Default::default())?;
    gaussian_lines_with_workspace_into(src, plan, axes, &mut work, dst)
}

/// Smooth in the requested axis order with the prepared boundary rules.
/// Borrow the original input on the first
/// pass. Preserve one input line before replacing it on later passes.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `plan` — Prepared YX or ZYX Gaussian with Float64 accumulation and truncating stores.
/// * `axes` — A permutation of array axes (YX or ZYX) in execution order. Each axis uses its prepared boundary.
/// * `work` — Reusable line storage. Reserve at least the longest input axis in elements.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn gaussian_lines_with_workspace_into<T: Scalar, U: Scalar, const D: usize>(
    src: View<T, D>,
    plan: &Gaussian,
    axes: [usize; D],
    work: &mut [U],
    dst: ViewMut<U, D>,
) -> Result<()> {
    if D == 2 && !plan.weights[0].is_empty() {
        return Err(ImageError::Axis);
    }
    let axes = crate::region::spatial_order(axes)?;
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    let shape = src.shape().extents().map(|v| v as usize);
    let dst = dst.packed_for(src.shape())?;
    let src = src.into_packed()?;
    let n = src.len();
    if !plan.numerics.dense_compatible() || plan.boundaries.iter().any(|b| b.validate().is_err()) {
        return Err(ImageError::Kernel);
    }
    let mut sorted = axes;
    sorted.sort_unstable();
    if sorted != [0, 1, 2] {
        return Err(ImageError::Axis);
    }
    if work.len() < *shape.iter().max().unwrap() {
        return Err(ImageError::Workspace);
    }
    let mut first = true;
    for axis in axes {
        let boundary = plan.boundaries[axis];
        let cval = boundary.fill();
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
