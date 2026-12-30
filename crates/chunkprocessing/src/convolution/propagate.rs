use crate::derivatives::GaussianPartial;
use crate::types::scalar::OperatorSample;
use crate::{region::Result, Gaussian, GaussianNumerics, ImageError, View, ViewMut};

// Positive normalized taps only. Skip underflowed tails before reading
// the corresponding samples. A convex sum cannot exceed its finite range.
fn smooth(k: &[f64], get: impl Fn(i64) -> f64) -> f64 {
    let r = k.len() / 2;
    let center = get(0);
    let mut lo = center;
    let mut hi = center;
    let mut sum = k[r] * center;
    for (i, &w) in k[..r].iter().enumerate() {
        if w == 0. {
            continue;
        }
        let d = (r - i) as i64;
        let (a, b) = (get(-d), get(d));
        lo = lo.min(a).min(b);
        hi = hi.max(a).max(b);
        sum = w.mul_add(a + b, sum);
    }
    if center.is_nan() {
        return center;
    }
    // An overflowing finite pair can obscure a real infinity. Re-evaluate
    // extreme neighborhoods with bounded finite terms, preserving infinities.
    if !sum.is_finite() {
        let scale = 0.25;
        sum = k[r] * (center * scale);
        for (i, &w) in k[..r].iter().enumerate() {
            if w == 0. {
                continue;
            }
            let d = (r - i) as i64;
            sum = w.mul_add(get(-d) * scale + get(d) * scale, sum);
        }
        sum /= scale;
    }
    if sum.is_nan() {
        return sum;
    }
    if lo == 0. && hi == 0. {
        return sum;
    }
    sum.clamp(lo, hi)
}

// CPU tuning: resolve one pair of input spans for a block of neighboring
// X positions. Keep the same FMA sequence, extrema and zero signs as smooth.
// Only a nonfinite sum requires the scalar overflow recovery.
#[inline]
fn spans<'a, T: OperatorSample + 'a>(
    k: &[f64],
    out: &mut [T],
    fill: f64,
    source: impl Fn(i64) -> Option<&'a [T]>,
) {
    const BLOCK: usize = 64;
    let r = k.len() / 2;
    let center = source(0).unwrap();
    for (block, chunk) in out.chunks_mut(BLOCK).enumerate() {
        let base = block * BLOCK;
        let n = chunk.len();
        let get = |d| source(d).map(|row| &row[base..base + n]);
        let mut sums = [0.; BLOCK];
        let mut lo = [0.; BLOCK];
        let mut hi = [0.; BLOCK];
        let center = &center[base..base + n];
        for i in 0..n {
            let v = center[i].into();
            sums[i] = k[r] * v;
            lo[i] = v;
            hi[i] = v;
        }
        for (t, &w) in k[..r].iter().enumerate() {
            if w == 0. {
                continue;
            }
            let d = (r - t) as i64;
            let (left, right) = (get(-d), get(d));
            for i in 0..n {
                let a = left.map_or(fill, |s| s[i].into());
                let b = right.map_or(fill, |s| s[i].into());
                lo[i] = lo[i].min(a).min(b);
                hi[i] = hi[i].max(a).max(b);
                sums[i] = w.mul_add(a + b, sums[i]);
            }
        }
        let mut recover = false;
        for (i, dst) in chunk.iter_mut().enumerate() {
            let v = sums[i];
            recover |= !v.is_finite();
            let v = if v < lo[i] { lo[i] } else { v };
            *dst = T::truncate(if v > hi[i] { hi[i] } else { v });
        }
        if recover {
            for (i, dst) in chunk.iter_mut().enumerate() {
                if !sums[i].is_finite() {
                    *dst = T::truncate(smooth(k, |d| get(d).map_or(fill, |s| s[i].into())));
                }
            }
        }
    }
}

fn row<T: OperatorSample>(
    k: &[f64],
    boundary: super::Boundary,
    fill: f64,
    line: &[T],
    out: &mut [T],
) {
    let n = out.len();
    let r = k.len() / 2;
    let left = r.min(n);
    let right = n.saturating_sub(r).max(left);
    for x in (0..left).chain(right..n) {
        out[x] = T::truncate(smooth(k, |d| {
            boundary.offset(x, d, n).map_or(fill, |q| line[q].into())
        }));
    }
    if left < right {
        spans(k, &mut out[left..right], fill, |d| {
            Some(&line[(r as i64 + d) as usize..])
        });
    }
}

struct Propagating<'a>(&'a Gaussian);

impl<T: OperatorSample> super::smoothing::PlaneFilter<T, T> for Propagating<'_> {
    fn column(&self, axis: usize, src: &[T], pos: usize, out: &mut [T]) {
        let stride = out.len();
        let len = src.len() / stride;
        let boundary = self.0.boundaries[axis];
        spans(&self.0.weights[axis], out, boundary.fill(), |d| {
            boundary.offset(pos, d, len).map(|q| &src[q * stride..])
        });
    }

    fn row(&self, line: &[T], out: &mut [T]) {
        let b = self.0.boundaries[2];
        row(&self.0.weights[2], b, b.fill(), line, out);
    }
}

/// Smooth with NaN propagation at positive weights.
/// Reserve at most one output line for the passes after the first.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `p` — Use `derivatives::GaussianPartial` to specify scales, radii, pass order and boundaries.
///   Set all derivative orders to zero for smoothing.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn gaussian_propagate_into<T: OperatorSample, const D: usize>(
    src: View<T, D>,
    p: &GaussianPartial,
    dst: ViewMut<T, D>,
) -> Result<()> {
    if D == 2 && p.sigma[0] != 0. {
        return Err(ImageError::Axis);
    }
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    dst.check_packed(src.shape())?;
    src.into_packed()?;
    let n = p
        .passes()
        .iter()
        .filter_map(|&(axis, _)| {
            if p.sigma[axis] > 0. {
                Some(src.shape().extents()[axis] as usize)
            } else {
                None
            }
        })
        .skip(1)
        .max()
        .unwrap_or(0);
    let mut work = crate::types::filled(n, Default::default())?;
    gaussian_propagate_with_workspace_into(src, p, &mut work, dst)
}

/// Smooth with Gaussian weights and propagate NaNs only from samples with positive weight,
/// without scanning the entire input first.
/// Supply one typed line long enough for every pass after the first.
/// For active axes in ZYX order, one YX plane per intermediate pass
/// enables block processing with the same numerical rules.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `p` — Use `derivatives::GaussianPartial` to specify scales, radii, pass order and boundaries.
///   Set all derivative orders to zero for smoothing.
/// * `work` — One typed line long enough for every pass after the first. Extra plane storage
///   may enable blocking.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn gaussian_propagate_with_workspace_into<T: OperatorSample, const D: usize>(
    src: View<T, D>,
    p: &GaussianPartial,
    work: &mut [T],
    dst: ViewMut<T, D>,
) -> Result<()> {
    if D == 2 && p.sigma[0] != 0. {
        return Err(ImageError::Axis);
    }
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    let shape = src.shape().extents().map(|v| v as usize);
    let dst = dst.packed_for(src.shape())?;
    let src = src.into_packed()?;
    let n = src.len();
    if p.orders != [0; 3]
        || p.boundaries
            .iter()
            .any(|b| !b.fill().is_finite() || !T::truncate(b.fill()).into().is_finite())
    {
        return Err(ImageError::Kernel);
    }
    let plan = Gaussian::with_options(p.sigma, p.radius, GaussianNumerics::FOUR_SIGMA_F64)?
        .boundaries(p.boundaries);
    let active = p
        .passes()
        .into_iter()
        .filter(|&(a, _)| !plan.weights[a].is_empty());
    if active
        .clone()
        .skip(1)
        .any(|(axis, _)| work.len() < shape[axis])
    {
        return Err(ImageError::Workspace);
    }
    if plan.is_identity() {
        dst.copy_from_slice(src);
        return Ok(());
    }
    if active.clone().map(|(axis, _)| axis).is_sorted() {
        let needed = plan.required_workspace(crate::Shape::new(shape.map(|n| n as u64))?)?;
        if let Some(planes) = work.get_mut(..needed) {
            super::smoothing::plane_passes(shape, src, dst, planes, &plan, &Propagating(&plan));
            return Ok(());
        }
    }
    for (pass, (axis, boundary)) in active.enumerate() {
        let len = shape[axis];
        let stride = shape[axis + 1..].iter().product::<usize>();
        let k = &plan.weights[axis];
        for base in (0..n).step_by(len * stride) {
            for j in base..base + stride {
                if pass != 0 {
                    for (i, v) in work[..len].iter_mut().enumerate() {
                        *v = dst[j + i * stride];
                    }
                }
                for i in 0..len {
                    dst[j + i * stride] = T::truncate(smooth(k, |d| {
                        boundary.offset(i, d, len).map_or(boundary.fill(), |q| {
                            (if pass == 0 {
                                src[j + q * stride]
                            } else {
                                work[q]
                            })
                            .into()
                        })
                    }));
                }
            }
        }
    }
    Ok(())
}
