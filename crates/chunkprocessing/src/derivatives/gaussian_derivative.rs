use super::{GaussianDerivative, OperatorSample};
use crate::{convolution::smoothing, Boundary};
use crate::{region::Result, Gaussian, GaussianOptions, ImageError, Scalar, View, ViewMut};

/// Estimate the first derivative along one axis using a sampled Gaussian derivative and smooth
/// the other active axes.
/// Consume the plan to reuse its tap storage for the odd weights.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `plan` — Gaussian coefficients and active axes for this shape.
/// * `boundary` — Use `Boundary::Reflect` or `Boundary::Nearest`.
/// * `(axis, sigma)` — ZYX axis number and its original scale in samples. Zero is
///   accepted only for an inactive axis and skips that pass.
/// * `work` — At least `plan.required_workspace(src.shape())?` elements of the sample type.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn gaussian_partial_into<T: OperatorSample>(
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
    smoothing::gaussian_passes(src, &plan, boundary, (0., Some(axis)), work, dst)
}

/// Evaluate the sampled derivative polynomial on one half of each kernel.
fn derivative_taps(params: &GaussianDerivative) -> Result<[Vec<f64>; 3]> {
    validate(params)?;
    let mut taps =
        Gaussian::with_options(params.sigma, params.radius, GaussianOptions::ZYX_REFLECT)?.weights;
    for (axis, k) in taps.iter_mut().enumerate() {
        differentiate(k, params.orders[axis], params.sigma[axis])?;
    }
    Ok(taps)
}

pub(super) fn validate(params: &GaussianDerivative) -> Result<()> {
    let mut axes = params.passes.map(|(axis, _)| axis);
    axes.sort_unstable();
    if axes != [0, 1, 2]
        || params.orders == [0; 3]
        || params.orders.iter().any(|&v| v > 6)
        || !params.cval.is_finite()
    {
        return Err(ImageError::Kernel);
    }
    Ok(())
}

pub(super) fn differentiate(k: &mut [f64], order: u8, sigma: f64) -> Result<()> {
    if k.is_empty() || order == 0 {
        return Ok(());
    }
    let variance = sigma * sigma;
    let r = k.len() / 2;
    for (i, tap) in k[..=r].iter_mut().enumerate() {
        let d = (r - i) as f64;
        let (mut prev, mut p) = (1., d / variance);
        for j in 1..order {
            (prev, p) = (p, (d * p - f64::from(j) * prev) / variance);
        }
        *tap *= p;
        if !tap.is_finite() {
            return Err(ImageError::Kernel);
        }
    }
    Ok(())
}

/// Compute a Gaussian derivative by filtering along each selected axis in sequence. Reuse the
/// destination between axes and preserve a single line before overwriting.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `params` — Gaussian scales, orders, support radii, pass order and boundary choices.
/// * `work` — Reusable line storage. Reserve at least the longest input axis in elements.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn gaussian_derivative_into<T: Scalar, U: OperatorSample>(
    src: View<T, 3>,
    params: &GaussianDerivative,
    work: &mut [U],
    dst: ViewMut<U, 3>,
) -> Result<()> {
    let shape = src.shape().extents().map(|v| v as usize);
    let dst = dst.packed_for(src.shape())?;
    let src = src.into_packed()?;
    let n = src.len();
    if work.len() < *shape.iter().max().unwrap() {
        return Err(ImageError::Workspace);
    }
    let taps = derivative_taps(params)?;
    let mut first = true;
    for (axis, boundary) in params.passes {
        let k = &taps[axis];
        if k.is_empty() {
            continue;
        }
        let odd = params.orders[axis] % 2 == 1;
        let stride = shape[axis + 1..].iter().product::<usize>();
        let len = shape[axis];
        let line = &mut work[..len];
        // CPU tuning: a first even derivative or smoothing pass can read
        // contiguous spans directly from the immutable volume.
        if first && !odd && stride > 1 {
            let group = stride * len;
            for (input, output) in src.chunks_exact(group).zip(dst.chunks_exact_mut(group)) {
                for (i, row) in output.chunks_exact_mut(stride).enumerate() {
                    smoothing::columns(k, boundary, boundary.fill(params.cval), input, i, row);
                }
            }
            first = false;
            continue;
        }
        for base in (0..n).step_by(len * stride) {
            for j in base..base + stride {
                let opts = (k.as_slice(), boundary, boundary.fill(params.cval), odd);
                if first {
                    // Keep the original integers through the first sum. In
                    // particular, adjacent UInt32 values may coincide in f32.
                    derivative_line(opts, &src[j..], stride, &mut dst[j..], stride, len);
                } else {
                    for (i, v) in line.iter_mut().enumerate() {
                        *v = dst[j + i * stride];
                    }
                    derivative_line(opts, line, 1, &mut dst[j..], stride, len);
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

fn derivative_line<T: Scalar, U: Scalar>(
    (k, boundary, cval, odd): (&[f64], Boundary, f64, bool),
    line: &[T],
    step: usize,
    dst: &mut [U],
    stride: usize,
    len: usize,
) {
    let r = k.len() / 2;
    let left = r.min(len);
    let right = len.saturating_sub(r).max(left);
    // CPU numerics: symmetric/antisymmetric pairs, farthest first.
    let pair = |a: T, b: T| {
        if odd {
            b.into() - a.into()
        } else {
            a.into() + b.into()
        }
    };
    for i in (0..left).chain(right..len) {
        let get = |d| {
            boundary
                .offset(i, d, len)
                .map_or(cval, |q| line[q * step].into())
        };
        let mut sum = k[r] * line[i * step].into();
        for (t, &weight) in k[..r].iter().enumerate() {
            let d = (r - t) as i64;
            let v = if odd {
                get(d) - get(-d)
            } else {
                get(d) + get(-d)
            };
            sum = weight.mul_add(v, sum);
        }
        dst[i * stride] = U::truncate(sum);
    }
    // CPU tuning: accumulate the interior in fixed-size runs
    // before scattering a completed line back to its own axis.
    for i in (left..right).step_by(64) {
        let mut acc = [0.; 64];
        let sums = &mut acc[..64.min(right - i)];
        for (j, s) in sums.iter_mut().enumerate() {
            *s = k[r] * line[(i + j) * step].into();
        }
        for (t, &weight) in k[..r].iter().enumerate() {
            let d = r - t;
            for (j, s) in sums.iter_mut().enumerate() {
                *s = weight.mul_add(pair(line[(i + j - d) * step], line[(i + j + d) * step]), *s);
            }
        }
        for (offset, &s) in sums.iter().enumerate() {
            dst[(i + offset) * stride] = U::truncate(s);
        }
    }
}
