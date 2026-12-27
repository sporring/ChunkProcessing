//! Explicit floating-point policies for whole-array kernels.
use super::{AnalysisSample, Derivative, GreySample, MedianSample, Scalar};
use crate::{region::Result, Gaussian, GaussianMode, ImageError, View, ViewMut};

/// Float storage with NaN-propagating rank operations and signed-zero order.
#[repr(transparent)]
#[derive(Clone, Copy, Default)]
pub struct Propagate<T>(pub T);

macro_rules! policy {
    ($t:ty) => {
        impl From<Propagate<$t>> for f64 {
            fn from(x: Propagate<$t>) -> Self {
                x.0.into()
            }
        }
        impl Scalar for Propagate<$t> {
            const LOW: Self = Self(<$t>::NEG_INFINITY);
            const HIGH: Self = Self(<$t>::INFINITY);
            // CPU tuning: independent masks keep the contiguous rank loop vectorizable.
            fn min_sample(self, b: Self) -> Self {
                if self.0.is_nan() | (self.0.total_cmp(&b.0).is_lt() & !b.0.is_nan()) {
                    self
                } else {
                    b
                }
            }
            fn max_sample(self, b: Self) -> Self {
                if self.0.is_nan() | (self.0.total_cmp(&b.0).is_gt() & !b.0.is_nan()) {
                    self
                } else {
                    b
                }
            }
            fn nearest(x: f64) -> Self {
                Self(x as $t)
            }
            fn truncate(x: f64) -> Self {
                Self(x as $t)
            }
        }
        impl GreySample for Propagate<$t> {
            fn constant(x: f64) -> Option<Self> {
                <$t>::constant(x).map(Self)
            }
            fn difference(self, b: Self) -> Self {
                Self(self.0 - b.0)
            }
        }
        impl MedianSample for Propagate<$t> {
            fn select_middle(v: &mut [Self]) -> Self {
                if let Some(&nan) = v.iter().find(|x| x.0.is_nan()) {
                    return nan;
                }
                *v.select_nth_unstable_by(v.len() / 2, |x, y| x.0.total_cmp(&y.0))
                    .1
            }
        }
    };
}
policy!(f32);
policy!(f64);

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
fn spans<'a, T: AnalysisSample + 'a>(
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

fn row<T: AnalysisSample>(k: &[f64], mode: super::Mode, fill: f64, line: &[T], out: &mut [T]) {
    let n = out.len();
    let r = k.len() / 2;
    let left = r.min(n);
    let right = n.saturating_sub(r).max(left);
    for x in (0..left).chain(right..n) {
        out[x] = T::truncate(smooth(k, |d| {
            mode.shift(x, d, n).map_or(fill, |q| line[q].into())
        }));
    }
    if left < right {
        spans(k, &mut out[left..right], fill, |d| {
            Some(&line[(r as i64 + d) as usize..])
        });
    }
}

/// Positive-weight smoothing with NaN propagation and no whole-image scan.
/// Supply one typed line long enough for every pass after the first.
/// For active axes in ZYX order, one YX plane per intermediate pass
/// enables block processing with the same numerical rules.
pub fn gaussian_propagate_into<T: AnalysisSample>(
    src: View<T, 3>,
    p: &Derivative,
    work: &mut [T],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    let shape = src.shape().extents().map(|v| v as usize);
    let dst = dst.packed_for(src.shape())?;
    let src = src.into_packed()?;
    let n = src.len();
    let mut axes = p.passes.map(|(axis, _)| axis);
    axes.sort_unstable();
    if axes != [0, 1, 2]
        || p.orders != [0; 3]
        || !p.cval.is_finite()
        || !T::truncate(p.cval).into().is_finite()
    {
        return Err(ImageError::Kernel);
    }
    let plan = Gaussian::new(p.sigma, p.radius, GaussianMode::ZyxReflect)?;
    let active = p
        .passes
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
        let needed = plan.workspace_len(crate::Shape::new(shape.map(|n| n as u64))?)?;
        if let Some(planes) = work.get_mut(..needed) {
            // Omitted axes may appear last, e.g. YX on a 2D array.
            let mut modes = [super::Mode::Reflect; 3];
            for (axis, mode) in p.passes {
                modes[axis] = mode;
            }
            let columns = |axis: usize, src: &[T], pos: usize, out: &mut [T]| {
                let stride = out.len();
                let mode = modes[axis];
                spans(&plan.weights[axis], out, p.cval, |d| {
                    mode.shift(pos, d, shape[axis]).map(|q| &src[q * stride..])
                });
            };
            super::smoothing::plane_passes(
                shape,
                src,
                dst,
                planes,
                &plan,
                columns,
                |k, line, out| row(k, modes[2], p.cval, line, out),
            );
            return Ok(());
        }
    }
    for (pass, (axis, mode)) in active.enumerate() {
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
                        mode.shift(i, d, len).map_or(p.cval, |q| {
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
