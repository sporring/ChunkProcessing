//! Explicit floating-point policies for whole-array kernels.
use super::{elements, AnalysisSample, Derivative, GreySample, MedianSample, Scalar};
use crate::{region::Result, Gaussian, GaussianMode, ImageError};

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

/// Positive-weight smoothing with NaN propagation and no whole-image scan.
/// Supply one typed line long enough for every pass after the first.
pub fn gaussian_propagate_into<T: AnalysisSample>(
    shape: [usize; 3],
    src: &[T],
    dst: &mut [T],
    work: &mut [T],
    p: &Derivative,
) -> Result<()> {
    let n = elements(shape)?;
    if src.len() != n || dst.len() != n {
        return Err(ImageError::Buffer);
    }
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
