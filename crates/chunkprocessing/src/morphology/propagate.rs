use super::{GreySample, MedianSample, Scalar};
use crate::types::{Round, Store};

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
        }
        impl<R: Into<f64>> Round<R> for Propagate<$t> {
            fn nearest(x: R) -> Self {
                Self(x.into() as $t)
            }
        }
        impl Store for Propagate<$t> {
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
