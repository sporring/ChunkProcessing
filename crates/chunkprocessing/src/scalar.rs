//! Storage policies selected at compile time. No dynamic dtype in a pixel loop.

/// Exact extrema in total order, plus the storage rules for real results.
pub trait Scalar: Copy + Default + Into<f64> {
    const LOW: Self;
    const HIGH: Self;
    fn min_sample(self, other: Self) -> Self;
    fn max_sample(self, other: Self) -> Self;
    fn nearest(value: f64) -> Self;
    fn truncate(value: f64) -> Self;
    /// ndimage interpolation rounds integer half ties away from zero.
    fn interpolated(value: f64) -> Self {
        Self::truncate(value.round())
    }
    /// Direct sample selection, including nearest resize.
    fn selected(self) -> Self {
        self
    }
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl Scalar for $t {
            const LOW: Self = Self::MIN;
            const HIGH: Self = Self::MAX;
            fn min_sample(self, other: Self) -> Self { self.min(other) }
            fn max_sample(self, other: Self) -> Self { self.max(other) }
            fn nearest(value: f64) -> Self { value.round_ties_even() as Self }
            fn truncate(value: f64) -> Self { value as Self }
        }
    )*};
}
integers!(u8, i8, u16, i16, u32, i32);

macro_rules! floating {
    ($t:ty, $bits:ty) => {
        impl Scalar for $t {
            // total_cmp puts negative NaNs before -inf and positive ones after +inf.
            const LOW: Self = Self::from_bits(<$bits>::MAX);
            const HIGH: Self = Self::from_bits(<$bits>::MAX >> 1);
            fn min_sample(self, other: Self) -> Self {
                if self.total_cmp(&other).is_lt() {
                    self
                } else {
                    other
                }
            }
            fn max_sample(self, other: Self) -> Self {
                if self.total_cmp(&other).is_gt() {
                    self
                } else {
                    other
                }
            }
            fn nearest(value: f64) -> Self {
                value as Self
            }
            fn interpolated(value: f64) -> Self {
                value as Self
            }
            fn truncate(value: f64) -> Self {
                value as Self
            }
        }
    };
}
floating!(f32, u32);
floating!(f64, u64);
