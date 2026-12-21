//! Storage policies selected at compile time. No dynamic dtype in a pixel loop.

/// Exact extrema in total order, plus the storage rules for real results.
pub trait Scalar: Copy + Default + Into<f64> {
    /// Least sample under this type's ordering.
    const LOW: Self;
    /// Greatest sample under this type's ordering.
    const HIGH: Self;
    /// Select the lower sample under the storage ordering.
    fn min_sample(self, other: Self) -> Self;
    /// Select the higher sample under the storage ordering.
    fn max_sample(self, other: Self) -> Self;
    /// Store a real value, rounding integer destinations to nearest even.
    fn nearest(value: f64) -> Self;
    /// Store a real value, truncating fractional parts for integer destinations.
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

/// Reuse the exclusive output as inter-pass storage. For integer ranks
/// preserve the exact bits until the final axis, including UInt32 to f32.
pub trait RankStorage<T>: Copy {
    /// Preserve a source value in intermediate storage without changing its rank.
    fn save(v: T) -> Self;
    /// Recover the exact source value stored by a preceding pass.
    fn load(self) -> T;
    /// Convert a final selected value to the output type.
    fn finish(v: T) -> Self;
}
impl<T: Scalar> RankStorage<T> for T {
    fn save(v: T) -> Self {
        v.selected()
    }
    fn load(self) -> T {
        self
    }
    fn finish(v: T) -> Self {
        v.selected()
    }
}
macro_rules! floating_ranks {
    ($($t:ty),*) => {$(
        impl RankStorage<$t> for f32 {
            fn save(v:$t)->Self { Self::from_bits(v as u32) }
            fn load(self)->$t { self.to_bits() as $t }
            fn finish(v:$t)->Self { v as Self }
        }
        impl RankStorage<$t> for f64 {
            fn save(v:$t)->Self { v as Self }
            fn load(self)->$t { self as $t }
            fn finish(v:$t)->Self { v as Self }
        }
    )*};
}
floating_ranks!(u8, i8, u16, i16, u32, i32);

/// Operations that need only ordering or a zero test, without real arithmetic.
pub trait OrderedSample: Copy + RankStorage<Self> {
    /// Minimum representable sample under this ordering.
    const LEAST: Self;
    /// Maximum representable sample under this ordering.
    const GREATEST: Self;
    /// Select the lower sample (total order for floats).
    fn lower(self, other: Self) -> Self;
    /// Select the higher sample (total order for floats).
    fn higher(self, other: Self) -> Self;
    /// Classify foreground directly in storage precision.
    fn nonzero(self) -> bool;
}

impl<T: Scalar> OrderedSample for T {
    const LEAST: Self = T::LOW;
    const GREATEST: Self = T::HIGH;
    fn lower(self, other: Self) -> Self {
        self.min_sample(other)
    }
    fn higher(self, other: Self) -> Self {
        self.max_sample(other)
    }
    fn nonzero(self) -> bool {
        self.into() != 0.0
    }
}

macro_rules! wide_order {
    ($t:ty) => {
        impl RankStorage<$t> for $t {
            fn save(v: Self) -> Self {
                v
            }
            fn load(self) -> Self {
                self
            }
            fn finish(v: Self) -> Self {
                v
            }
        }
        impl OrderedSample for $t {
            const LEAST: Self = Self::MIN;
            const GREATEST: Self = Self::MAX;
            fn lower(self, other: Self) -> Self {
                self.min(other)
            }
            fn higher(self, other: Self) -> Self {
                self.max(other)
            }
            fn nonzero(self) -> bool {
                self != 0
            }
        }
    };
}
wide_order!(i64);
wide_order!(u64);
