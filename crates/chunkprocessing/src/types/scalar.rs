//! Storage policies selected at compile time. No dynamic dtype in a pixel loop.

/// Sample type shared by the input, workspace and output of [`Operator`](crate::derivatives::Operator).
/// The supported types are `f32` and `f64`.
pub trait OperatorSample: Scalar {}
impl OperatorSample for f32 {}
impl OperatorSample for f64 {}

/// Compare each source sample with a threshold or the corresponding sample of another image.
///
/// The source is always the left operand. Comparisons use the source type's
/// partial ordering. Signed zeros compare equal. With a NaN on either side,
/// only [Self::NotEqual] is true.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comparison {
    /// Equal to the right operand (`==`).
    Equal,
    /// Unequal to the right operand (`!=`).
    NotEqual,
    /// Strictly less than the right operand (`<`).
    Less,
    /// Less than or equal to the right operand (`<=`).
    LessOrEqual,
    /// Strictly greater than the right operand (`>`).
    Greater,
    /// Greater than or equal to the right operand (`>=`).
    GreaterOrEqual,
}

/// A scalar image sample with a defined ordering and a lossless conversion to Float64.
///
/// Use this bound for generic arithmetic on 8-, 16- or 32-bit integers
/// and on `f32` or `f64`. For ordering and foreground tests alone,
/// [OrderedSample] also supports 64-bit integers. Each operation defines
/// its working precision and rounding. To convert an image explicitly,
/// use [crate::intensity::saturating_cast_into].
///
/// The private `Store` bound seals this trait. Generic callers need only
/// `T: Scalar` to use the supported sample types.
#[expect(
    private_bounds,
    reason = "only kernels choose how to store intermediate results"
)]
pub trait Scalar: Copy + Default + Into<f64> + Store {
    /// Whether every sample can be represented in Float32 without rounding.
    const EXACT_IN_F32: bool = false;
    /// Integer storage has neither signed zeros nor nonfinite samples.
    const IS_INTEGER: bool = false;
    /// Least sample under this type's ordering.
    const LOW: Self;
    /// Greatest sample under this type's ordering.
    const HIGH: Self;
    /// Select the lower sample under the storage ordering.
    fn min_sample(self, other: Self) -> Self;
    /// Select the higher sample under the storage ordering.
    fn max_sample(self, other: Self) -> Self;
}

// CPU tuning: select the store by accumulator type at compile time. Widening
// a Float32 result before rounding can prevent vectorized integer stores.
pub(crate) trait Round<R> {
    fn nearest(value: R) -> Self;
}

pub(crate) trait Store: Copy + Round<f32> + Round<f64> {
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
            const EXACT_IN_F32: bool = Self::BITS <= f32::MANTISSA_DIGITS;
            const IS_INTEGER: bool = true;
            const LOW: Self = Self::MIN;
            const HIGH: Self = Self::MAX;
            fn min_sample(self, other: Self) -> Self { self.min(other) }
            fn max_sample(self, other: Self) -> Self { self.max(other) }
        }
        impl Round<f32> for $t {
            fn nearest(value: f32) -> Self { value.round_ties_even() as Self }
        }
        impl Round<f64> for $t {
            #[inline]
            fn nearest(value: f64) -> Self {
                // CPU tuning: same-width Float64 to Int64 lanes vectorize on
                // Apple M1. Saturating to i64 first covers both 32-bit ranges.
                if Self::BITS == 32 && cfg!(target_arch = "aarch64") {
                    (value.round_ties_even() as i64).clamp(Self::MIN as i64, Self::MAX as i64) as Self
                } else {
                    value.round_ties_even() as Self
                }
            }
        }
        impl Store for $t {
            fn truncate(value: f64) -> Self { value as Self }
        }
    )*};
}
integers!(u8, i8, u16, i16, u32, i32);

macro_rules! floating {
    ($t:ty, $bits:ty) => {
        impl Scalar for $t {
            const EXACT_IN_F32: bool = Self::MANTISSA_DIGITS <= f32::MANTISSA_DIGITS;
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
        }
        impl Round<f32> for $t {
            fn nearest(value: f32) -> Self {
                value as Self
            }
        }
        impl Round<f64> for $t {
            fn nearest(value: f64) -> Self {
                value as Self
            }
        }
        impl Store for $t {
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

/// A supported destination type for rank filters on samples of type `T`.
///
/// The destination view determines the output type. You only need this bound
/// when writing a generic filter. All [OrderedSample] types support same-type
/// output. Signed and unsigned 8-, 16- and 32-bit integers also support
/// `f32` and `f64` output. Selection uses source precision throughout and
/// converts the winning sample once at the end.
///
/// This trait is sealed. ChunkProcessing supplies the supported combinations.
#[expect(
    private_bounds,
    reason = "generic callers must not access the inter-pass encoding"
)]
pub trait RankOutput<T>: Copy + Sealed<T> {}
impl<T, U: Sealed<T>> RankOutput<T> for U {}

// Reuse the destination between passes. Keep these methods crate-private
// even for downstream code with a generic RankOutput<T> bound.
pub(crate) trait Sealed<T>: Copy {
    /// Preserve a source value in intermediate storage without changing its rank.
    fn save(v: T) -> Self;
    /// Recover the exact source value stored by a preceding pass.
    fn load(self) -> T;
    /// Convert a final selected value to the output type.
    fn finish(v: T) -> Self;
}
impl<T: Scalar> Sealed<T> for T {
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
        impl Sealed<$t> for f32 {
            fn save(v:$t)->Self { Self::from_bits(v as u32) }
            fn load(self)->$t { self.to_bits() as $t }
            fn finish(v:$t)->Self { v as Self }
        }
        impl Sealed<$t> for f64 {
            fn save(v:$t)->Self { v as Self }
            fn load(self)->$t { self as $t }
            fn finish(v:$t)->Self { v as Self }
        }
    )*};
}
floating_ranks!(u8, i8, u16, i16, u32, i32);

/// Operations that need only ordering or a zero test, without real arithmetic.
pub trait OrderedSample: RankOutput<Self> {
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
        impl Sealed<$t> for $t {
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
