use super::map_into;
use crate::region::Result;

/// Convert each sample using the destination's From implementation.
///
/// # Arguments
///
/// * `a` — First operand in sample order.
/// * `out` — Writable result storage with one element per active input position.
pub fn cast_into<T: Copy, U: From<T>>(a: &[T], out: &mut [U]) -> Result<()> {
    map_into(a, out, U::from)
}

/// Conversion between numeric pixel types, selected at compile time.
pub trait SaturatingFrom<T> {
    /// Convert one pixel using the destination's saturation rules.
    fn saturated(x: T) -> Self;
}

macro_rules! integer_target {
    ($dst:ty, $($src:ty),*) => {
        $(
            impl SaturatingFrom<$src> for $dst {
                // CPU tuning: expose the clamp to the caller's vectorizer
                // even when the typed loop is in the bindings crate.
                #[inline]
                fn saturated(x: $src) -> Self {
                    i64::from(x).clamp(Self::MIN as i64, Self::MAX as i64) as Self
                }
            }
        )*
        impl SaturatingFrom<f32> for $dst {
            fn saturated(x: f32) -> Self { <Self as crate::Scalar>::nearest_f32(x) }
        }
        impl SaturatingFrom<f64> for $dst {
            #[inline]
            fn saturated(x: f64) -> Self {
                <Self as crate::Scalar>::nearest(x)
            }
        }
    };
}
macro_rules! numeric_conversions {
    ($($t:ty),*) => {$(
        integer_target!($t, u8, i8, u16, i16, u32, i32);
        impl SaturatingFrom<$t> for f32 {
            fn saturated(x: $t) -> Self { x as f32 }
        }
        impl SaturatingFrom<$t> for f64 {
            fn saturated(x: $t) -> Self { x.into() }
        }
    )*};
}
numeric_conversions!(u8, i8, u16, i16, u32, i32);
impl SaturatingFrom<f64> for f32 {
    fn saturated(x: f64) -> Self {
        x as f32
    }
}
impl SaturatingFrom<f32> for f32 {
    fn saturated(x: f32) -> Self {
        x
    }
}
impl SaturatingFrom<f32> for f64 {
    fn saturated(x: f32) -> Self {
        x.into()
    }
}
impl SaturatingFrom<f64> for f64 {
    fn saturated(x: f64) -> Self {
        x
    }
}

/// Convert samples with saturation and nearest-even rounding for integer destinations.
///
/// # Arguments
///
/// * `src` — Active input samples in logical order, excluding unused capacity.
/// * `dst` — Writable result storage with one element per active input position.
pub fn saturating_cast_into<T: Copy, U: SaturatingFrom<T>>(src: &[T], dst: &mut [U]) -> Result<()> {
    map_into(src, dst, U::saturated)
}
