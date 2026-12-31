use super::pointwise::map_into;
use crate::{region::Result, types::Round, View, ViewMut};

impl<T: Copy, const D: usize> View<'_, T, D> {
    /// Convert each sample using the destination's [From] implementation.
    /// For example, every UInt16 intensity is exactly representable in Float32.
    /// For narrowing with saturation use [Self::saturating_cast_into].
    ///
    /// * `dst` — Matching numeric output. Both views must be contiguous at the origin.
    ///   Unused capacity is ignored.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{Shape, View, ViewMut};
    /// let shape = Shape::new([2])?;
    /// let src = View::new(&[0_u16, 65535], shape)?;
    /// let mut dst = [0_f32; 2];
    /// src.cast_into(ViewMut::new(&mut dst, shape)?)?;
    /// assert_eq!(dst, [0., 65535.]); // true
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn cast_into<U: From<T>>(self, dst: ViewMut<U, D>) -> Result<()> {
        map_into(self.into_packed()?, dst.packed_for(self.shape())?, U::from)
    }

    /// Convert each sample, clamping to the destination range for integer output.
    /// Floating inputs round to nearest with ties to even. NaNs become zero
    /// for integer output. Floating destinations use ordinary IEEE conversion.
    ///
    /// * `dst` — Matching numeric output. Both views must be contiguous at the origin.
    ///   Unused capacity is ignored.
    #[inline]
    pub fn saturating_cast_into<U: SaturatingFrom<T>>(self, dst: ViewMut<U, D>) -> Result<()> {
        map_into(
            self.into_packed()?,
            dst.packed_for(self.shape())?,
            U::saturated,
        )
    }
}

/// Convert one numeric sample using the same rules as [View::saturating_cast_into].
/// Integer destinations clamp to their range, round floating inputs to nearest
/// with ties to even and map NaN to zero. Floating destinations use the
/// ordinary floating conversion.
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
            fn saturated(x: f32) -> Self { Self::nearest(x) }
        }
        impl SaturatingFrom<f64> for $dst {
            #[inline]
            fn saturated(x: f64) -> Self {
                Self::nearest(x)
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
