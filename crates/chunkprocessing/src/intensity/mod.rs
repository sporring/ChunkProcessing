//! Pointwise operations on active, equally located spans.
//! For histogram replay see [equalization]. For a scalar threshold
//! on a complete view or window see [crate::threshold_into] and
//! [crate::threshold_windowed_into].
use crate::{region::Result, ImageError};

mod arithmetic;
mod conversion;
pub mod equalization;
mod mask;
pub(crate) mod threshold;
mod transform;

pub use arithmetic::{arithmetic_into, Arithmetic, Operand};
pub use conversion::{cast_into, saturating_cast_into, SaturatingFrom};
pub use mask::{logic_into, mask_into, not_into, Logic};
pub use threshold::{compare_into, range_into, Relation};
pub use transform::{clamp_extended_into, stretch_into, unary_into, Unary};

fn map_into<T: Copy, U>(a: &[T], out: &mut [U], f: impl Fn(T) -> U) -> Result<()> {
    if a.len() != out.len() {
        return Err(ImageError::Buffer);
    }
    for (&x, d) in a.iter().zip(out) {
        *d = f(x)
    }
    Ok(())
}
