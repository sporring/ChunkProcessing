//! Operators and operands for pointwise methods on borrowed images.
use super::{region::Result, ImageError, View};

/// Elementwise Float32 operation in operand order.
#[derive(Clone, Copy)]
pub enum Arithmetic {
    /// Sum both operands.
    Add,
    /// Subtract the right operand from the left.
    Subtract,
    /// Multiply both operands.
    Multiply,
    /// Divide with denominator validation.
    Divide,
    /// IEEE division, including zero divisors. Divide retains checked behavior.
    DivideIeee,
    /// Strict comparison, taking the right operand on ties and unordered pairs.
    MinimumRight,
    /// Choose the left operand only when strictly greater.
    MaximumRight,
    /// Return the smaller sample, ignoring a single NaN. Either sign may win a zero tie.
    Minimum,
    /// Return the larger sample, ignoring a single NaN. Either sign may win a zero tie.
    Maximum,
}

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

/// Combine corresponding bits of bytes or truth values of binary masks.
#[derive(Clone, Copy)]
pub enum Logic {
    /// Intersection.
    And,
    /// Union.
    Or,
    /// Exclusive or.
    Xor,
    /// Retain the left operand wherever the right is clear (A AND NOT B).
    Difference,
}

/// Supply an image or a broadcast scalar to [View::arithmetic_into].
/// Pass the image or number directly on the right. For a scalar on the
/// left, call [Self::arithmetic_into] on `Operand::Scalar(value)`.
#[derive(Clone, Copy, Debug)]
pub enum Operand<'a, const D: usize> {
    /// One value at each image position.
    Image(View<'a, f32, D>),
    /// Reuse a single value at every position.
    Scalar(f32),
}

impl<'a, const D: usize> From<View<'a, f32, D>> for Operand<'a, D> {
    fn from(src: View<'a, f32, D>) -> Self {
        Self::Image(src)
    }
}

impl<const D: usize> From<f32> for Operand<'_, D> {
    fn from(value: f32) -> Self {
        Self::Scalar(value)
    }
}

/// Single-input pointwise Float32 transform.
#[derive(Debug, Clone, Copy)]
pub enum Unary {
    /// Absolute value.
    Abs,
    /// Natural logarithm.
    Log,
    /// Square root.
    Sqrt,
    /// Multiply the sample by itself.
    Square,
    /// Add the first parameter and multiply by the second.
    ShiftScale(f32, f32),
    /// Subtract each sample from the supplied maximum.
    Invert(f32),
}

pub(super) fn map_into<T: Copy, U>(a: &[T], out: &mut [U], f: impl Fn(T) -> U) -> Result<()> {
    if a.len() != out.len() {
        return Err(ImageError::Buffer);
    }
    for (&x, d) in a.iter().zip(out) {
        *d = f(x)
    }
    Ok(())
}
