use crate::{region::Result, ImageError};

/// Per-sample or broadcast input to a pointwise Float32 operation.
#[derive(Clone, Copy)]
pub enum Operand<'a> {
    /// Borrow one value per output sample.
    Samples(&'a [f32]),
    /// Reuse a single value at every position.
    Scalar(f32),
}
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
    /// Select the least sample in the footprint.
    Minimum,
    /// Select the greatest sample in the footprint.
    Maximum,
}

/// Apply a binary operation without materializing broadcast operands.
///
/// # Arguments
///
/// * `a` — Left operand, either one scalar or an aligned slice.
/// * `b` — Right operand, either one scalar or an aligned slice.
/// * `op` — Operation to apply in operand order.
/// * `out` — Writable result storage with one element per active input position.
pub fn arithmetic_into(a: Operand, b: Operand, op: Arithmetic, out: &mut [f32]) -> Result<()> {
    use Operand::*;
    for input in [a, b] {
        if matches!(input,Samples(s) if s.len()!=out.len()) {
            return Err(ImageError::Buffer);
        }
    }
    if matches!(op, Arithmetic::Divide)
        && match b {
            Samples(v) => v.contains(&0.),
            Scalar(x) => x == 0.,
        }
    {
        return Err(ImageError::Kernel);
    }
    // Dispatch span/scalar layout once. The arithmetic loops operate
    // directly on slices without expanding either scalar into a buffer.
    fn apply(a: Operand, b: Operand, out: &mut [f32], f: impl Fn(f32, f32) -> f32) {
        match (a, b) {
            (Samples(x), Samples(y)) => {
                for ((&u, &v), d) in x.iter().zip(y).zip(out) {
                    *d = f(u, v)
                }
            }
            (Samples(x), Scalar(y)) => {
                for (&u, d) in x.iter().zip(out) {
                    *d = f(u, y)
                }
            }
            (Scalar(x), Samples(y)) => {
                for (&v, d) in y.iter().zip(out) {
                    *d = f(x, v)
                }
            }
            (Scalar(x), Scalar(y)) => out.fill(f(x, y)),
        }
    }
    use Arithmetic::*;
    match op {
        Add => apply(a, b, out, |x, y| x + y),
        Subtract => apply(a, b, out, |x, y| x - y),
        Multiply => apply(a, b, out, |x, y| x * y),
        MinimumRight => apply(a, b, out, |x, y| if x < y { x } else { y }),
        MaximumRight => apply(a, b, out, |x, y| if x > y { x } else { y }),
        Divide | DivideIeee => apply(a, b, out, |x, y| x / y),
        Minimum => apply(a, b, out, f32::min),
        Maximum => apply(a, b, out, f32::max),
    }
    Ok(())
}
