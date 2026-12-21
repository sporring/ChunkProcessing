//! Pointwise operations on active, equally located spans.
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
/// Pairwise comparison for a byte mask.
#[derive(Clone, Copy)]
pub enum Relation {
    /// Test equality.
    Equal,
    /// Test inequality.
    NotEqual,
    /// Test strict less-than.
    Less,
    /// Test less-than or equality.
    LessEqual,
    /// Test strict greater-than.
    Greater,
    /// Test greater-than or equality.
    GreaterEqual,
}
/// Bitwise byte operations and directional mask difference.
#[derive(Clone, Copy)]
pub enum Logic {
    /// Bitwise intersection.
    And,
    /// Bitwise union.
    Or,
    /// Bitwise exclusive or.
    Xor,
    /// One for a nonzero left sample and a zero right sample.
    Difference,
}

fn lengths(n: usize, a: usize, b: usize) -> Result<()> {
    if a == n && b == n {
        Ok(())
    } else {
        Err(ImageError::Buffer)
    }
}
/// Apply a binary operation without materializing broadcast operands.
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
/// Compare equal-length inputs and write byte 1 for true and 0 for false.
pub fn compare_into<T: PartialOrd>(a: &[T], b: &[T], op: Relation, out: &mut [u8]) -> Result<()> {
    lengths(out.len(), a.len(), b.len())?;
    for ((x, y), d) in a.iter().zip(b).zip(out) {
        use Relation::*;
        *d = u8::from(match op {
            Equal => x == y,
            NotEqual => x != y,
            Less => x < y,
            LessEqual => x <= y,
            Greater => x > y,
            GreaterEqual => x >= y,
        });
    }
    Ok(())
}
/// Select the input where the mask is nonzero and the outside value elsewhere.
pub fn mask_into<T: Copy>(a: &[T], mask: &[u8], outside: T, out: &mut [T]) -> Result<()> {
    lengths(out.len(), a.len(), mask.len())?;
    for ((&x, &m), d) in a.iter().zip(mask).zip(out) {
        *d = if m == 0 { outside } else { x }
    }
    Ok(())
}
/// Combine corresponding bytes into a separate output slice.
pub fn logic_into(a: &[u8], b: &[u8], op: Logic, out: &mut [u8]) -> Result<()> {
    lengths(out.len(), a.len(), b.len())?;
    for ((&x, &y), d) in a.iter().zip(b).zip(out) {
        *d = match op {
            Logic::And => x & y,
            Logic::Or => x | y,
            Logic::Xor => x ^ y,
            Logic::Difference => u8::from(x != 0 && y == 0),
        };
    }
    Ok(())
}
fn map_into<T: Copy, U>(a: &[T], out: &mut [U], f: impl Fn(T) -> U) -> Result<()> {
    if a.len() != out.len() {
        return Err(ImageError::Buffer);
    }
    for (&x, d) in a.iter().zip(out) {
        *d = f(x)
    }
    Ok(())
}
/// Write 1 where the input byte is zero and 0 elsewhere.
pub fn not_into(a: &[u8], out: &mut [u8]) -> Result<()> {
    map_into(a, out, |x| u8::from(x == 0))
}
/// Convert each sample using the destination's From implementation.
pub fn cast_into<T: Copy, U: From<T>>(a: &[T], out: &mut [U]) -> Result<()> {
    map_into(a, out, U::from)
}
/// Write 1 for values in the closed interval and 0 otherwise.
pub fn range_into(a: &[f32], [lo, hi]: [f32; 2], out: &mut [u8]) -> Result<()> {
    map_into(a, out, |x| u8::from(lo <= x && x <= hi))
}

/// Saturating Rust float-to-integer casts also map NaN to zero.
pub fn cast_u8_into(a: &[f32], out: &mut [u8]) -> Result<()> {
    saturating_cast_into(a, out)
}
/// Round to nearest even and saturate into unsigned 16-bit samples.
pub fn cast_u16_into(a: &[f32], out: &mut [u16]) -> Result<()> {
    saturating_cast_into(a, out)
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
    /// Limit values to the ordered lower and upper bounds.
    Clamp(f32, f32),
    /// Propagate NaN and order -0 before +0 when choosing bounds.
    ClampIeee(f32, f32),
}
/// Apply a single transform to each input sample.
pub fn unary_into(a: &[f32], op: Unary, out: &mut [f32]) -> Result<()> {
    use Unary::*;
    if matches!(op, Clamp(lo, hi) | ClampIeee(lo, hi) if lo>hi || !lo.is_finite() || !hi.is_finite())
    {
        return Err(ImageError::Kernel);
    }
    // CPU tuning: select the operation once so the ordered clamp loop can
    // vectorize independently of the other unary operations.
    match op {
        Abs => map_into(a, out, f32::abs),
        Log => map_into(a, out, f32::ln),
        Sqrt => map_into(a, out, f32::sqrt),
        Square => map_into(a, out, |x| x * x),
        ShiftScale(s, k) => map_into(a, out, |x| (x + s) * k),
        Invert(max) => map_into(a, out, |x| max - x),
        Clamp(lo, hi) => map_into(a, out, |x| x.clamp(lo, hi)),
        ClampIeee(lo, hi) => clamp_ordered_into(a, lo, hi, out),
    }
}

// CPU numerics: share the ordered zero-tie rules across both clamp APIs.
fn clamp_ordered_into(src: &[f32], lo: f32, hi: f32, dst: &mut [f32]) -> Result<()> {
    map_into(src, dst, |x| {
        let y = x.clamp(lo, hi);
        // Apply the upper bound last even for the interval [+0, -0].
        if y == 0. && hi.to_bits() == (-0.0f32).to_bits() {
            -0.
        } else if y == 0. && lo.to_bits() == 0 {
            0.
        } else {
            y
        }
    })
}

/// Apply the lower bound first and the upper bound last. A NaN in
/// any operand propagates even when the bounds are reversed.
pub fn clamp_extended_into(src: &[f32], lo: f32, hi: f32, dst: &mut [f32]) -> Result<()> {
    if lo.is_nan() || hi.is_nan() {
        if src.len() != dst.len() {
            return Err(ImageError::Buffer);
        }
        dst.fill(f32::NAN);
        Ok(())
    } else if lo > hi {
        map_into(src, dst, |x| if x.is_nan() { x } else { hi })
    } else {
        clamp_ordered_into(src, lo, hi, dst)
    }
}

/// Write 1 for bytes greater than or equal to the threshold and 0 otherwise.
pub fn threshold_u8_into(src: &[u8], level: u8, dst: &mut [u8]) -> Result<()> {
    crate::threshold_into(src, level, crate::Comparison::GreaterOrEqual, dst)
        .map_err(|_| ImageError::Buffer)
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
                fn saturated(x: $src) -> Self {
                    i64::from(x).clamp(Self::MIN as i64, Self::MAX as i64) as Self
                }
            }
        )*
        impl SaturatingFrom<f32> for $dst {
            fn saturated(x: f32) -> Self { x.round_ties_even() as Self }
        }
        impl SaturatingFrom<f64> for $dst {
            fn saturated(x: f64) -> Self { x.round_ties_even() as Self }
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

/// Convert samples with saturation and nearest-even rounding for integer destinations.
pub fn saturating_cast_into<T: Copy, U: SaturatingFrom<T>>(src: &[T], dst: &mut [U]) -> Result<()> {
    map_into(src, dst, U::saturated)
}

/// StackProcessing scalar intensity stretch with a single destination store.
pub fn stretch_into<T: crate::Scalar + SaturatingFrom<f32>>(
    src: &[T],
    [lo, hi]: [f64; 2],
    [start, end]: [f64; 2],
    dst: &mut [T],
) -> Result<()> {
    let scale = ((end - start) / (hi - lo)) as f32;
    let [lo, hi, start, end] = [lo, hi, start, end].map(|v| v as f32);
    if lo >= hi
        || ![lo, hi, hi - lo, start, end, scale]
            .iter()
            .all(|v| v.is_finite())
    {
        return Err(ImageError::Kernel);
    }
    let lower = start.min(end);
    let upper = start.max(end);
    map_into(src, dst, |sample| {
        let x = sample.into() as f32;
        // CPU numerics: narrow the scale once and fuse only the interior affine step.
        let y = if x <= lo {
            start
        } else if x >= hi {
            end
        } else {
            (x - lo).mul_add(scale, start).clamp(lower, upper)
        };
        // CPU tuning: widening y to f64 here scalarizes the M1 integer stores.
        T::saturated(y)
    })
}
