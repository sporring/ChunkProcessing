use super::map_into;
use crate::{region::Result, ImageError};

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
///
/// # Arguments
///
/// * `a` — First operand in sample order.
/// * `op` — Operation to apply in operand order.
/// * `out` — Writable result storage with one element per active input position.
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

/// Limit each intensity by applying the lower bound first and the upper bound last. A NaN in
/// any operand propagates even when the bounds are reversed.
///
/// # Arguments
///
/// * `src` — Active input samples in logical order, excluding unused capacity.
/// * `lo` — Lower intensity bound.
/// * `hi` — Upper intensity bound.
/// * `dst` — Writable result storage with one element per active input position.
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

/// Map intensities from an input window to an output range and convert to the destination type in
/// one pass without scratch storage.
///
/// Clamp outside the increasing input interval. Output endpoints may be
/// reversed. Use Float64 if either type is u32, i32 or f64, otherwise
/// Float32. Round integer outputs to nearest even and saturate (NaN maps
/// to zero). Invalid ranges and unequal lengths leave the output untouched.
///
/// # Arguments
///
/// * `src` — Active input samples in logical order, excluding unused capacity.
/// * `[lo, hi]` — Input window in source units. Values outside the window clip to the
///   corresponding endpoint.
/// * `[start, end]` — Output endpoints. A decreasing pair reverses contrast.
/// * `dst` — Writable result storage with one element per active input position.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::intensity::stretch_into;
/// let mut pixels = [0u8; 3];
/// stretch_into(&[0u16, 2048, 4096], [0., 4096.], [0., 255.], &mut pixels)?;
/// assert_eq!(pixels, [0, 128, 255]);
/// # Ok(())
/// # }
/// ```
pub fn stretch_into<S, D>(
    src: &[S],
    [lo, hi]: [f64; 2],
    [start, end]: [f64; 2],
    dst: &mut [D],
) -> Result<()>
where
    S: crate::Scalar,
    D: crate::Scalar,
{
    // CPU numerics: compute the scale before narrowing any endpoints.
    let scale = (end - start) / (hi - lo);
    macro_rules! stretch {
        ($real:ty) => {{
            let [lo, hi, start, end, scale] = [lo, hi, start, end, scale].map(|v| v as $real);
            if lo >= hi
                || ![lo, hi, hi - lo, start, end, scale]
                    .iter()
                    .all(|v| v.is_finite())
            {
                return Err(ImageError::Kernel);
            }
            let lower = start.min(end);
            let upper = start.max(end);
            // CPU tuning: for full-range narrowing the saturating store
            // already clips both tails. At hi the rounded scale must still
            // produce the requested integer. NaN converts directly to zero.
            if D::IS_INTEGER
                && (!S::IS_INTEGER || size_of::<S>() > size_of::<D>())
                && scale != 0.
                && (lower as f64) <= D::LOW.into()
                && (upper as f64) >= D::HIGH.into()
            {
                let store = |x: $real| D::nearest((x - lo).mul_add(scale, start));
                if store(hi).into() == D::nearest(end).into() {
                    return cpu_kernel!(
                        with_avx2_fma,
                        S::EXACT_IN_F32 && D::EXACT_IN_F32,
                        map_into(src, dst, |sample| store(sample.into() as $real))
                    );
                }
            }
            // CPU tuning: the clamped affine map and integer store are
            // monotone. If hi stores the requested endpoint, both tails
            // are correct without per-sample endpoint comparisons.
            if S::IS_INTEGER && D::IS_INTEGER && scale != 0. {
                let store =
                    |x: $real| D::nearest((x - lo).mul_add(scale, start).max(lower).min(upper));
                if store(hi).into() == D::nearest(end).into() {
                    return cpu_kernel!(
                        with_avx2_fma,
                        S::EXACT_IN_F32 && D::EXACT_IN_F32,
                        map_into(src, dst, |sample| store(sample.into() as $real))
                    );
                }
            }
            map_into(src, dst, |sample| {
                let x = sample.into() as $real;
                let y = if x <= lo {
                    start
                } else if x >= hi {
                    end
                } else {
                    (x - lo).mul_add(scale, start).clamp(lower, upper)
                };
                D::nearest(y)
            })
        }};
    }
    if S::EXACT_IN_F32 && D::EXACT_IN_F32 {
        // CPU tuning: widening the final value scalarizes M1 integer stores.
        stretch!(f32)
    } else {
        stretch!(f64)
    }
}
