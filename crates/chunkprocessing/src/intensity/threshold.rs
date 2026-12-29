use super::map_into;
use crate::{region::Result, types::check_lengths, Comparison};

// One contiguous run can span many planes. The checked views select
// its exact length and exclude row padding and unused pool capacity.
#[inline]
pub(crate) fn run<T: Copy + PartialOrd>(
    input: &[T],
    level: T,
    comparison: Comparison,
    output: &mut [u8],
) -> crate::region::Result<()> {
    if input.len() != output.len() {
        return Err(crate::ImageError::Buffer);
    }
    compare_run(
        input.iter().zip(output).map(|(x, d)| ((x, &level), d)),
        comparison,
    );
    Ok(())
}

// CPU tuning: select the operator once per run. A per-sample match made
// the M1 compute multiple masks. The right operand specializes to either
// a scalar or a corresponding sample, without a broadcast buffer.
#[inline]
fn compare_run<'a, T: PartialOrd + 'a>(
    pairs: impl Iterator<Item = ((&'a T, &'a T), &'a mut u8)>,
    comparison: Comparison,
) {
    match comparison {
        Comparison::Equal => pairs.for_each(|((x, y), d)| *d = u8::from(x == y)),
        Comparison::NotEqual => pairs.for_each(|((x, y), d)| *d = u8::from(x != y)),
        Comparison::Less => pairs.for_each(|((x, y), d)| *d = u8::from(x < y)),
        Comparison::LessOrEqual => pairs.for_each(|((x, y), d)| *d = u8::from(x <= y)),
        Comparison::Greater => pairs.for_each(|((x, y), d)| *d = u8::from(x > y)),
        Comparison::GreaterOrEqual => pairs.for_each(|((x, y), d)| *d = u8::from(x >= y)),
    }
}

/// Compare equal-length inputs and write byte 1 for true and 0 for false.
///
/// # Arguments
///
/// * `a` — First operand in sample order.
/// * `b` — Second operand in sample order.
/// * `comparison` — Compare each sample of `a` with its counterpart in `b` using [Comparison].
/// * `out` — Writable result storage with one element per active input position.
pub fn compare_into<T: PartialOrd>(
    a: &[T],
    b: &[T],
    comparison: Comparison,
    out: &mut [u8],
) -> Result<()> {
    check_lengths(out.len(), [a.len(), b.len()])?;
    compare_run(a.iter().zip(b).zip(out), comparison);
    Ok(())
}

/// Write 1 for values in the closed interval and 0 otherwise.
///
/// # Arguments
///
/// * `a` — First operand in sample order.
/// * `[lo, hi]` — Lower and upper input limits, in increasing order.
/// * `out` — Writable result storage with one element per active input position.
pub fn range_into(a: &[f32], [lo, hi]: [f32; 2], out: &mut [u8]) -> Result<()> {
    map_into(a, out, |x| u8::from(lo <= x && x <= hi))
}

#[cfg(test)]
#[path = "../../tests/unit/threshold.rs"]
mod tests;
