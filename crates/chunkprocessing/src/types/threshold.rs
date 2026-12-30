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
pub(crate) fn compare_into<T: PartialOrd>(
    a: &[T],
    b: &[T],
    comparison: Comparison,
    out: &mut [u8],
) -> Result<()> {
    check_lengths(out.len(), [a.len(), b.len()])?;
    compare_run(a.iter().zip(b).zip(out), comparison);
    Ok(())
}

impl<const D: usize> crate::View<'_, f32, D> {
    /// Select Float32 intensities in a closed interval and write a binary mask.
    /// NaN samples are outside. Reversed or NaN bounds give an empty selection.
    ///
    /// * `[lo, hi]` — Inclusive lower and upper limits.
    /// * `dst` — Matching byte or packed mask. Input must be contiguous at the origin.
    pub fn range_into(self, [lo, hi]: [f32; 2], dst: crate::BinaryViewMut<D>) -> Result<()> {
        let src = self.into_packed()?;
        dst.produce(self.shape(), |i, out| {
            for (&x, d) in src[i..i + out.len()].iter().zip(out) {
                *d = u8::from(lo <= x && x <= hi);
            }
        })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/threshold.rs"]
mod tests;
