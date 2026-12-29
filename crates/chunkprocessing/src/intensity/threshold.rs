use super::map_into;
use crate::{
    region::Result, types::check_lengths, view::matching, Comparison, View, ViewMut, Window,
};

/// Compare samples with one threshold and write a byte mask.
/// A contiguous chunk of any positive length can use a one-dimensional view.
/// For a subset or a list of owners use [crate::threshold_windowed_into].
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `level` — Threshold in source units. The comparison determines the result at equality.
/// * `comparison` — Compare each sample with `level` using [Comparison].
/// * `dst` — Matching byte view. A passing sample writes 1, any other sample writes 0.
///
/// ```
/// use chunkprocessing::{Shape, threshold_into, Comparison, View, ViewMut};
/// let shape = Shape::new([2, 1, 2])?;
/// let input = View::new(&[4u16, 5, 6, 7], shape)?;
/// let mut mask = [0; 4];
/// threshold_into(input, 5, Comparison::Greater, ViewMut::new(&mut mask, shape)?)?;
/// assert_eq!(mask, [0, 0, 1, 1]);
/// # Ok::<(),chunkprocessing::ImageError>(())
/// ```
#[inline]
pub fn threshold_into<const D: usize, T: Copy + PartialOrd>(
    src: View<T, D>,
    level: T,
    comparison: Comparison,
    dst: ViewMut<u8, D>,
) -> Result<()> {
    let window = matching(src, &dst)?;
    // CPU tuning: a rank-one view is always one contiguous run. Skip
    // general window traversal for short spans from the bindings.
    if D == 1 {
        let mut dst = dst;
        return run(src.row([0; D]), level, comparison, dst.row_mut([0; D]));
    }
    threshold_windowed_into(window, level, comparison, dst)
}

/// Compare only the requested output region and write byte 0 or 1 for each sample.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `level` — Threshold in source units. The comparison determines the result at equality.
/// * `comparison` — Compare each sample with `level` using [Comparison].
/// * `dst` — Output view defining the requested global region.
pub fn threshold_windowed_into<const D: usize, T: Copy + PartialOrd>(
    src: Window<T, D>,
    level: T,
    comparison: Comparison,
    dst: ViewMut<u8, D>,
) -> Result<()> {
    src.map_runs(dst, |s, d| {
        run(s, level, comparison, d).expect("equal run lengths");
    })
}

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
