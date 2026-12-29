use super::map_into;
use crate::{region::Result, types::check_lengths, view::matching, View, ViewMut, Window};

/// Choice of strict or inclusive threshold at equality.
#[derive(Clone, Copy, Debug)]
pub enum Comparison {
    /// Test strict greater-than.
    Greater,
    /// Include samples equal to the threshold.
    GreaterOrEqual,
}

/// Write a byte mask using the selected strict or inclusive comparison.
/// A contiguous chunk of any positive length can use a one-dimensional view.
/// For a subset or a list of owners use [crate::threshold_windowed_into].
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `level` — Threshold in source units. The comparison determines the result at equality.
/// * `comparison` — Select `>` or `>=`. For floating inputs a NaN comparison is false.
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
/// * `comparison` — Select `>` or `>=`. For floating inputs a NaN comparison is false.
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
    // CPU tuning (notes/CPU.md): select once per slice. The M1 release build
    // computed both masks when the match was inside the sample loop.
    let pairs = input.iter().zip(output);
    match comparison {
        Comparison::Greater => {
            for (&sample, dst) in pairs {
                *dst = u8::from(sample > level);
            }
        }
        Comparison::GreaterOrEqual => {
            for (&sample, dst) in pairs {
                *dst = u8::from(sample >= level);
            }
        }
    }
    Ok(())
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

/// Compare equal-length inputs and write byte 1 for true and 0 for false.
///
/// # Arguments
///
/// * `a` — First operand in sample order.
/// * `b` — Second operand in sample order.
/// * `op` — Operation to apply in operand order.
/// * `out` — Writable result storage with one element per active input position.
pub fn compare_into<T: PartialOrd>(a: &[T], b: &[T], op: Relation, out: &mut [u8]) -> Result<()> {
    check_lengths(out.len(), [a.len(), b.len()])?;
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
