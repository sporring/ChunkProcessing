/// Choice of strict or inclusive threshold at equality.
#[derive(Clone, Copy, Debug)]
pub enum Comparison {
    /// Test strict greater-than.
    Greater,
    /// Include samples equal to the threshold.
    GreaterOrEqual,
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
    // CPU tuning (docs/CPU.md): select once per slice. The M1 release build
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

#[cfg(test)]
#[path = "../tests/unit/threshold.rs"]
mod tests;
