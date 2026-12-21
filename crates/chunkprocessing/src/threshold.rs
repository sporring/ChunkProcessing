/// Choice of strict or inclusive threshold at equality.
#[derive(Clone, Copy, Debug)]
pub enum Comparison {
    /// Test strict greater-than.
    Greater,
    /// Include samples equal to the threshold.
    GreaterOrEqual,
}

/// Input and mask lengths differ.
#[derive(Debug, PartialEq, Eq)]
pub struct LengthMismatch;

/// Write a dense 0/1 mask into caller-owned storage. The caller chooses the
/// comparison and is responsible for preserving the image shape.
///
/// # Errors
///
/// Returns [LengthMismatch] before writing if the slice lengths differ.
///
/// # Examples
///
/// ```
/// use chunkprocessing::{threshold_into, Comparison};
/// let mut mask = [0; 3];
/// threshold_into(&[4u16, 5, 6], 5, Comparison::Greater, &mut mask).unwrap();
/// assert_eq!(mask, [0, 0, 1]);
/// ```
pub fn threshold_into<T: Copy + PartialOrd>(
    input: &[T],
    level: T,
    comparison: Comparison,
    output: &mut [u8],
) -> Result<(), LengthMismatch> {
    if input.len() != output.len() {
        return Err(LengthMismatch);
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
