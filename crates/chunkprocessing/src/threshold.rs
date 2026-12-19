#[derive(Clone, Copy, Debug)]
pub enum Comparison {
    Greater,
    GreaterOrEqual,
}

#[derive(Debug, PartialEq, Eq)]
pub struct LengthMismatch;

/// Write a dense 0/1 mask into caller-owned storage. The caller chooses the
/// comparison and is responsible for preserving the image shape.
pub fn threshold_into(
    input: &[u16],
    level: u16,
    comparison: Comparison,
    output: &mut [u8],
) -> Result<(), LengthMismatch> {
    if input.len() != output.len() {
        return Err(LengthMismatch);
    }
    for (&sample, dst) in input.iter().zip(output) {
        *dst = u8::from(match comparison {
            Comparison::Greater => sample > level,
            Comparison::GreaterOrEqual => sample >= level,
        });
    }
    Ok(())
}
