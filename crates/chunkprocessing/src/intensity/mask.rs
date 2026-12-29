use super::map_into;
use crate::{region::Result, types::check_lengths};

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

/// Select the input where the mask is nonzero and the outside value elsewhere.
///
/// # Arguments
///
/// * `a` — First operand in sample order.
/// * `mask` — One mask value per sample. Nonzero selects foreground.
/// * `outside` — Replacement value where the mask is false.
/// * `out` — Writable result storage with one element per active input position.
pub fn mask_into<T: Copy>(a: &[T], mask: &[u8], outside: T, out: &mut [T]) -> Result<()> {
    check_lengths(out.len(), [a.len(), mask.len()])?;
    for ((&x, &m), d) in a.iter().zip(mask).zip(out) {
        *d = if m == 0 { outside } else { x }
    }
    Ok(())
}
/// Apply the selected bitwise operation to each pair of input bytes and write a separate output
/// slice.
///
/// # Arguments
///
/// * `a` — First operand in sample order.
/// * `b` — Second operand in sample order.
/// * `op` — Operation to apply in operand order.
/// * `out` — Writable result storage with one element per active input position.
pub fn logic_into(a: &[u8], b: &[u8], op: Logic, out: &mut [u8]) -> Result<()> {
    check_lengths(out.len(), [a.len(), b.len()])?;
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

/// Write 1 where the input byte is zero and 0 elsewhere.
///
/// # Arguments
///
/// * `a` — First operand in sample order.
/// * `out` — Writable result storage with one element per active input position.
pub fn not_into(a: &[u8], out: &mut [u8]) -> Result<()> {
    map_into(a, out, |x| u8::from(x == 0))
}
