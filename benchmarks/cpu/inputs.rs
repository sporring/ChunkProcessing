//! Shared deterministic input for the independent and paired probes.
pub(super) fn data(n: usize) -> Vec<u16> {
    let mut state = 37u32;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) as u16
        })
        .collect()
}
