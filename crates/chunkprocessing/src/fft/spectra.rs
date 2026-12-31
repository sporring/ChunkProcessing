//! Pointwise spectral operations and frequency shifts.
use super::Complex32;
use crate::{region::Result, ImageError, View, ViewMut};

/// Shift each frequency axis into a separate destination. Both views must
/// be contiguous, start at the origin and have matching extents.
///
/// # Arguments
///
/// * `src` — Borrowed samples in contiguous row-major order.
/// * `dst` — Separate storage of the matching logical size.
pub fn shift_into<const D: usize>(
    src: View<Complex32, D>,
    dst: ViewMut<Complex32, D>,
) -> Result<()> {
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    let [d, h, w] = src.shape().extents().map(|n| n as usize);
    let dst = dst.packed_for(src.shape())?;
    let src = src.into_packed()?;
    for (i, row) in src.chunks_exact(w).enumerate() {
        let y = (i % h + h / 2) % h;
        let z = (i / h + d / 2) % d;
        let base = (z * h + y) * w;
        let (left, right) = dst[base..base + w].split_at_mut(w / 2);
        let (first, last) = row.split_at(right.len());
        left.copy_from_slice(last);
        right.copy_from_slice(first);
    }
    Ok(())
}

/// Real-valued representation to extract from complex samples.
#[derive(Debug, Clone, Copy)]
pub enum Component {
    /// Real component.
    Real,
    /// Imaginary component.
    Imaginary,
    /// Euclidean modulus.
    Magnitude,
    /// Phase angle in radians.
    Phase,
}

/// Extract the requested scalar component of each complex sample.
///
/// # Arguments
///
/// * `src` — Borrowed samples in contiguous row-major order.
/// * `component` — Scalar quantity to extract from each complex sample.
/// * `dst` — Separate storage of the matching logical size.
pub fn component_into(src: &[Complex32], component: Component, dst: &mut [f32]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(ImageError::Buffer);
    }
    for (&Complex32 { re: x, im: y }, d) in src.iter().zip(dst) {
        *d = match component {
            Component::Real => x,
            Component::Imaginary => y,
            Component::Magnitude => x.hypot(y),
            // CPU numerics: atan2f(-0,-1) on the M1 gave one ulp below
            // the nearest f32 magnitude of pi. Make both lips explicit.
            Component::Phase if y == 0. && x.is_sign_negative() => std::f32::consts::PI.copysign(y),
            Component::Phase => y.atan2(x),
        }
    }
    Ok(())
}
/// Negate each imaginary component and preserve the real part.
///
/// # Arguments
///
/// * `src` — Borrowed samples in contiguous row-major order.
/// * `dst` — Separate storage of the matching logical size.
pub fn conjugate_into(src: &[Complex32], dst: &mut [Complex32]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(ImageError::Buffer);
    }
    for (v, d) in src.iter().zip(dst) {
        *d = v.conj();
    }
    Ok(())
}
