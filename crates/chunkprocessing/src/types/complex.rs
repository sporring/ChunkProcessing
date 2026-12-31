//! Shared real-first complex storage for spectra and transforms.
use super::{check_lengths, region::Result};
pub use num_complex::Complex;

/// One single-precision complex sample. All spectral helpers and FFT plans
/// borrow this type directly. Its two Float32 fields `re` and `im` occupy
/// eight consecutive bytes, matching NumPy `complex64`.
pub type Complex32 = Complex<f32>;

/// A double-precision complex sample with Float64 fields `re` and `im`.
/// Use for storage and arithmetic. Current FFT kernels accept [Complex32].
pub type Complex64 = Complex<f64>;

/// Combine real and imaginary channels into a caller-owned array of complex samples.
///
/// For a single sample use [`Complex32::new`]. This function pairs corresponding
/// entries in one pass without allocating. All three slices must have equal lengths.
/// A length mismatch returns [`ImageError::Buffer`](crate::ImageError::Buffer)
/// before any writes.
///
/// # Arguments
///
/// * `real` — Real components in sample order.
/// * `imaginary` — Imaginary components in the same order.
/// * `dst` — One [`Complex32`] per pair. Each component rounds once to Float32.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::types::{complex_from_cartesian_into, Complex32};
/// let mut samples = [Complex32::default(); 2];
/// complex_from_cartesian_into(&[3., 1.], &[4., -2.], &mut samples)?;
/// assert_eq!(samples[0], Complex32::new(3., 4.)); // true
/// # Ok(())
/// # }
/// ```
pub fn complex_from_cartesian_into(
    real: &[f64],
    imaginary: &[f64],
    dst: &mut [Complex32],
) -> Result<()> {
    check_lengths(dst.len(), [real.len(), imaginary.len()])?;
    for ((&re, &im), d) in real.iter().zip(imaginary).zip(dst) {
        *d = Complex32::new(re as f32, im as f32);
    }
    Ok(())
}

/// Convert magnitudes and phase angles into a caller-owned array of complex samples.
///
/// For a single sample use [`Complex32::from_polar`]. This function computes
/// `(r cos θ, r sin θ)` in Float64 without allocating. All three slices must have
/// equal lengths. A mismatch returns [`ImageError::Buffer`](crate::ImageError::Buffer)
/// before any writes.
///
/// # Arguments
///
/// * `magnitude` — Radial factors `r` in sample order.
/// * `phase` — Angles `θ` in radians in the same order.
/// * `dst` — One [`Complex32`] per pair. Each component rounds once to Float32.
pub fn complex_from_polar_into(
    magnitude: &[f64],
    phase: &[f64],
    dst: &mut [Complex32],
) -> Result<()> {
    check_lengths(dst.len(), [magnitude.len(), phase.len()])?;
    for ((&r, &theta), d) in magnitude.iter().zip(phase).zip(dst) {
        let (sin, cos) = theta.sin_cos();
        *d = Complex32::new((cos * r) as f32, (sin * r) as f32);
    }
    Ok(())
}
