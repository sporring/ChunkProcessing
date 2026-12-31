//! Fourier transforms and complex samples.
//!
//! Build [Complex32] samples from [real and imaginary channels](crate::types::complex_from_cartesian_into)
//! or [magnitude and phase](crate::types::complex_from_polar_into) in any build.
//! Use [component_into] to extract a scalar field.
//!
//! Enable the `fft` feature for Fourier transforms. For complex data, use
//! `forward_into` and `inverse_into` with a separate destination or
//! `forward_in_place` and `inverse_in_place` to replace the input.
//! For real images, use `forward_real_into` and `inverse_real_into`.
//! The corresponding `_destructive_into` calls reuse the input as workspace.
//! Reuse a `Plan` and caller scratch for repeated transforms.
//! Use YX for planes and ZYX for volumes. Only the X extent changes
//! in a real forward transform, from W to floor(W/2) + 1.
mod spectra;
#[cfg(feature = "fft")]
mod transforms;

pub use crate::types::{Complex, Complex32, Complex64};
pub use spectra::{component_into, conjugate_into, shift_into, Component};
#[cfg(feature = "fft")]
pub use transforms::*;
