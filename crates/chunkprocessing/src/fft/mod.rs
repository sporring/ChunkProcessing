//! Fourier transforms and complex samples.
//!
//! Every build provides [Complex32] and spectral operations
//! such as [compose_into] and [component_into].
//! Enable the `fft` feature for planned volume and batched transforms.
//! Use `complex_into` for one transform or reuse a `Plan` and caller scratch.
mod spectra;
#[cfg(feature = "fft")]
mod transforms;

pub use crate::types::{Complex, Complex32, Complex64};
pub use spectra::{component_into, compose_into, conjugate_into, shift_into, Component};
#[cfg(feature = "fft")]
pub use transforms::*;
