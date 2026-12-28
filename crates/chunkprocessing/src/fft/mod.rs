//! Fourier transforms and complex samples.
//!
//! Every build provides [FftPlan] and operations on real-imaginary pairs
//! such as [compose_into] and [component_into].
//! Enable the `fft` feature for planned volume and batched transforms.
//! Use `complex_into` for one transform or reuse a `Plan` and caller scratch.
mod spectra;
#[cfg(feature = "fft")]
mod transforms;

pub use crate::types::Complex;
#[cfg(feature = "fft")]
pub use crate::types::Complex32;
pub use spectra::{component_into, compose_into, conjugate_into, shift_into, Component, FftPlan};
#[cfg(feature = "fft")]
pub use transforms::*;
