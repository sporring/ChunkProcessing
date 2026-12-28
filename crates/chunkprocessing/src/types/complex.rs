/// Complex sample for [spectral operations](crate::fft), ordered
/// `[real, imaginary]`. Both components are native-endian Float32 values.
pub type Complex = [f32; 2];

/// Native RustFFT sample with Float32 fields `re` and `im` in that order.
/// Available with the `fft` feature. Use this type directly for transform
/// inputs, outputs and complex scratch.
#[cfg(feature = "fft")]
pub use rustfft::num_complex::Complex32;
