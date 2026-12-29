//! Shared real-first complex storage for spectra and transforms.
pub use num_complex::Complex;

/// One single-precision complex sample. All spectral helpers and FFT plans
/// borrow this type directly. Its two Float32 fields `re` and `im` occupy
/// eight consecutive bytes, matching NumPy `complex64`.
pub type Complex32 = Complex<f32>;

/// A double-precision complex sample with Float64 fields `re` and `im`.
/// Use for storage and arithmetic. Current FFT kernels accept [Complex32].
pub type Complex64 = Complex<f64>;
