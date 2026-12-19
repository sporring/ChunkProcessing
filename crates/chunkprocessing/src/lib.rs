//! Experimental dense CPU operations. No FFI or commitment to a public ABI.
#![forbid(unsafe_code)]

mod threshold;
pub use threshold::{threshold_into, Comparison, LengthMismatch};
