#[cfg(doc)]
use super::Gaussian;

/// Order of the active one-dimensional passes. Parameters remain ZYX.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassOrder {
    /// Contiguous axis first. Retain filtered XY planes for Z.
    Xyz,
    /// Depth first. Retain at most two intermediate planes.
    Zyx,
}

/// Coefficient normalization and accumulation precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// Float32 coefficients and one fused operation per tap.
    F32,
    /// Float64 coefficients and one fused operation per symmetric pair.
    F64,
}

/// Conversion to the integer image type after each pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// Round to nearest, breaking ties toward even.
    NearestEven,
    /// Discard the fractional part toward zero.
    Truncate,
}

/// Automatic Gaussian support when the caller omits explicit radii.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianSupport {
    /// Round ceil(2σ + 1) up to an odd length.
    Compact,
    /// Radius floor(4σ + 0.5).
    FourSigma,
}

/// Choose how [Gaussian::with_options] constructs the kernel and evaluates each pass.
/// Both presets use zero at physical edges unless you change the filter with
/// [Gaussian::boundary] or [Gaussian::boundaries].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaussianNumerics {
    /// Pass scheduling, independent of coefficient storage.
    pub order: PassOrder,
    /// Precision for coefficients and sums.
    pub precision: Precision,
    /// Integer conversion at the end of each pass.
    pub rounding: Rounding,
    /// Support when explicit radii are absent.
    pub support: GaussianSupport,
}

impl GaussianNumerics {
    /// Filter X, Y, then Z with compact support, Float32 arithmetic and nearest-even integer stores.
    pub const COMPACT_F32: Self = Self {
        order: PassOrder::Xyz,
        precision: Precision::F32,
        rounding: Rounding::NearestEven,
        support: GaussianSupport::Compact,
    };

    /// Filter Z, Y, then X with four-sigma support, Float64 arithmetic and truncating integer stores. This is the default.
    pub const FOUR_SIGMA_F64: Self = Self {
        order: PassOrder::Zyx,
        precision: Precision::F64,
        rounding: Rounding::Truncate,
        support: GaussianSupport::FourSigma,
    };

    pub(super) fn dense_compatible(self) -> bool {
        self.order == PassOrder::Zyx
            && self.precision == Precision::F64
            && self.rounding == Rounding::Truncate
    }
}

impl Default for GaussianNumerics {
    fn default() -> Self {
        Self::FOUR_SIGMA_F64
    }
}
