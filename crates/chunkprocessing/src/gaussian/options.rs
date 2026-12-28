use crate::Boundary;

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

/// Independent choices for [super::Gaussian::with_options].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaussianOptions {
    /// Pass scheduling, independent of coefficient storage.
    pub order: PassOrder,
    /// Physical exterior at each pass.
    pub boundary: Boundary,
    /// Precision for coefficients and sums.
    pub precision: Precision,
    /// Integer conversion at the end of each pass.
    pub rounding: Rounding,
    /// Support when explicit radii are absent.
    pub support: GaussianSupport,
}

impl GaussianOptions {
    /// Compact Float32 smoothing with nearest-even stores, as used for structure tensors.
    pub const XYZ_ZERO: Self = Self {
        order: PassOrder::Xyz,
        boundary: Boundary::Zero,
        precision: Precision::F32,
        rounding: Rounding::NearestEven,
        support: GaussianSupport::Compact,
    };

    /// Four-sigma Float64 smoothing with truncating stores for the whole-array adapters.
    pub const ZYX_REFLECT: Self = Self {
        order: PassOrder::Zyx,
        boundary: Boundary::Reflect,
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

impl Default for GaussianOptions {
    fn default() -> Self {
        Self::ZYX_REFLECT
    }
}
