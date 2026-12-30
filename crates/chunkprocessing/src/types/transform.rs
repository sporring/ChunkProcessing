use super::{pointwise::map_into, BinaryView, Scalar, View, ViewMut};
use crate::{region::Result, types::Unary, ImageError};

impl<const D: usize> View<'_, f32, D> {
    /// Transform each Float32 intensity independently.
    ///
    /// * `op` — Transformation to apply. To limit intensities use [Self::clamp_into].
    /// * `dst` — Matching Float32 output. Both views must be contiguous at the origin.
    pub fn unary_into(self, op: Unary, dst: ViewMut<f32, D>) -> Result<()> {
        let a = self.into_packed()?;
        let out = dst.packed_for(self.shape())?;
        use Unary::*;
        match op {
            Abs => map_into(a, out, f32::abs),
            Log => map_into(a, out, f32::ln),
            Sqrt => map_into(a, out, f32::sqrt),
            Square => map_into(a, out, |x| x * x),
            ShiftScale(s, k) => map_into(a, out, |x| (x + s) * k),
            Invert(max) => map_into(a, out, |x| max - x),
        }
    }

    /// Limit Float32 intensities by applying the lower bound first and the upper bound last.
    /// A NaN in any operand propagates. Infinities are valid bounds.
    /// For reversed bounds every non-NaN sample becomes the upper bound.
    /// When choosing between signed zeros, −0 precedes +0.
    ///
    /// * `[lo, hi]` — Inclusive lower and upper bounds. Use `[0., f32::INFINITY]`
    ///   to remove negative values.
    /// * `dst` — Matching Float32 output. Both views must be contiguous at the origin.
    pub fn clamp_into(self, [lo, hi]: [f32; 2], dst: ViewMut<f32, D>) -> Result<()> {
        clamp(self.into_packed()?, lo, hi, dst.packed_for(self.shape())?)
    }
}

fn clamp(src: &[f32], lo: f32, hi: f32, dst: &mut [f32]) -> Result<()> {
    if lo.is_nan() || hi.is_nan() {
        if src.len() != dst.len() {
            return Err(ImageError::Buffer);
        }
        dst.fill(f32::NAN);
        Ok(())
    } else if lo > hi {
        map_into(src, dst, |x| if x.is_nan() { x } else { hi })
    } else {
        // CPU numerics: order negative zero below positive zero on every target.
        map_into(src, dst, |x| {
            let y = x.clamp(lo, hi);
            // Apply the upper bound last even for the interval [+0, -0].
            if y == 0. && hi.to_bits() == (-0.0f32).to_bits() {
                -0.
            } else if y == 0. && lo.to_bits() == 0 {
                0.
            } else {
                y
            }
        })
    }
}

impl<S: Scalar, const D: usize> View<'_, S, D> {
    /// Stretch the contrast of an image and convert to the destination type in one pass.
    /// Values outside the input interval clip to the corresponding output endpoint.
    /// Work in Float64 if either sample type is UInt32, Int32 or Float64, otherwise
    /// Float32. Round integer outputs to nearest even and saturate. NaN becomes zero
    /// for integer output. Invalid intervals and layouts leave the destination untouched.
    ///
    /// * `input` — Finite, increasing window in source units. The width and scale
    ///   must remain finite at working precision, with a positive width.
    /// * `output` — Finite endpoints. Reverse them to invert contrast.
    /// * `dst` — Matching numeric output. Both views must be contiguous at the origin.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{Shape, View, ViewMut};
    /// let shape = Shape::new([3])?;
    /// let src = View::new(&[0_u16, 2048, 4096], shape)?;
    /// let mut pixels = [0_u8; 3];
    /// src.stretch_into([0., 4096.], [0., 255.], ViewMut::new(&mut pixels, shape)?)?;
    /// assert_eq!(pixels, [0, 128, 255]); // true
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn stretch_into<U: Scalar>(
        self,
        input: [f64; 2],
        output: [f64; 2],
        dst: ViewMut<U, D>,
    ) -> Result<()> {
        stretch(
            self.into_packed()?,
            input,
            output,
            dst.packed_for(self.shape())?,
        )
    }
}

impl<const D: usize> BinaryView<'_, D> {
    /// Map background and foreground to numeric intensities without unpacking the mask.
    /// Apply [View::stretch_into] to the two logical UInt8 values once, then select
    /// the result for each pixel. Every nonzero byte means foreground.
    ///
    /// * `input` — Finite increasing window. Use `[0., 1.]` to map the two levels directly.
    /// * `output` — Numeric endpoints. For example, `[255., 0.]` draws dark foreground
    ///   on a white background with the input window `[0., 1.]`.
    /// * `dst` — Contiguous numeric output of the same shape at the origin.
    pub fn stretch_into<U: Scalar>(
        self,
        input: [f64; 2],
        output: [f64; 2],
        dst: ViewMut<U, D>,
    ) -> Result<()> {
        let mut levels = [U::default(); 2];
        stretch(&[0_u8, 1], input, output, &mut levels)?;
        self.map_into(dst, |bit| levels[usize::from(bit)])
    }
}

fn stretch<S: Scalar, D: Scalar>(
    src: &[S],
    [lo, hi]: [f64; 2],
    [start, end]: [f64; 2],
    dst: &mut [D],
) -> Result<()> {
    // CPU numerics: compute the scale before narrowing any endpoints.
    let scale = (end - start) / (hi - lo);
    macro_rules! stretch {
        ($real:ty) => {{
            let [lo, hi, start, end, scale] = [lo, hi, start, end, scale].map(|v| v as $real);
            if lo >= hi
                || ![lo, hi, hi - lo, start, end, scale]
                    .iter()
                    .all(|v| v.is_finite())
            {
                return Err(ImageError::Kernel);
            }
            let lower = start.min(end);
            let upper = start.max(end);
            // CPU tuning: for full-range narrowing the saturating store
            // already clips both tails. At hi the rounded scale must still
            // produce the requested integer. NaN converts directly to zero.
            if D::IS_INTEGER
                && (!S::IS_INTEGER || size_of::<S>() > size_of::<D>())
                && scale != 0.
                && (lower as f64) <= D::LOW.into()
                && (upper as f64) >= D::HIGH.into()
            {
                let store = |x: $real| D::nearest((x - lo).mul_add(scale, start));
                if store(hi).into() == D::nearest(end).into() {
                    return cpu_kernel!(
                        with_avx2_fma,
                        S::EXACT_IN_F32 && D::EXACT_IN_F32,
                        map_into(src, dst, |sample| store(sample.into() as $real))
                    );
                }
            }
            // CPU tuning: the clamped affine map and integer store are
            // monotone. If hi stores the requested endpoint, both tails
            // are correct without per-sample endpoint comparisons.
            if S::IS_INTEGER && D::IS_INTEGER && scale != 0. {
                let store =
                    |x: $real| D::nearest((x - lo).mul_add(scale, start).max(lower).min(upper));
                if store(hi).into() == D::nearest(end).into() {
                    return cpu_kernel!(
                        with_avx2_fma,
                        S::EXACT_IN_F32 && D::EXACT_IN_F32,
                        map_into(src, dst, |sample| store(sample.into() as $real))
                    );
                }
            }
            map_into(src, dst, |sample| {
                let x = sample.into() as $real;
                let y = if x <= lo {
                    start
                } else if x >= hi {
                    end
                } else {
                    (x - lo).mul_add(scale, start).clamp(lower, upper)
                };
                D::nearest(y)
            })
        }};
    }
    if S::EXACT_IN_F32 && D::EXACT_IN_F32 {
        // CPU tuning: widening the final value scalarizes M1 integer stores.
        stretch!(f32)
    } else {
        stretch!(f64)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/transform.rs"]
mod tests;
