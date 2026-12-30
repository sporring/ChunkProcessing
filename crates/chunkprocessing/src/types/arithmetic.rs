use crate::{
    region::Result,
    types::{Arithmetic, Operand},
    ImageError, Shape, View, ViewMut,
};

enum Input<'a> {
    Samples(&'a [f32]),
    Scalar(f32),
}

impl<'a, const D: usize> View<'a, f32, D> {
    /// Combine this image with another image or a constant, sample by sample.
    /// Checked division rejects either sign of zero before writing any result.
    ///
    /// * `rhs` — A Float32 value or a contiguous image of the same shape.
    /// * `op` — Operation with this image on the left.
    /// * `dst` — Contiguous result of the same shape. All images start at the origin.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::types::{Arithmetic, Operand, Shape, View, ViewMut};
    /// let shape = Shape::new([2])?;
    /// let image = View::new(&[2., 4.], shape)?;
    /// let mut result = [0.; 2];
    /// image.arithmetic_into(8., Arithmetic::Divide, ViewMut::new(&mut result, shape)?)?;
    /// assert_eq!(result, [0.25, 0.5]); // true
    /// Operand::Scalar(8.).arithmetic_into(image, Arithmetic::Divide, ViewMut::new(&mut result, shape)?)?;
    /// assert_eq!(result, [4., 2.]); // true
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn arithmetic_into(
        self,
        rhs: impl Into<Operand<'a, D>>,
        op: Arithmetic,
        dst: ViewMut<f32, D>,
    ) -> Result<()> {
        Operand::Image(self).arithmetic_into(rhs, op, dst)
    }
}

impl<'a, const D: usize> Operand<'a, D> {
    fn input(self, shape: Shape<D>) -> Result<Input<'a>> {
        Ok(match self {
            Self::Image(v) => Input::Samples(v.packed_for(shape)?),
            Self::Scalar(x) => Input::Scalar(x),
        })
    }

    /// Apply arithmetic with this operand on the left, for example a constant divided by an image.
    ///
    /// * `rhs` — A Float32 scalar or a contiguous image at the origin.
    /// * `op` — Operation in left-to-right order.
    /// * `dst` — Contiguous image at the origin. Its shape defines the extent for both operands.
    #[inline]
    pub fn arithmetic_into(
        self,
        rhs: impl Into<Operand<'a, D>>,
        op: Arithmetic,
        dst: ViewMut<f32, D>,
    ) -> Result<()> {
        let shape = dst.shape();
        arithmetic(
            self.input(shape)?,
            rhs.into().input(shape)?,
            op,
            dst.into_packed()?,
        )
    }
}

fn arithmetic(a: Input, b: Input, op: Arithmetic, out: &mut [f32]) -> Result<()> {
    use Input::*;
    if matches!(op, Arithmetic::Divide)
        && match b {
            Samples(v) => v.contains(&0.),
            Scalar(x) => x == 0.,
        }
    {
        return Err(ImageError::Kernel);
    }
    // Dispatch span/scalar layout once. The arithmetic loops operate
    // directly on slices without expanding either scalar into a buffer.
    fn apply(a: Input, b: Input, out: &mut [f32], f: impl Fn(f32, f32) -> f32) {
        match (a, b) {
            (Samples(x), Samples(y)) => {
                for ((&u, &v), d) in x.iter().zip(y).zip(out) {
                    *d = f(u, v)
                }
            }
            (Samples(x), Scalar(y)) => {
                for (&u, d) in x.iter().zip(out) {
                    *d = f(u, y)
                }
            }
            (Scalar(x), Samples(y)) => {
                for (&v, d) in y.iter().zip(out) {
                    *d = f(x, v)
                }
            }
            (Scalar(x), Scalar(y)) => out.fill(f(x, y)),
        }
    }
    use Arithmetic::*;
    match op {
        Add => apply(a, b, out, |x, y| x + y),
        Subtract => apply(a, b, out, |x, y| x - y),
        Multiply => apply(a, b, out, |x, y| x * y),
        MinimumRight => apply(a, b, out, |x, y| if x < y { x } else { y }),
        MaximumRight => apply(a, b, out, |x, y| if x > y { x } else { y }),
        Divide | DivideIeee => apply(a, b, out, |x, y| x / y),
        Minimum => apply(a, b, out, f32::min),
        Maximum => apply(a, b, out, f32::max),
    }
    Ok(())
}
