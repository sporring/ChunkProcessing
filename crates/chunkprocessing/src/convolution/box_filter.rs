use super::{Gaussian, GaussianNumerics};
use crate::{region::Result, Boundary, ImageError, Scalar, Shape, View, ViewMut, Window};

/// Average a rectangular neighborhood using one uniform convolution per axis.
///
/// Supply the radii in ZYX order. The filter runs X, Y, then Z with Float32
/// weights and sums. Integer samples round to nearest even after each pass.
/// The divisor includes exterior samples, which default to zero.
///
/// ```
/// use chunkprocessing::{convolution, Shape, View, ViewMut};
/// let shape = Shape::new([1, 1, 3])?;
/// let src = View::new(&[3f32, 6., 9.], shape)?;
/// let mut dst = [0.; 3];
/// convolution::Box::new([0, 0, 1])?.convolve(src, ViewMut::new(&mut dst, shape)?)?;
/// assert_eq!(dst, [3., 6., 5.]); // true
/// # Ok::<(), chunkprocessing::ImageError>(())
/// ```
pub struct Box(Gaussian);

impl Box {
    /// Prepare three uniform kernels for repeated use.
    ///
    /// * `radius` — Half widths along Z, Y and X. Each axis uses 2r + 1 taps.
    pub fn new(radius: [usize; 3]) -> Result<Self> {
        let mut weights = [Vec::new(), Vec::new(), Vec::new()];
        for (v, r) in weights.iter_mut().zip(radius) {
            let n = r
                .checked_mul(2)
                .and_then(|x| x.checked_add(1))
                .ok_or(ImageError::Overflow)?;
            v.try_reserve_exact(n).map_err(|_| ImageError::Overflow)?;
            v.resize(n, f64::from(1f32 / n as f32));
        }
        Ok(Self(Gaussian {
            numerics: GaussianNumerics::COMPACT_F32,
            boundaries: [Boundary::Constant(0.); 3],
            weights,
        }))
    }

    /// Choose how to extend the image on all three axes.
    ///
    /// * `boundary` — Sampling rule, with a finite value for constant extension.
    #[must_use]
    pub fn boundary(self, boundary: Boundary) -> Self {
        Self(self.0.boundary(boundary))
    }

    /// Set a separate extension for each one-dimensional pass.
    ///
    /// * `boundaries` — Physical boundary rules in ZYX order.
    #[must_use]
    pub fn boundaries(self, boundaries: [Boundary; 3]) -> Self {
        Self(self.0.boundaries(boundaries))
    }

    /// Return the required halo radii in ZYX order.
    pub fn radii(&self) -> [usize; 3] {
        self.0.radii()
    }

    /// Average a complete image, allocating temporary storage for this call.
    ///
    /// * `src` — Complete ZYX image.
    /// * `dst` — Writable image with the same shape and sample type.
    pub fn convolve<T: Scalar>(&self, src: View<T, 3>, dst: ViewMut<T, 3>) -> Result<()> {
        self.0.convolve(src, dst)
    }

    /// Return the number of sample elements needed for the XY plane and rolling Z buffer.
    ///
    /// * `shape` — Full physical image extent, even for a partial output.
    pub fn required_workspace(&self, shape: Shape<3>) -> Result<usize> {
        self.0.required_workspace(shape)
    }

    /// Average a complete image using caller-owned storage.
    ///
    /// * `src` — Complete ZYX image.
    /// * `work` — At least [Self::required_workspace] sample elements.
    /// * `dst` — Writable image with the same shape and sample type.
    pub fn convolve_with_workspace<T: Scalar>(
        &self,
        src: View<T, 3>,
        work: &mut [T],
        dst: ViewMut<T, 3>,
    ) -> Result<()> {
        self.0.convolve_with_workspace(src, work, dst)
    }

    /// Average one or more complete XY planes using borrowed neighboring planes.
    ///
    /// * `src` — Input covering the Z halo, including the opposite edge for periodic extension.
    /// * `work` — At least [Self::required_workspace] sample elements.
    /// * `dst` — Output view specifying the requested global planes.
    pub fn convolve_windowed<T: Scalar>(
        &self,
        src: Window<T, 3>,
        work: &mut [T],
        dst: ViewMut<T, 3>,
    ) -> Result<()> {
        self.0.convolve_windowed(src, work, dst)
    }
}
