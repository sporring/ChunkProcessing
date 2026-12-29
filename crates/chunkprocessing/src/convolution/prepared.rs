use super::{axis, rolling, ConvolutionSample};
use crate::{region::Result, view::matching, ImageError, Shape, View, ViewMut, Window};

/// A convolution kernel that borrows either a 3D array of weights or three
/// one-dimensional kernels.
///
/// Use [`Kernel::convolve`] for a complete image and [`Kernel::convolve_windowed`]
/// for a borrowed window. Both reverse each kernel axis and treat samples
/// outside the image as zero, as in [`crate::convolve_into`].
pub struct Kernel<'a, W>(Weights<'a, W>);

enum Weights<'a, W> {
    Fixed(View<'a, W, 3>),
    Separable([&'a [W]; 3]),
}

impl<'a, W: Copy + Into<f64>> Kernel<'a, W> {
    /// Prepare a 3D convolution by borrowing a ZYX kernel with odd side lengths and finite
    /// weights. Accumulate all taps before storing.
    ///
    /// # Arguments
    ///
    /// * `kernel` — Borrowed finite coefficients with positive odd ZYX extents. X varies
    ///   fastest.
    pub fn new(kernel: View<'a, W, 3>) -> Result<Self> {
        super::validate_kernel(kernel)?;
        Ok(Self(Weights::Fixed(kernel)))
    }

    /// Build a separable 3D kernel by borrowing one 1D kernel per axis.
    ///
    /// Each pass stores in the sample type with saturating nearest-even integer
    /// conversion. This can differ from applying the outer product in one pass.
    ///
    /// # Arguments
    ///
    /// * `kernels` — Coefficient slices in execution order **X, Y, Z**.
    ///   Each slice must contain an odd number of finite weights. Their lengths may differ.
    ///
    /// ```
    /// use chunkprocessing::{Kernel, Shape, View, ViewMut};
    /// let shape = Shape::new([1, 1, 3])?;
    /// let src = View::new(&[1u16, 3, 5], shape)?;
    /// let kx = [0.5f32];
    /// let ky = [2.];
    /// let kz = [1.];
    /// let kernel = Kernel::separable([&kx, &ky, &kz])?;
    /// let mut dst = [0; 3];
    /// kernel.convolve(src, ViewMut::new(&mut dst, shape)?)?;
    /// assert_eq!(dst, [0, 4, 4]);
    /// # Ok::<(), chunkprocessing::ImageError>(())
    /// ```
    pub fn separable(kernels: [&'a [W]; 3]) -> Result<Self> {
        if kernels
            .iter()
            .any(|k| k.len().is_multiple_of(2) || k.iter().any(|&v| !v.into().is_finite()))
        {
            return Err(ImageError::Kernel);
        }
        Ok(Self(Weights::Separable(kernels)))
    }

    /// Return the number of sample elements needed as scratch for this kernel. Fixed kernels need
    /// none.
    /// Separable kernels need one XY plane and min(depth, Z tap count) rolling planes.
    ///
    /// # Arguments
    ///
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn required_workspace(&self, shape: Shape<3>) -> Result<usize> {
        match self.0 {
            Weights::Fixed(_) => Ok(0),
            Weights::Separable([_, _, kz]) => {
                let slots = shape.extents()[0].min(kz.len() as u64) as usize;
                rolling::workspace(shape, slots + 1)
            }
        }
    }

    /// Convolve a complete image into the caller's destination.
    ///
    /// Fixed kernels allocate nothing. Separable kernels temporarily allocate
    /// [`Self::required_workspace`] sample elements. To reuse storage across
    /// calls, use [`Self::convolve_with_workspace`].
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input image in ZYX order.
    /// * `dst` — Writable image with the same shape as `src`.
    pub fn convolve<T: ConvolutionSample<Weight = W>>(
        &self,
        src: View<T, 3>,
        dst: ViewMut<T, 3>,
    ) -> Result<()> {
        let src = matching(src, &dst)?;
        let mut work = crate::types::filled(self.required_workspace(src.shape())?, T::default())?;
        self.convolve_windowed(src, &mut work, dst)
    }

    /// Convolve a complete image without allocating temporary storage.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `work` — Exclusive element storage sized by required_workspace for this operation and
    ///   shape. Reuse after the call returns.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn convolve_with_workspace<T: ConvolutionSample<Weight = W>>(
        &self,
        src: View<T, 3>,
        work: &mut [T],
        dst: ViewMut<T, 3>,
    ) -> Result<()> {
        self.convolve_windowed(matching(src, &dst)?, work, dst)
    }

    /// Convolve the destination region using a borrowed input window.
    /// Separable kernels require full XY output slabs
    /// and the clipped Z halo. Fixed kernels accept arbitrary covered regions.
    ///
    /// # Arguments
    ///
    /// * `src` — Logical source with all interior neighbors required for the destination
    ///   region.
    /// * `work` — Exclusive element storage sized by required_workspace for this operation and
    ///   shape. Reuse after the call returns.
    /// * `dst` — Output view defining the requested global region.
    pub fn convolve_windowed<T: ConvolutionSample<Weight = W>>(
        &self,
        src: Window<T, 3>,
        work: &mut [T],
        mut dst: ViewMut<T, 3>,
    ) -> Result<()> {
        let [kx, ky, kz] = match self.0 {
            Weights::Fixed(kernel) => return T::window::<true>(src, kernel, dst),
            Weights::Separable(kernels) => kernels,
        };
        let [depth, h, w] = src.shape().extents();
        let output = dst.region();
        if output.shape().extents()[1..] != [h, w] {
            return Err(ImageError::Layout);
        }
        let r = (kz.len() / 2) as u64;
        let required = src.require(output, [r, 0, 0])?;
        let n = self.required_workspace(src.shape())?;
        let area = h as usize * w as usize;
        let (tmp, buffer) = work
            .get_mut(..n)
            .ok_or(ImageError::Workspace)?
            .split_at_mut(area);
        let dims = Shape::new([1, h, w])?;
        // Preparation already checked every tap. Borrow the axis kernels once
        // and avoid rescanning them for each output plane.
        let x = View::new(kx, Shape::new([1, 1, kx.len() as u64])?)?;
        let y = View::new(ky, Shape::new([1, ky.len() as u64, 1])?)?;
        rolling::rolling_z(
            output,
            required,
            r,
            buffer,
            |z, plane| {
                T::window::<true>(src, x, ViewMut::new(tmp, dims)?.at([z, 0, 0])?)?;
                T::window::<true>(Window::whole(tmp, dims)?, y, ViewMut::new(plane, dims)?)
            },
            |z, buffer, slots| {
                let first = z.saturating_sub(r);
                let start = r.saturating_sub(z) as usize;
                let count = ((z + 1).saturating_add(r).min(depth) - first) as usize;
                for y in 0..h {
                    axis::blocks(
                        dst.row_mut([z, y, 0]),
                        &kz[kz.len() - start - count..kz.len() - start],
                        |i| {
                            let slot = ((first + i as u64) % slots) as usize;
                            &buffer[slot * area + y as usize * w as usize..]
                        },
                    );
                }
            },
        )
    }
}
