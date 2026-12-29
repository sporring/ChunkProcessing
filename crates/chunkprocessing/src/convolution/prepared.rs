use super::{axis, rolling, ConvolutionSample};
use crate::{region::Result, view::matching, ImageError, Shape, View, ViewMut, Window};

/// A borrowed fixed kernel or three explicitly supplied one-dimensional factors.
/// Taps are used in stored order with zero exterior, as in [crate::convolve_into].
pub struct Convolution<'a, W>(Weights<'a, W>);

enum Weights<'a, W> {
    Fixed(View<'a, W, 3>),
    Factors([&'a [W]; 3]),
}

impl<'a, W: Copy + Into<f64>> Convolution<'a, W> {
    /// Borrow an odd, finite ZYX kernel. Accumulate all taps before storing.
    ///
    /// # Arguments
    ///
    /// * `kernel` — Borrowed finite coefficients with positive odd ZYX extents. X varies
    ///   fastest.
    pub fn new(kernel: View<'a, W, 3>) -> Result<Self> {
        super::validate_kernel(kernel)?;
        Ok(Self(Weights::Fixed(kernel)))
    }

    /// Borrow finite odd factors in execution order **X, Y, Z**.
    /// Each pass stores in the sample type with saturating nearest-even integer
    /// conversion. This can differ from applying the outer product in one pass.
    ///
    /// # Arguments
    ///
    /// * `factors` — Three odd kernels in X, Y, Z execution order. Each pass stores in the
    ///   sample type.
    ///
    /// ```
    /// use chunkprocessing::{Shape, Convolution, View, ViewMut};
    /// let shape = Shape::new([1, 1, 3])?;
    /// let src = View::new(&[1u16, 3, 5], shape)?;
    /// let c = Convolution::separable([&[0.5f32], &[2.], &[1.]])?;
    /// let mut scratch = vec![0; c.workspace_len(src.shape())?];
    /// let mut dst = [0; 3];
    /// c.apply(src, &mut scratch, ViewMut::new(&mut dst, shape)?)?;
    /// assert_eq!(dst, [0, 4, 4]);
    /// # Ok::<(), chunkprocessing::ImageError>(())
    /// ```
    pub fn separable(factors: [&'a [W]; 3]) -> Result<Self> {
        if factors
            .iter()
            .any(|k| k.len().is_multiple_of(2) || k.iter().any(|&v| !v.into().is_finite()))
        {
            return Err(ImageError::Kernel);
        }
        Ok(Self(Weights::Factors(factors)))
    }

    /// Required scratch elements of the sample type. Fixed kernels need none.
    /// Factors need one XY plane and min(depth, Z tap count) rolling planes.
    ///
    /// # Arguments
    ///
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn workspace_len(&self, shape: Shape<3>) -> Result<usize> {
        match self.0 {
            Weights::Fixed(_) => Ok(0),
            Weights::Factors([_, _, kz]) => {
                let slots = shape.extents()[0].min(kz.len() as u64) as usize;
                rolling::workspace(shape, slots + 1)
            }
        }
    }

    /// Apply to a complete view using caller-owned scratch and output.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `work` — Exclusive element storage sized by workspace_len for this operation and
    ///   shape. Reuse after the call returns.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn apply<T: ConvolutionSample<Weight = W>>(
        &self,
        src: View<T, 3>,
        work: &mut [T],
        dst: ViewMut<T, 3>,
    ) -> Result<()> {
        self.apply_windowed(matching(src, &dst)?, work, dst)
    }

    /// Apply to borrowed owners. Factors require full XY output slabs
    /// and the clipped Z halo. Fixed kernels accept arbitrary covered regions.
    ///
    /// # Arguments
    ///
    /// * `src` — Logical source with all interior neighbors required for the destination
    ///   region.
    /// * `work` — Exclusive element storage sized by workspace_len for this operation and
    ///   shape. Reuse after the call returns.
    /// * `dst` — Output view defining the requested global region.
    pub fn apply_windowed<T: ConvolutionSample<Weight = W>>(
        &self,
        src: Window<T, 3>,
        work: &mut [T],
        mut dst: ViewMut<T, 3>,
    ) -> Result<()> {
        let [kx, ky, kz] = match self.0 {
            Weights::Fixed(kernel) => return T::window(src, kernel, dst),
            Weights::Factors(k) => k,
        };
        let [depth, h, w] = src.shape().extents();
        let output = dst.region();
        if output.shape().extents()[1..] != [h, w] {
            return Err(ImageError::Layout);
        }
        let r = (kz.len() / 2) as u64;
        let required = src.require(output, [r, 0, 0])?;
        let n = self.workspace_len(src.shape())?;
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
                T::window(src, x, ViewMut::new(tmp, dims)?.at([z, 0, 0])?)?;
                T::window(Window::whole(tmp, dims)?, y, ViewMut::new(plane, dims)?)
            },
            |z, buffer, slots| {
                let first = z.saturating_sub(r);
                let start = r.saturating_sub(z) as usize;
                let count = ((z + 1).saturating_add(r).min(depth) - first) as usize;
                for y in 0..h {
                    axis::blocks(dst.row_mut([z, y, 0]), &kz[start..start + count], |i| {
                        let slot = ((first + i as u64) % slots) as usize;
                        &buffer[slot * area + y as usize * w as usize..]
                    });
                }
            },
        )
    }
}
