use super::{axis, rolling, Accumulator, Axis, ConvolutionSample};
use crate::Boundary;
use crate::{region::Result, view::matching, ImageError, Shape, View, ViewMut, Window};

/// A convolution kernel that borrows either an array of weights or a one-dimensional
/// kernel per axis. Use YX or ZYX for fixed arrays and XY or XYZ for separable passes.
///
/// Use [`Kernel::convolve`] for a complete image and [`Kernel::convolve_windowed`]
/// for a borrowed window. The exterior defaults to constant zero. Use
/// [Self::correlate] to keep the kernel in sampling order.
pub struct Kernel<'a, W> {
    weights: Weights<'a, W>,
    edges: [Boundary; 3],
}

enum Weights<'a, W> {
    Fixed(View<'a, W, 3>),
    Separable([&'a [W]; 3]),
}

impl<'a, W: Copy + Into<f64>> Kernel<'a, W> {
    /// Prepare a convolution by borrowing a YX or ZYX kernel with odd side lengths and finite
    /// weights. Accumulate all taps before storing.
    ///
    /// # Arguments
    ///
    /// * `kernel` — Borrowed finite coefficients with positive odd YX or ZYX extents. X varies
    ///   fastest.
    pub fn new<const D: usize>(kernel: View<'a, W, D>) -> Result<Self> {
        let kernel = kernel.spatial()?;
        super::validate_kernel(kernel)?;
        Ok(Self {
            weights: Weights::Fixed(kernel),
            edges: Default::default(),
        })
    }

    /// Borrow an odd one-dimensional kernel along a spatial axis.
    ///
    /// * `axis` — Direction of the pass.
    /// * `taps` — Finite coefficients in kernel order.
    pub fn axis(axis: Axis, taps: &'a [W]) -> Result<Self> {
        let mut dims = [1; 3];
        dims[match axis {
            Axis::Z => 0,
            Axis::Y => 1,
            Axis::X => 2,
        }] = taps.len() as u64;
        if taps.is_empty() {
            return Err(ImageError::Kernel);
        }
        Self::new(View::new(taps, Shape::new(dims)?)?)
    }

    /// Set the physical exterior on every axis. The default is constant zero.
    ///
    /// * `boundary` — Sampling rule, with finite fill for a constant.
    #[must_use]
    pub fn boundary(self, boundary: Boundary) -> Self {
        self.boundaries([boundary; 3])
    }

    /// Choose a rule for each axis without changing the tap or pass order.
    /// At corners a fixed stencil uses the first exterior constant in array order.
    /// Separable filters extend the current input independently at each pass.
    ///
    /// * `boundaries` — Physical edge rules in YX or ZYX order.
    #[must_use]
    pub fn boundaries<const D: usize>(mut self, boundaries: [Boundary; D]) -> Self {
        let boundaries = crate::region::axes3(boundaries, Boundary::default());
        self.edges = boundaries;
        self
    }

    /// Build a separable kernel by borrowing one 1D kernel per axis.
    ///
    /// Each pass stores in the sample type with saturating nearest-even integer
    /// conversion. This can differ from applying the outer product in one pass.
    ///
    /// # Arguments
    ///
    /// * `kernels` — Coefficient slices in execution order **X, Y** or **X, Y, Z**.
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
    /// assert_eq!(dst, [0, 4, 4]); // true
    /// # Ok::<(), chunkprocessing::ImageError>(())
    /// ```
    pub fn separable<const D: usize>(kernels: [&'a [W]; D]) -> Result<Self> {
        if kernels
            .iter()
            .any(|k| k.len().is_multiple_of(2) || k.iter().any(|&v| !v.into().is_finite()))
        {
            return Err(ImageError::Kernel);
        }
        Ok(Self {
            weights: Weights::Separable(match *kernels.as_slice() {
                [x, y] => [x, y, &[]],
                [x, y, z] => [x, y, z],
                _ => return Err(ImageError::Rank),
            }),
            edges: Default::default(),
        })
    }

    /// Return the number of sample elements needed as scratch for this kernel. Fixed kernels need
    /// none.
    /// Separable kernels need one XY plane plus min(depth, Z tap count) rolling planes
    /// when a Z kernel is supplied.
    ///
    /// # Arguments
    ///
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn required_workspace<const D: usize>(&self, shape: Shape<D>) -> Result<usize> {
        let shape = shape.spatial()?;
        match self.weights {
            Weights::Fixed(k) if D == 2 && k.shape().extents()[0] != 1 => {
                return Err(ImageError::Axis)
            }
            Weights::Separable([_, _, z]) if D == 2 && !z.is_empty() => {
                return Err(ImageError::Axis)
            }
            Weights::Separable([_, _, z]) if z.is_empty() && shape.extents()[0] != 1 => {
                return Err(ImageError::Layout)
            }
            _ => (),
        }
        self.edges.into_iter().try_for_each(Boundary::validate)?;
        match self.weights {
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
    /// * `src` — Complete input image in YX or ZYX order.
    /// * `dst` — Writable image with the same shape as `src`.
    pub fn convolve<T: ConvolutionSample<Weight = W>, const D: usize>(
        &self,
        src: View<T, D>,
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        let n = self.required_workspace(src.shape())?;
        let (src, dst) = (src.spatial()?, dst.spatial()?);
        let src = matching(src, &dst)?;
        let mut work = crate::types::filled(n, T::default())?;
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
    pub fn convolve_with_workspace<T: ConvolutionSample<Weight = W>, const D: usize>(
        &self,
        src: View<T, D>,
        work: &mut [T],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        if D == 2 {
            self.required_workspace(src.shape())?;
        }
        let (src, dst) = (src.spatial()?, dst.spatial()?);
        self.convolve_windowed(matching(src, &dst)?, work, dst)
    }

    /// Convolve the destination region using a borrowed input window.
    /// Separable kernels require full XY output slabs
    /// and the clipped Z halo, or the full Z axis when periodic support wraps. Fixed kernels accept arbitrary covered regions.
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
        dst: ViewMut<T, 3>,
    ) -> Result<()> {
        self.filter::<true, T>(src, work, dst)
    }

    /// Cross-correlate a complete image into the caller's destination.
    ///
    /// Fixed kernels allocate nothing. Separable kernels temporarily allocate
    /// [`Self::required_workspace`] sample elements. To reuse storage across
    /// calls, use [`Self::correlate_with_workspace`].
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input image in YX or ZYX order.
    /// * `dst` — Writable image with the same shape as `src`.
    pub fn correlate<T: ConvolutionSample<Weight = W>, const D: usize>(
        &self,
        src: View<T, D>,
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        let n = self.required_workspace(src.shape())?;
        let (src, dst) = (src.spatial()?, dst.spatial()?);
        let src = matching(src, &dst)?;
        let mut work = crate::types::filled(n, T::default())?;
        self.correlate_windowed(src, &mut work, dst)
    }

    /// Cross-correlate a complete image without allocating temporary storage.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `work` — Exclusive element storage sized by required_workspace for this operation and
    ///   shape. Reuse after the call returns.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn correlate_with_workspace<T: ConvolutionSample<Weight = W>, const D: usize>(
        &self,
        src: View<T, D>,
        work: &mut [T],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        if D == 2 {
            self.required_workspace(src.shape())?;
        }
        let (src, dst) = (src.spatial()?, dst.spatial()?);
        self.correlate_windowed(matching(src, &dst)?, work, dst)
    }

    /// Cross-correlate the destination region using a borrowed input window.
    /// Separable kernels require full XY output slabs
    /// and the clipped Z halo, or the full Z axis when periodic support wraps. Fixed kernels accept arbitrary covered regions.
    ///
    /// # Arguments
    ///
    /// * `src` — Logical source with all interior neighbors required for the destination
    ///   region.
    /// * `work` — Exclusive element storage sized by required_workspace for this operation and
    ///   shape. Reuse after the call returns.
    /// * `dst` — Output view defining the requested global region.
    pub fn correlate_windowed<T: ConvolutionSample<Weight = W>>(
        &self,
        src: Window<T, 3>,
        work: &mut [T],
        dst: ViewMut<T, 3>,
    ) -> Result<()> {
        self.filter::<false, T>(src, work, dst)
    }

    fn filter<const FLIP: bool, T: ConvolutionSample<Weight = W>>(
        &self,
        src: Window<T, 3>,
        work: &mut [T],
        mut dst: ViewMut<T, 3>,
    ) -> Result<()> {
        self.edges.into_iter().try_for_each(Boundary::validate)?;
        let [kx, ky, kz] = match self.weights {
            Weights::Fixed(kernel) => return fixed::<FLIP, T>(src, kernel, self.edges, dst),
            Weights::Separable(kernels) => kernels,
        };
        let [depth, h, w] = src.shape().extents();
        let output = dst.region();
        if output.shape().extents()[1..] != [h, w] {
            return Err(ImageError::Layout);
        }
        let r = (kz.len() / 2) as u64;
        let [bz, by, bx] = self.edges;
        let required = src.require_boundary(output, [r, 0, 0], bz)?;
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
        let zero = Boundary::default();
        if kz.is_empty() {
            // A two-pass filter writes Y directly. There is no third conversion.
            fixed::<FLIP, T>(src, x, [zero, zero, bx], ViewMut::new(tmp, dims)?)?;
            return fixed::<FLIP, T>(Window::whole(tmp, dims)?, y, [zero, by, zero], dst);
        }
        let prepare = |z, plane: &mut [T]| {
            fixed::<FLIP, T>(
                src,
                x,
                [zero, zero, bx],
                ViewMut::new(tmp, dims)?.at([z, 0, 0])?,
            )?;
            fixed::<FLIP, T>(
                Window::whole(tmp, dims)?,
                y,
                [zero, by, zero],
                ViewMut::new(plane, dims)?,
            )
        };
        if bz.wraps(output.start[0], output.end[0], r, depth) {
            return rolling::periodic_z(
                output,
                depth,
                r,
                buffer,
                prepare,
                |z, buf, slots, head, center| {
                    for y in 0..h {
                        z_row(
                            dst.row_mut([z, y, 0]),
                            kz,
                            FLIP,
                            bz,
                            center,
                            slots as u64,
                            |i| {
                                &buf[((head + i as usize) % slots) * area
                                    + y as usize * w as usize..]
                            },
                        );
                    }
                },
            );
        }
        rolling::rolling_z(output, required, r, buffer, prepare, |z, buffer, slots| {
            if !FLIP || bz != Boundary::default() {
                for y in 0..h {
                    z_row(dst.row_mut([z, y, 0]), kz, FLIP, bz, z, depth, |i| {
                        &buffer[(i % slots) as usize * area + y as usize * w as usize..]
                    });
                }
                return;
            }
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
        })
    }
}

fn z_row<'a, T: ConvolutionSample + 'a>(
    out: &mut [T],
    taps: &[T::Weight],
    flip: bool,
    edge: Boundary,
    z: u64,
    len: u64,
    row: impl Fn(u64) -> &'a [T],
) {
    let r = (taps.len() / 2) as i128;
    for (block, out) in out.chunks_mut(T::Sum::LEN).enumerate() {
        let mut storage = T::Sum::zeros();
        let sums = &mut storage.as_mut()[..out.len()];
        for i in 0..taps.len() {
            let weight = taps[if flip { taps.len() - 1 - i } else { i }];
            if let Some(q) = edge.map(z as i128 + i as i128 - r, len) {
                for (sum, &v) in sums.iter_mut().zip(&row(q)[block * T::Sum::LEN..]) {
                    *sum = sum.add(v, weight);
                }
            } else {
                for sum in &mut *sums {
                    *sum = sum.add(edge.fill(), weight);
                }
            }
        }
        for (v, &sum) in out.iter_mut().zip(sums.iter()) {
            *v = sum.store();
        }
    }
}

fn fixed<const FLIP: bool, T: ConvolutionSample>(
    src: Window<T, 3>,
    kernel: View<T::Weight, 3>,
    edges: [Boundary; 3],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    if edges == [Boundary::default(); 3] {
        T::window::<FLIP>(src, kernel, dst)
    } else {
        mapped::<FLIP, _, _, T::Sum>(src, kernel, edges, dst)
    }
}

// CPU tuning: resolve Z and Y outside the X loop. Each interior run
// borrows a contiguous span. Only exterior samples need scalar mapping.
// CPU numerics: accumulate in ascending source order even across owners.
pub(super) fn mapped<const FLIP: bool, T: crate::Scalar, W: Copy + Into<f64>, A: Accumulator>(
    src: Window<T, 3>,
    kernel: View<W, 3>,
    edges: [Boundary; 3],
    mut dst: ViewMut<T, 3>,
) -> Result<()> {
    let shape = src.shape().extents();
    let k = kernel.shape().extents();
    let [bz, by, bx] = edges;
    let [rz, ry, rx] = k.map(|n| i128::from(n / 2));
    let mut halo = k.map(|n| n / 2);
    let output = dst.region();
    for a in 0..3 {
        if edges[a].wraps(output.start[a], output.end[a], halo[a], shape[a]) {
            halo[a] = shape[a];
        }
    }
    src.require(output, halo)?;
    for [z, y, x] in output.rows() {
        for (block, out) in dst.row_mut([z, y, x]).chunks_mut(A::LEN).enumerate() {
            let mut storage = A::zeros();
            let sums = &mut storage.as_mut()[..out.len()];
            let start = x as i128 + (block * A::LEN) as i128;
            for iz in 0..k[0] {
                let sz = bz.map(z as i128 + iz as i128 - rz, shape[0]);
                for iy in 0..k[1] {
                    let sy = by.map(y as i128 + iy as i128 - ry, shape[1]);
                    let taps = super::kernel_row::<_, FLIP>(kernel, iz, iy);
                    for i in 0..taps.len() {
                        let wt = taps[super::tap_index::<FLIP>(taps.len(), i)];
                        let Some((zz, yy)) = sz.zip(sy) else {
                            let fill = if sz.is_none() { bz.fill() } else { by.fill() };
                            for sum in &mut *sums {
                                *sum = sum.add(fill, wt);
                            }
                            continue;
                        };
                        let mut j = 0;
                        while j < sums.len() {
                            let p = start + i as i128 - rx + j as i128;
                            if p >= 0 && p < shape[2] as i128 {
                                let row = src.span([zz, yy, p as u64]);
                                for (sum, &v) in sums[j..].iter_mut().zip(row) {
                                    *sum = sum.add(v, wt);
                                }
                                j += row.len().min(sums.len() - j);
                            } else {
                                let value = bx
                                    .map(p, shape[2])
                                    .map_or_else(|| bx.fill(), |q| src.span([zz, yy, q])[0].into());
                                sums[j] = sums[j].add(value, wt);
                                j += 1;
                            }
                        }
                    }
                }
            }
            for (v, &sum) in out.iter_mut().zip(sums.iter()) {
                *v = sum.store();
            }
        }
    }
    Ok(())
}
