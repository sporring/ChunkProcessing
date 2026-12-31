//! Single-precision FFTs on dense ZYX views. Use depth one for XY.
//! Forward transforms are unscaled. Inverses include normalization.
//!
//! ```
//! use chunkprocessing::{Shape, fft, View, ViewMut};
//! # fn main() -> Result<(), chunkprocessing::ImageError> {
//! let x = [1.0; 30];
//! let mut f = [fft::Complex32::default(); 18];
//! let mut y = [0.0; 30];
//! let spatial = Shape::new([2, 3, 5])?;
//! let spectrum = Shape::new([2, 3, 3])?;
//! fft::forward_real_into(View::new(&x, spatial)?, ViewMut::new(&mut f, spectrum)?)?;
//! fft::inverse_real_destructive_into(ViewMut::new(&mut f, spectrum)?, ViewMut::new(&mut y, spatial)?)?;
//! assert!(y.iter().all(|v| (v - 1.).abs() < 1e-5)); // true
//! # Ok(())
//! # }
//! ```
//!
//! Each free function prepares the transform and allocates temporary
//! workspace. Use [Plan] to reuse tables and supply your own scratch, or
//! [Plan::complex_1d] for batches split across independent allocations.
use crate::types::Complex32;
use crate::ImageError::{self, Buffer, Extent, Kernel, Layout, Overflow, Workspace};
use crate::{Shape, View, ViewMut};
use chunkprocessing_fft::Axis;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

type Result<T> = std::result::Result<T, ImageError>;
type C = Complex32;
type Contiguous = [Arc<dyn Fft<f32>>; 2];

fn dense<T, const D: usize>(src: View<'_, T, D>) -> Result<&[T]> {
    src.packed(src.region()).ok_or(Layout)
}

fn dense_mut<'a, T, const D: usize>(dst: &'a mut ViewMut<T, D>) -> Result<&'a mut [T]> {
    dst.packed_mut(dst.region()).ok_or(Layout)
}

fn real_plan<const D: usize>(spatial: Shape<D>, spectrum: Shape<D>) -> Result<Plan> {
    let [d, h, w] = spatial.spatial()?.extents();
    if spectrum.spatial()?.extents() != [d, h, w / 2 + 1] {
        return Err(Layout);
    }
    Plan::real(spatial)
}

/// Transform real samples into a packed spectrum of shape `[D,H,W/2+1]`.
/// Preserves the input using a temporary row of W floats. If the input can
/// be overwritten, [`forward_real_destructive_into`] avoids copying each row.
///
/// # Arguments
///
/// * `src` — Borrowed samples in contiguous row-major order.
/// * `dst` — Complex bins in YX or ZYX order with X length floor(W/2) + 1.
pub fn forward_real_into<const D: usize>(
    src: View<f32, D>,
    mut dst: ViewMut<Complex32, D>,
) -> Result<()> {
    let shape = src.region().shape();
    let spectrum = dst.region().shape();
    let (src, dst) = (dense(src)?, dense_mut(&mut dst)?);
    let plan = real_plan(shape, spectrum)?;
    let mut row = crate::types::filled(shape.extents()[D - 1] as usize, 0.)?;
    plan.forward_real_into(src, &mut row, &mut plan.scratch(false)?, dst)
}

/// Transform a disposable real image into a separate packed complex spectrum.
///
/// This lends each X row directly to the FFT, avoiding a temporary row and
/// a copy of every input sample. The caller retains both buffers. To keep
/// the image intact, use [`forward_real_into`].
///
/// # Arguments
///
/// * `src` — Writable contiguous image. Its contents are unspecified after execution.
/// * `dst` — Complex spectrum of shape `[D, H, W / 2 + 1]`, with integer division.
pub fn forward_real_destructive_into<const D: usize>(
    mut src: ViewMut<f32, D>,
    mut dst: ViewMut<Complex32, D>,
) -> Result<()> {
    let shape = src.region().shape();
    let spectrum = dst.region().shape();
    let (src, dst) = (dense_mut(&mut src)?, dense_mut(&mut dst)?);
    let plan = real_plan(shape, spectrum)?;
    plan.forward_real_destructive_into(src, &mut plan.scratch(false)?, dst)
}

/// Reconstruct a real image in `dst` using the packed spectrum in `src` as workspace.
///
/// The inverse Y pass and any preceding inverse Z pass reuse `src` for intermediate values. The final
/// X pass writes normalized real samples to `dst`. This saves a full spectrum
/// copy. Use [`inverse_real_into`] if you need the original spectrum again.
///
/// # Arguments
///
/// * `src` — Writable packed spectrum. Its contents are unspecified after execution.
/// * `dst` — Spatial samples at the original width, including odd widths.
pub fn inverse_real_destructive_into<const D: usize>(
    mut src: ViewMut<Complex32, D>,
    mut dst: ViewMut<f32, D>,
) -> Result<()> {
    let shape = dst.region().shape();
    let spectrum = src.region().shape();
    let (src, dst) = (dense_mut(&mut src)?, dense_mut(&mut dst)?);
    let plan = real_plan(shape, spectrum)?;
    plan.inverse_real_destructive_into(src, &mut plan.scratch(true)?, dst)
}

/// Reconstruct a real image in `dst` while preserving the original spectrum in `src`.
/// This allocates one writable copy of the spectrum. Use
/// [`inverse_real_destructive_into`] to avoid that allocation.
///
/// # Arguments
///
/// * `src` — Borrowed spectrum in unshifted frequency order.
/// * `dst` — Spatial samples at the original width, including odd widths.
pub fn inverse_real_into<const D: usize>(
    src: View<Complex32, D>,
    mut dst: ViewMut<f32, D>,
) -> Result<()> {
    let shape = dst.region().shape();
    let spectrum = src.region().shape();
    let (src, dst) = (dense(src)?, dense_mut(&mut dst)?);
    let plan = real_plan(shape, spectrum)?;
    // Initialize the temporary directly from the input. The reusable plan
    // can instead fuse preservation into an already allocated destination.
    let mut copy = Vec::new();
    copy.try_reserve_exact(src.len()).map_err(|_| Workspace)?;
    copy.extend_from_slice(src);
    plan.inverse_real_destructive_into(&mut copy, &mut plan.scratch(true)?, dst)
}

/// Compute the unscaled Fourier transform of a complex image, preserving the input.
///
/// # Arguments
///
/// * `src` — Contiguous complex samples in YX or ZYX order.
/// * `dst` — Separate full spectrum of the same shape.
pub fn forward_into<const D: usize>(
    src: View<Complex32, D>,
    dst: ViewMut<Complex32, D>,
) -> Result<()> {
    transform_into(src, false, dst)
}

/// Reconstruct a complex image from a full spectrum, dividing by the sample count.
///
/// # Arguments
///
/// * `src` — Contiguous unshifted complex spectrum, preserved on return.
/// * `dst` — Separate complex image of the same shape.
pub fn inverse_into<const D: usize>(
    src: View<Complex32, D>,
    dst: ViewMut<Complex32, D>,
) -> Result<()> {
    transform_into(src, true, dst)
}

fn transform_into<const D: usize>(
    src: View<Complex32, D>,
    inverse: bool,
    mut dst: ViewMut<Complex32, D>,
) -> Result<()> {
    let shape = src.region().shape();
    if shape != dst.region().shape() {
        return Err(Layout);
    }
    let (src, dst) = (dense(src)?, dense_mut(&mut dst)?);
    let plan = Plan::complex(shape)?;
    plan.transform_into(src, inverse, &mut plan.scratch(inverse)?, dst)
}

/// Replace a complex image with its unscaled Fourier spectrum.
///
/// # Arguments
///
/// * `data` — Contiguous complex image in YX or ZYX order.
pub fn forward_in_place<const D: usize>(data: ViewMut<Complex32, D>) -> Result<()> {
    transform_in_place(data, false)
}

/// Replace a full complex spectrum with its normalized inverse transform.
///
/// # Arguments
///
/// * `data` — Contiguous unshifted spectrum in YX or ZYX order.
pub fn inverse_in_place<const D: usize>(data: ViewMut<Complex32, D>) -> Result<()> {
    transform_in_place(data, true)
}

fn transform_in_place<const D: usize>(
    mut data: ViewMut<Complex32, D>,
    inverse: bool,
) -> Result<()> {
    let shape = data.region().shape();
    let data = dense_mut(&mut data)?;
    let plan = Plan::complex(shape)?;
    plan.transform_in_place(data, inverse, &mut plan.scratch(inverse)?)
}

/// Immutable, shareable transform. Planning allocates tables. Execution
/// borrows only the supplied buffers. Give concurrent calls separate scratch.
pub struct Plan(Transform);

enum Transform {
    Real(
        Volume,
        Arc<dyn RealToComplex<f32>>,
        Arc<dyn ComplexToReal<f32>>,
    ),
    Complex(Volume, Contiguous),
    Complex1d(Axis),
}

struct Volume {
    shape: [usize; 3],
    y: Axis,
    z: Axis,
}

fn validate(shape: &[usize]) -> Result<()> {
    if shape.contains(&0) {
        return Err(Extent);
    }
    let mut bytes = size_of::<C>();
    for &n in shape {
        bytes = bytes.checked_mul(n).ok_or(Overflow)?;
        if n > i32::MAX as usize || bytes > isize::MAX as usize {
            return Err(Overflow);
        }
    }
    Ok(())
}

impl Volume {
    fn new(shape: [usize; 3], planner: &mut FftPlanner<f32>) -> Self {
        let y = Axis::new(planner, shape[1]);
        let z = if shape[0] == shape[1] {
            y.clone()
        } else {
            Axis::new(planner, shape[0])
        };
        Self { shape, y, z }
    }

    fn yz(&self, mut src: Option<&[C]>, data: &mut [C], k: usize, inverse: bool, work: &mut [C]) {
        let [depth, height, _] = self.shape;
        let cols = height * k;
        // CPU tuning: separate, widely strided reads and writes lost to a
        // linear copy plus in-place traversal on the M1. Fuse only when
        // the first pass has 512–1024 rows and at most an 8 KiB stride.
        let (rows, stride) = if depth > 1 {
            (depth, cols)
        } else {
            (height, k)
        };
        if !(512..=1024).contains(&rows) || stride > 1024 {
            if let Some(input) = src.take() {
                data.copy_from_slice(input);
            }
        }
        if inverse && depth > 1 {
            self.z.dense(src.take(), data, cols, true, work);
        }
        if height > 1 {
            for plane in data.chunks_exact_mut(cols) {
                // A remaining source implies depth one, hence just this plane.
                self.y.dense(src, plane, k, inverse, work);
            }
        }
        if !inverse && depth > 1 {
            self.z.dense(None, data, cols, false, work);
        }
    }
}

impl Plan {
    /// Prepare a reusable Fourier transform between real images and packed complex spectra. Keep
    /// the original width for the inverse.
    ///
    /// # Arguments
    ///
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn real<const D: usize>(shape: Shape<D>) -> Result<Self> {
        let shape = shape.spatial()?.local_extents()?;
        validate(&shape)?;
        let mut r = RealFftPlanner::new();
        Ok(Self(Transform::Real(
            Volume::new(shape, &mut FftPlanner::new()),
            r.plan_fft_forward(shape[2]),
            r.plan_fft_inverse(shape[2]),
        )))
    }

    /// Prepare forward and inverse Fourier transforms for complex data with a full spectrum.
    ///
    /// # Arguments
    ///
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn complex<const D: usize>(shape: Shape<D>) -> Result<Self> {
        let shape = shape.spatial()?.local_extents()?;
        validate(&shape)?;
        let mut planner = FftPlanner::new();
        let x = [
            planner.plan_fft_forward(shape[2]),
            planner.plan_fft_inverse(shape[2]),
        ];
        Ok(Self(Transform::Complex(
            Volume::new(shape, &mut planner),
            x,
        )))
    }

    /// Prepare a one-dimensional Fourier transform for batches of equal-length signals. The
    /// number of signals can vary between calls to [`Self::forward_1d_in_place`]
    /// and [`Self::inverse_1d_in_place`].
    ///
    /// # Arguments
    ///
    /// * `length` — Positive number of samples along the transformed axis.
    pub fn complex_1d(length: usize) -> Result<Self> {
        validate(&[length])?;
        Ok(Self(Transform::Complex1d(Axis::new(
            &mut FftPlanner::new(),
            length,
        ))))
    }

    fn scratch(&self, inverse: bool) -> Result<Vec<C>> {
        crate::types::filled(self.work_len(inverse), C::default())
    }

    /// Return the forward scratch length in [`Complex32`] elements.
    /// The preserving real forward also requires a separate row of W Float32 samples.
    pub fn forward_work_len(&self) -> usize {
        self.work_len(false)
    }

    /// Return the inverse scratch length in [`Complex32`] elements.
    /// The preserving real inverse also requires a writable packed spectrum.
    pub fn inverse_work_len(&self) -> usize {
        self.work_len(true)
    }

    fn work_len(&self, inverse: bool) -> usize {
        let i = inverse as usize;
        let (volume, x, k) = match &self.0 {
            Transform::Real(v, f, b) => {
                let x = if inverse {
                    b.get_scratch_len()
                } else {
                    f.get_scratch_len()
                };
                (v, x, v.shape[2] / 2 + 1)
            }
            Transform::Complex(v, a) => {
                let mut x = a[i].get_inplace_scratch_len();
                if !inverse {
                    x = x.max(a[i].get_immutable_scratch_len());
                }
                (v, x, v.shape[2])
            }
            Transform::Complex1d(a) => return a.work_len(usize::MAX, inverse).max(1),
        };
        x.max(1)
            .max(volume.y.work_len(k, inverse))
            .max(volume.z.work_len(volume.shape[1] * k, inverse))
    }

    fn check_real(
        &self,
        volume: &Volume,
        real: usize,
        packed: usize,
        work: usize,
        inverse: bool,
    ) -> Result<()> {
        let [d, h, w] = volume.shape;
        if real != d * h * w || packed != d * h * (w / 2 + 1) {
            return Err(Buffer);
        }
        if work < self.work_len(inverse) {
            return Err(Workspace);
        }
        Ok(())
    }

    /// Compute the packed Fourier spectrum of a real image while preserving the input. Supply a
    /// reusable row of at least W floats.
    ///
    /// # Arguments
    ///
    /// * `src` — Borrowed samples in contiguous row-major order.
    /// * `row` — Reusable real buffer for at least one row of width W.
    /// * `work` — At least [`Self::forward_work_len`] complex scratch elements.
    /// * `dst` — Complex bins in YX or ZYX order with X length floor(W/2) + 1.
    pub fn forward_real_into(
        &self,
        src: &[f32],
        row: &mut [f32],
        work: &mut [C],
        dst: &mut [C],
    ) -> Result<()> {
        self.forward_real(Some(src), row, work, dst)
    }

    /// Transform a disposable real image into a separate packed spectrum without a row copy.
    ///
    /// # Arguments
    ///
    /// * `src` — Exclusive real image of the planned shape. Its contents are unspecified
    ///   after execution. Use [`Self::forward_real_into`] to preserve them.
    /// * `work` — At least [`Self::forward_work_len`] complex scratch elements.
    /// * `dst` — Packed complex spectrum with X length floor(W/2) + 1.
    pub fn forward_real_destructive_into(
        &self,
        src: &mut [f32],
        work: &mut [C],
        dst: &mut [C],
    ) -> Result<()> {
        self.forward_real(None, src, work, dst)
    }

    fn forward_real(
        &self,
        input: Option<&[f32]>,
        buffer: &mut [f32],
        work: &mut [C],
        dst: &mut [C],
    ) -> Result<()> {
        let Transform::Real(volume, f, _) = &self.0 else {
            return Err(Kernel);
        };
        let n = input.map_or(buffer.len(), <[f32]>::len);
        self.check_real(volume, n, dst.len(), work.len(), false)?;
        let w = volume.shape[2];
        let k = w / 2 + 1;
        let bins = dst.chunks_exact_mut(k);
        if let Some(src) = input {
            let row = buffer.get_mut(..w).ok_or(Workspace)?;
            for (s, d) in src.chunks_exact(w).zip(bins) {
                row.copy_from_slice(s);
                f.process_with_scratch(row, d, work).map_err(|_| Kernel)?;
            }
        } else {
            for (s, d) in buffer.chunks_exact_mut(w).zip(bins) {
                f.process_with_scratch(s, d, work).map_err(|_| Kernel)?;
            }
        }
        volume.yz(None, dst, k, false, work);
        Ok(())
    }

    /// Reconstruct a real image from its packed spectrum. Preserve the input using a separate
    /// writable packed spectrum.
    /// Supply at least src.len() complex values in spectrum in addition to [`Self::inverse_work_len`].
    ///
    /// # Arguments
    ///
    /// * `src` — Borrowed spectrum in unshifted frequency order.
    /// * `spectrum` — Temporary packed spectrum with at least as many complex elements as the
    ///   input.
    /// * `work` — At least [`Self::inverse_work_len`] complex scratch elements.
    /// * `dst` — Spatial samples at the original width, including odd widths.
    pub fn inverse_real_into(
        &self,
        src: &[C],
        spectrum: &mut [C],
        work: &mut [C],
        dst: &mut [f32],
    ) -> Result<()> {
        self.inverse_real(Some(src), spectrum, work, dst)
    }

    /// Reconstruct a real image in `dst` using the packed spectrum in `src` as workspace.
    ///
    /// The intermediate results overwrite the spectrum. The normalized real
    /// output goes into a separate buffer. Use [`Self::inverse_real_into`]
    /// to preserve the spectrum with an additional caller-owned buffer.
    ///
    /// # Arguments
    ///
    /// * `src` — Writable packed spectrum. Its contents are unspecified after execution.
    /// * `work` — At least [`Self::inverse_work_len`] complex scratch elements.
    /// * `dst` — Spatial samples at the original width, including odd widths.
    pub fn inverse_real_destructive_into(
        &self,
        src: &mut [C],
        work: &mut [C],
        dst: &mut [f32],
    ) -> Result<()> {
        self.inverse_real(None, src, work, dst)
    }

    fn inverse_real(
        &self,
        input: Option<&[C]>,
        src: &mut [C],
        work: &mut [C],
        dst: &mut [f32],
    ) -> Result<()> {
        let Transform::Real(volume, _, b) = &self.0 else {
            return Err(Kernel);
        };
        let packed = input.map_or(src.len(), |v| v.len());
        self.check_real(volume, dst.len(), packed, work.len(), true)?;
        let src = src.get_mut(..packed).ok_or(Workspace)?;
        let w = volume.shape[2];
        let k = w / 2 + 1;
        volume.yz(input, src, k, true, work);
        let scale = 1. / w as f32;
        for (s, d) in src.chunks_exact_mut(k).zip(dst.chunks_exact_mut(w)) {
            // Self-conjugate bins are real only after undoing Z and Y.
            s[0].im = 0.;
            if w.is_multiple_of(2) {
                s[k - 1].im = 0.;
            }
            b.process_with_scratch(s, d, work).map_err(|_| Kernel)?;
            for v in d {
                *v *= scale;
            }
        }
        Ok(())
    }

    fn check_complex(&self, volume: &Volume, n: usize, work: usize, inverse: bool) -> Result<()> {
        if n != volume.shape.iter().product::<usize>() {
            return Err(Buffer);
        }
        if work < self.work_len(inverse) {
            return Err(Workspace);
        }
        Ok(())
    }

    /// Compute the unscaled Fourier transform of a complex image, preserving the input.
    ///
    /// # Arguments
    ///
    /// * `src` — Complex samples of the planned shape.
    /// * `work` — At least [`Self::forward_work_len`] complex scratch elements.
    /// * `dst` — Separate full spectrum of the same shape.
    pub fn forward_into(&self, src: &[C], work: &mut [C], dst: &mut [C]) -> Result<()> {
        self.transform_into(src, false, work, dst)
    }

    /// Reconstruct a complex image from a full spectrum, dividing by the sample count.
    ///
    /// # Arguments
    ///
    /// * `src` — Unshifted spectrum of the planned shape, preserved on return.
    /// * `work` — At least [`Self::inverse_work_len`] complex scratch elements.
    /// * `dst` — Separate complex image of the same shape.
    pub fn inverse_into(&self, src: &[C], work: &mut [C], dst: &mut [C]) -> Result<()> {
        self.transform_into(src, true, work, dst)
    }

    fn transform_into(
        &self,
        src: &[C],
        inverse: bool,
        work: &mut [C],
        dst: &mut [C],
    ) -> Result<()> {
        let Transform::Complex(volume, a) = &self.0 else {
            return Err(Kernel);
        };
        self.check_complex(volume, dst.len(), work.len(), inverse)?;
        if src.len() != dst.len() {
            return Err(Buffer);
        }
        if inverse {
            volume.yz(Some(src), dst, volume.shape[2], true, work);
            inverse_x(dst, &*a[1], work);
            return Ok(());
        }
        a[0].process_immutable_with_scratch(src, dst, work);
        volume.yz(None, dst, volume.shape[2], false, work);
        Ok(())
    }

    /// Replace a complex image or interleaved 1D batch with its unscaled Fourier transform.
    ///
    /// # Arguments
    ///
    /// * `data` — All complex samples in the planned layout.
    /// * `work` — At least [`Self::forward_work_len`] complex scratch elements.
    pub fn forward_in_place(&self, data: &mut [C], work: &mut [C]) -> Result<()> {
        self.transform_in_place(data, false, work)
    }

    /// Replace a full complex spectrum or interleaved 1D batch with its normalized inverse.
    ///
    /// # Arguments
    ///
    /// * `data` — All complex bins in the planned layout.
    /// * `work` — At least [`Self::inverse_work_len`] complex scratch elements.
    pub fn inverse_in_place(&self, data: &mut [C], work: &mut [C]) -> Result<()> {
        self.transform_in_place(data, true, work)
    }

    fn transform_in_place(&self, mut data: &mut [C], inverse: bool, work: &mut [C]) -> Result<()> {
        if let Transform::Complex1d(axis) = &self.0 {
            let length = axis.length();
            if !data.len().is_multiple_of(length) {
                return Err(Buffer);
            }
            let batch_size = data.len() / length;
            return self.transform_1d_in_place(
                std::slice::from_mut(&mut data),
                batch_size,
                inverse,
                work,
            );
        }
        let Transform::Complex(volume, a) = &self.0 else {
            return Err(Kernel);
        };
        let w = volume.shape[2];
        self.check_complex(volume, data.len(), work.len(), inverse)?;
        if inverse {
            volume.yz(None, data, w, true, work);
            inverse_x(data, &*a[1], work);
        } else {
            a[0].process_with_scratch(data, work);
            volume.yz(None, data, w, false, work);
        }
        Ok(())
    }

    /// Transform a batch of independent signals along one complete axis.
    ///
    /// Sample `t` of signal `b` is at `t * batch_size + b` in the logical
    /// concatenation of the blocks. Each block contains one or more complete
    /// sample positions. For a Z transform, pass one or more planes per
    /// block and the number of complex values per plane as `batch_size`.
    ///
    /// # Arguments
    ///
    /// * `blocks` — Exclusive consecutive blocks. Each contains whole sample positions across
    ///   the batch.
    /// * `batch_size` — Number of independent signals at each position along the transformed
    ///   axis.
    /// * `work` — At least [`Self::forward_work_len`] complex scratch elements.
    pub fn forward_1d_in_place<T: AsMut<[C]>>(
        &self,
        blocks: &mut [T],
        batch_size: usize,
        work: &mut [C],
    ) -> Result<()> {
        self.transform_1d_in_place(blocks, batch_size, false, work)
    }

    /// Invert a batch of complex spectra, dividing each signal by its length.
    ///
    /// # Arguments
    ///
    /// * `blocks` — Consecutive blocks in the layout of [`Self::forward_1d_in_place`].
    /// * `batch_size` — Number of independent signals at each position along the axis.
    /// * `work` — At least [`Self::inverse_work_len`] complex scratch elements.
    pub fn inverse_1d_in_place<T: AsMut<[C]>>(
        &self,
        blocks: &mut [T],
        batch_size: usize,
        work: &mut [C],
    ) -> Result<()> {
        self.transform_1d_in_place(blocks, batch_size, true, work)
    }

    fn transform_1d_in_place<T: AsMut<[C]>>(
        &self,
        blocks: &mut [T],
        batch_size: usize,
        inverse: bool,
        work: &mut [C],
    ) -> Result<()> {
        let Transform::Complex1d(axis) = &self.0 else {
            return Err(Kernel);
        };
        if work.len() < self.work_len(inverse) {
            return Err(Workspace);
        }
        if batch_size == 0 {
            return Err(Buffer);
        }
        let mut remaining = axis.length();
        for block in &mut *blocks {
            let len = block.as_mut().len();
            if len == 0 || !len.is_multiple_of(batch_size) {
                return Err(Buffer);
            }
            remaining = remaining.checked_sub(len / batch_size).ok_or(Buffer)?;
        }
        if remaining != 0 {
            return Err(Buffer);
        }
        axis.in_place(blocks, batch_size, inverse, work);
        Ok(())
    }
}

fn inverse_x(data: &mut [C], fft: &dyn Fft<f32>, work: &mut [C]) {
    fft.process_with_scratch(data, work);
    let scale = 1. / fft.len() as f32;
    for v in data {
        *v *= scale;
    }
}
