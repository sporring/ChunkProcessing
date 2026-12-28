//! Single-precision FFTs on dense ZYX views. Use depth one for XY.
//! Forward transforms are unscaled. Inverses include normalization.
//!
//! ```
//! use chunkprocessing::{fft, View, ViewMut};
//! # fn main() -> Result<(), chunkprocessing::ImageError> {
//! let x = [1.0; 30];
//! let mut f = [fft::Complex32::default(); 18];
//! let mut y = [0.0; 30];
//! fft::forward_real_into(View::new(&x, [2,3,5])?, ViewMut::new(&mut f, [2,3,3])?)?;
//! fft::inverse_real_consume(ViewMut::new(&mut f, [2,3,3])?, ViewMut::new(&mut y, [2,3,5])?)?;
//! assert!(y.iter().all(|v| (v - 1.).abs() < 1e-5));
//! # Ok(())
//! # }
//! ```
//!
//! Each free function prepares the transform and allocates temporary
//! workspace. Use [Plan] to reuse tables and supply your own scratch, or
//! [Plan::complex_1d] for batches split across independent allocations.
use crate::ImageError::{self, Buffer, Extent, Kernel, Layout, Overflow, Workspace};
use crate::{Shape, View, ViewMut};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
pub use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

type Result<T> = std::result::Result<T, ImageError>;
type C = Complex32;
type Axis = [Arc<dyn Fft<f32>>; 2];

fn dense<T>(src: View<'_, T, 3>) -> Result<&[T]> {
    src.packed(src.region()).ok_or(Layout)
}

fn dense_mut<'a, T>(dst: &'a mut ViewMut<T, 3>) -> Result<&'a mut [T]> {
    dst.packed_mut(dst.region()).ok_or(Layout)
}

fn real_plan(spatial: Shape<3>, spectrum: Shape<3>) -> Result<Plan> {
    let [d, h, w] = spatial.extents();
    if spectrum.extents() != [d, h, w / 2 + 1] {
        return Err(Layout);
    }
    Plan::real([d, h, w].map(|n| n as usize))
}

/// Transform real samples into a packed spectrum of shape `[D,H,W/2+1]`.
/// Preserves the input using a temporary row of W floats.
pub fn forward_real_into(src: View<f32, 3>, mut dst: ViewMut<Complex32, 3>) -> Result<()> {
    let shape = src.region().shape();
    let spectrum = dst.region().shape();
    let (src, dst) = (dense(src)?, dense_mut(&mut dst)?);
    let plan = real_plan(shape, spectrum)?;
    let mut row = crate::types::filled(shape.extents()[2] as usize, 0.)?;
    plan.forward_real_into(src, &mut row, &mut plan.scratch(false)?, dst)
}

/// Invert a packed spectrum, overwriting it to avoid a full spectrum copy.
/// The destination supplies the original width, including odd widths.
pub fn inverse_real_consume(
    mut src: ViewMut<Complex32, 3>,
    mut dst: ViewMut<f32, 3>,
) -> Result<()> {
    let shape = dst.region().shape();
    let spectrum = src.region().shape();
    let (src, dst) = (dense_mut(&mut src)?, dense_mut(&mut dst)?);
    let plan = real_plan(shape, spectrum)?;
    plan.inverse_real_consume(src, &mut plan.scratch(true)?, dst)
}

/// Invert a packed spectrum, preserving it with one full packed copy.
/// Use [inverse_real_consume] to avoid that allocation.
pub fn inverse_real_into(src: View<Complex32, 3>, mut dst: ViewMut<f32, 3>) -> Result<()> {
    let shape = dst.region().shape();
    let spectrum = src.region().shape();
    let (src, dst) = (dense(src)?, dense_mut(&mut dst)?);
    let plan = real_plan(shape, spectrum)?;
    let mut copy = Vec::new();
    copy.try_reserve_exact(src.len()).map_err(|_| Workspace)?;
    copy.extend_from_slice(src);
    plan.inverse_real_consume(&mut copy, &mut plan.scratch(true)?, dst)
}

/// Transform a full complex volume into a separate destination of equal shape.
/// Set `inverse` to true for the normalized inverse.
pub fn complex_into(
    src: View<Complex32, 3>,
    inverse: bool,
    mut dst: ViewMut<Complex32, 3>,
) -> Result<()> {
    let shape = src.region().shape();
    if shape != dst.region().shape() {
        return Err(Layout);
    }
    let (src, dst) = (dense(src)?, dense_mut(&mut dst)?);
    let plan = Plan::complex(shape.extents().map(|n| n as usize))?;
    plan.complex_into(src, inverse, &mut plan.scratch(inverse)?, dst)
}

/// Transform a full complex volume in place. Set `inverse` to true for
/// the normalized inverse.
pub fn complex_in_place(mut data: ViewMut<Complex32, 3>, inverse: bool) -> Result<()> {
    let shape = data.region().shape();
    let data = dense_mut(&mut data)?;
    let plan = Plan::complex(shape.extents().map(|n| n as usize))?;
    plan.complex_in_place(data, inverse, &mut plan.scratch(inverse)?)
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
    Complex(Volume, Axis),
    Complex1d(Axis),
}

struct Volume {
    shape: [usize; 3],
    y: Axis,
    z: Axis,
}

// CPU tuning: gather adjacent signals to amortize strided loads. The
// transformed axis stays complete even when the last group is short.
const GROUP: usize = 8;

fn gather<T: AsMut<[C]>>(
    blocks: &mut [T],
    batch_size: usize,
    fft: &dyn Fft<f32>,
    inverse: bool,
    work: &mut [C],
) {
    let len = fft.len();
    if len == 1 {
        return;
    }
    // CPU numerics: normalize each inverse axis once during scatter.
    let scale = 1. / len as f32;
    for start in (0..batch_size).step_by(GROUP) {
        let n = GROUP.min(batch_size - start);
        let (lines, scratch) = work.split_at_mut(len * n);
        let mut i = 0;
        for block in &mut *blocks {
            for row in block.as_mut().chunks_exact(batch_size) {
                for j in 0..n {
                    lines[j * len + i] = row[start + j];
                }
                i += 1;
            }
        }
        fft.process_with_scratch(lines, scratch);
        i = 0;
        for block in &mut *blocks {
            for row in block.as_mut().chunks_exact_mut(batch_size) {
                for j in 0..n {
                    let v = lines[j * len + i];
                    row[start + j] = if inverse { v * scale } else { v };
                }
                i += 1;
            }
        }
    }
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

fn axis(planner: &mut FftPlanner<f32>, n: usize) -> Axis {
    [planner.plan_fft_forward(n), planner.plan_fft_inverse(n)]
}

impl Volume {
    fn new(shape: [usize; 3], planner: &mut FftPlanner<f32>) -> Self {
        Self {
            shape,
            y: axis(planner, shape[1]),
            z: axis(planner, shape[0]),
        }
    }

    fn yz(&self, mut data: &mut [C], k: usize, inverse: bool, work: &mut [C]) {
        let cols = self.shape[1] * k;
        if inverse {
            gather(
                std::slice::from_mut(&mut data),
                cols,
                &*self.z[1],
                true,
                work,
            );
        }
        if self.shape[1] > 1 {
            for mut plane in data.chunks_exact_mut(cols) {
                gather(
                    std::slice::from_mut(&mut plane),
                    k,
                    &*self.y[inverse as usize],
                    inverse,
                    work,
                );
            }
        }
        if !inverse {
            gather(
                std::slice::from_mut(&mut data),
                cols,
                &*self.z[0],
                false,
                work,
            );
        }
    }
}

impl Plan {
    /// Real to packed complex and back. Keep the original width for the inverse.
    pub fn real(shape: [usize; 3]) -> Result<Self> {
        validate(&shape)?;
        let mut r = RealFftPlanner::new();
        Ok(Self(Transform::Real(
            Volume::new(shape, &mut FftPlanner::new()),
            r.plan_fft_forward(shape[2]),
            r.plan_fft_inverse(shape[2]),
        )))
    }

    /// Full complex spectrum in both directions.
    pub fn complex(shape: [usize; 3]) -> Result<Self> {
        validate(&shape)?;
        let mut planner = FftPlanner::new();
        let x = axis(&mut planner, shape[2]);
        Ok(Self(Transform::Complex(
            Volume::new(shape, &mut planner),
            x,
        )))
    }

    /// Plan only the transformed axis. The number of signals can vary
    /// between calls to [Self::complex_1d_in_place].
    pub fn complex_1d(length: usize) -> Result<Self> {
        validate(&[length])?;
        Ok(Self(Transform::Complex1d(axis(
            &mut FftPlanner::new(),
            length,
        ))))
    }

    fn scratch(&self, inverse: bool) -> Result<Vec<C>> {
        crate::types::filled(self.work_len(inverse), C::default())
    }

    /// Complex scratch count, excluding the additional real forward row.
    pub fn work_len(&self, inverse: bool) -> usize {
        let i = inverse as usize;
        let line = |a: &Axis, batch_size: usize| {
            if a[i].len() == 1 {
                0
            } else {
                GROUP.min(batch_size) * a[i].len() + a[i].get_inplace_scratch_len()
            }
        };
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
            Transform::Complex1d(a) => return line(a, GROUP).max(1),
        };
        x.max(1)
            .max(line(&volume.y, k))
            .max(line(&volume.z, volume.shape[1] * k))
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

    /// Preserve real input with one reusable row of at least W floats.
    pub fn forward_real_into(
        &self,
        src: &[f32],
        row: &mut [f32],
        work: &mut [C],
        dst: &mut [C],
    ) -> Result<()> {
        let Transform::Real(volume, f, _) = &self.0 else {
            return Err(Kernel);
        };
        self.check_real(volume, src.len(), dst.len(), work.len(), false)?;
        let w = volume.shape[2];
        let k = w / 2 + 1;
        let row = row.get_mut(..w).ok_or(Workspace)?;
        for (s, d) in src.chunks_exact(w).zip(dst.chunks_exact_mut(k)) {
            row.copy_from_slice(s);
            f.process_with_scratch(row, d, work).map_err(|_| Kernel)?;
        }
        volume.yz(dst, k, false, work);
        Ok(())
    }

    /// Consume the packed Hermitian spectrum, writing normalized real output.
    pub fn inverse_real_consume(
        &self,
        src: &mut [C],
        work: &mut [C],
        dst: &mut [f32],
    ) -> Result<()> {
        let Transform::Real(volume, _, b) = &self.0 else {
            return Err(Kernel);
        };
        self.check_real(volume, dst.len(), src.len(), work.len(), true)?;
        let w = volume.shape[2];
        let k = w / 2 + 1;
        volume.yz(src, k, true, work);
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

    /// Preserve a complex volume, writing the full result into dst.
    pub fn complex_into(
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
            dst.copy_from_slice(src);
            return self.complex_in_place(dst, true, work);
        }
        a[0].process_immutable_with_scratch(src, dst, work);
        volume.yz(dst, volume.shape[2], false, work);
        Ok(())
    }

    /// Transform a complex volume or a dense interleaved batch on a 1D plan.
    pub fn complex_in_place(
        &self,
        mut data: &mut [C],
        inverse: bool,
        work: &mut [C],
    ) -> Result<()> {
        if let Transform::Complex1d(axis) = &self.0 {
            let length = axis[0].len();
            if !data.len().is_multiple_of(length) {
                return Err(Buffer);
            }
            let batch_size = data.len() / length;
            return self.complex_1d_in_place(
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
            volume.yz(data, w, true, work);
        }
        a[inverse as usize].process_with_scratch(data, work);
        if inverse {
            let scale = 1. / w as f32;
            for v in data {
                *v *= scale;
            }
        } else {
            volume.yz(data, w, false, work);
        }
        Ok(())
    }

    /// Transform a batch of independent signals along one complete axis.
    ///
    /// Sample `t` of signal `b` is at `t * batch_size + b` in the logical
    /// concatenation of the blocks. Each block contains one or more complete
    /// sample positions. For a Z transform, pass one or more planes per
    /// block and the number of complex values per plane as `batch_size`.
    pub fn complex_1d_in_place<T: AsMut<[C]>>(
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
        let fft = &*axis[inverse as usize];
        let mut remaining = fft.len();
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
        gather(blocks, batch_size, fft, inverse, work);
        Ok(())
    }
}
