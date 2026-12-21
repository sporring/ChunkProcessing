//! Reusable single-precision FFTs. Shapes are ZYX, with X contiguous.
//! Real transforms store only floor(W/2)+1 nonnegative X frequencies.
//! Use depth one for XY. A separate columns plan handles a complete Z
//! axis in consecutive slabs. Inverse transforms include normalization.
use crate::ImageError::{self, Buffer, Extent, Kernel, Overflow, Workspace};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
pub use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

type Result<T> = std::result::Result<T, ImageError>;
type C = Complex32;
type Axis = [Arc<dyn Fft<f32>>; 2];

enum X {
    Real(Arc<dyn RealToComplex<f32>>, Arc<dyn ComplexToReal<f32>>),
    Complex(Axis),
    Columns,
}

/// Immutable, shareable plan. Supply independent storage for concurrent calls.
/// Planning allocates tables. Execution borrows only the provided buffers.
pub struct Plan {
    shape: [usize; 3],
    x: X,
    y: Axis,
    z: Axis,
}

// CPU tuning: gather adjacent columns to amortize strided loads. The
// transformed axis stays complete even when the last group is short.
const GROUP: usize = 8;

fn gather<T: AsMut<[C]>>(
    slabs: &mut [T],
    cols: usize,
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
    for start in (0..cols).step_by(GROUP) {
        let n = GROUP.min(cols - start);
        let (lines, scratch) = work.split_at_mut(len * n);
        let mut i = 0;
        for slab in &mut *slabs {
            for row in slab.as_mut().chunks_exact(cols) {
                for j in 0..n {
                    lines[j * len + i] = row[start + j];
                }
                i += 1;
            }
        }
        fft.process_with_scratch(lines, scratch);
        i = 0;
        for slab in &mut *slabs {
            for row in slab.as_mut().chunks_exact_mut(cols) {
                for j in 0..n {
                    let v = lines[j * len + i];
                    row[start + j] = if inverse { v * scale } else { v };
                }
                i += 1;
            }
        }
    }
}

impl Plan {
    /// Real to packed complex and back. Keep the original width for the inverse.
    pub fn real(shape: [usize; 3]) -> Result<Self> {
        Self::new(shape, Some(true))
    }
    /// Full complex spectrum in both directions.
    pub fn complex(shape: [usize; 3]) -> Result<Self> {
        Self::new(shape, Some(false))
    }
    /// In-place Z only. The number of complete columns can vary between calls.
    pub fn columns(depth: usize) -> Result<Self> {
        Self::new([depth, 1, 1], None)
    }

    fn new(shape: [usize; 3], real: Option<bool>) -> Result<Self> {
        if shape.contains(&0) {
            return Err(Extent);
        }
        let [d, h, w] = shape;
        let n = d
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .ok_or(Overflow)?;
        if n > isize::MAX as usize / size_of::<C>() || shape.iter().any(|&v| v > i32::MAX as usize)
        {
            return Err(Overflow);
        }
        let mut planner = FftPlanner::new();
        let mut axis = |n| [planner.plan_fft_forward(n), planner.plan_fft_inverse(n)];
        let x = match real {
            Some(true) => {
                let mut r = RealFftPlanner::new();
                X::Real(r.plan_fft_forward(w), r.plan_fft_inverse(w))
            }
            Some(false) => X::Complex(axis(w)),
            None => X::Columns,
        };
        Ok(Self {
            shape,
            x,
            y: axis(h),
            z: axis(d),
        })
    }

    /// Complex scratch count, excluding the additional real forward row.
    pub fn work_len(&self, inverse: bool) -> usize {
        let i = inverse as usize;
        let x = match &self.x {
            X::Real(f, b) => {
                if inverse {
                    b.get_scratch_len()
                } else {
                    f.get_scratch_len()
                }
            }
            X::Complex(a) => a[i].get_inplace_scratch_len().max(if inverse {
                0
            } else {
                a[i].get_immutable_scratch_len()
            }),
            X::Columns => 0,
        };
        let line = |a: &Axis, cols: usize| {
            if a[i].len() == 1 {
                0
            } else {
                GROUP.min(cols) * a[i].len() + a[i].get_inplace_scratch_len()
            }
        };
        let [_, h, w] = self.shape;
        let k = if matches!(self.x, X::Real(..)) {
            w / 2 + 1
        } else {
            w
        };
        let cols = if matches!(self.x, X::Columns) {
            GROUP
        } else {
            h * k
        };
        x.max(1).max(line(&self.y, k)).max(line(&self.z, cols))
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

    fn check_real(&self, real: usize, packed: usize, work: usize, inverse: bool) -> Result<()> {
        let [d, h, w] = self.shape;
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
        dst: &mut [C],
        row: &mut [f32],
        work: &mut [C],
    ) -> Result<()> {
        let X::Real(f, _) = &self.x else {
            return Err(Kernel);
        };
        self.check_real(src.len(), dst.len(), work.len(), false)?;
        let w = self.shape[2];
        let k = w / 2 + 1;
        let row = row.get_mut(..w).ok_or(Workspace)?;
        for (s, d) in src.chunks_exact(w).zip(dst.chunks_exact_mut(k)) {
            row.copy_from_slice(s);
            f.process_with_scratch(row, d, work).map_err(|_| Kernel)?;
        }
        self.yz(dst, k, false, work);
        Ok(())
    }

    /// Consume the packed Hermitian spectrum, writing normalized real output.
    pub fn inverse_real_consume(
        &self,
        src: &mut [C],
        dst: &mut [f32],
        work: &mut [C],
    ) -> Result<()> {
        let X::Real(_, b) = &self.x else {
            return Err(Kernel);
        };
        self.check_real(dst.len(), src.len(), work.len(), true)?;
        let w = self.shape[2];
        let k = w / 2 + 1;
        self.yz(src, k, true, work);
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

    fn check_complex(&self, n: usize, work: usize, inverse: bool) -> Result<()> {
        if n != self.shape.iter().product::<usize>() {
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
        dst: &mut [C],
        inverse: bool,
        work: &mut [C],
    ) -> Result<()> {
        let X::Complex(a) = &self.x else {
            return Err(Kernel);
        };
        self.check_complex(dst.len(), work.len(), inverse)?;
        if src.len() != dst.len() {
            return Err(Buffer);
        }
        if inverse {
            dst.copy_from_slice(src);
            return self.complex_in_place(dst, true, work);
        }
        a[0].process_immutable_with_scratch(src, dst, work);
        self.yz(dst, self.shape[2], false, work);
        Ok(())
    }

    /// Transform a complex volume or a dense tile of complete Z columns.
    pub fn complex_in_place(
        &self,
        mut data: &mut [C],
        inverse: bool,
        work: &mut [C],
    ) -> Result<()> {
        let [d, _, w] = self.shape;
        if matches!(self.x, X::Columns) {
            let cols = data.len() / d;
            return self.z_slabs_in_place(std::slice::from_mut(&mut data), cols, inverse, work);
        }
        let X::Complex(a) = &self.x else {
            return Err(Kernel);
        };
        self.check_complex(data.len(), work.len(), inverse)?;
        if inverse {
            self.yz(data, w, true, work);
        }
        a[inverse as usize].process_with_scratch(data, work);
        if inverse {
            let scale = 1. / w as f32;
            for v in data {
                *v *= scale;
            }
        } else {
            self.yz(data, w, false, work);
        }
        Ok(())
    }

    /// Transform complete Z columns across consecutive exclusive slabs.
    /// Each slab contains a positive number of rows of `columns` complex values.
    pub fn z_slabs_in_place<T: AsMut<[C]>>(
        &self,
        slabs: &mut [T],
        columns: usize,
        inverse: bool,
        work: &mut [C],
    ) -> Result<()> {
        if !matches!(self.x, X::Columns) {
            return Err(Kernel);
        }
        if work.len() < self.work_len(inverse) {
            return Err(Workspace);
        }
        let mut remaining = self.shape[0];
        for s in &mut *slabs {
            let len = s.as_mut().len();
            if columns == 0 || len == 0 || len % columns != 0 {
                return Err(Buffer);
            }
            remaining = remaining.checked_sub(len / columns).ok_or(Buffer)?;
        }
        if remaining != 0 {
            return Err(Buffer);
        }
        gather(slabs, columns, &*self.z[inverse as usize], inverse, work);
        Ok(())
    }
}
