//! Independent exterior, precision and integer conversion choices.
use super::{gaussian::BLOCK, Gaussian, GaussianOptions, Precision, Rounding};
use crate::{Boundary, Scalar as Pixel};

pub(super) enum Kernel {
    Direct,
    Paired,
    Configured,
}

impl GaussianOptions {
    pub(super) fn paired_arithmetic(self) -> bool {
        self.precision == Precision::F64 && self.rounding == Rounding::Truncate
    }

    pub(super) fn periodic_direct(self) -> bool {
        self.boundary == Boundary::Periodic
            && self.precision == Precision::F32
            && self.rounding == Rounding::NearestEven
    }

    // Keep the two common row implementations independent of pass order.
    pub(super) fn kernel(self) -> Kernel {
        match (self.precision, self.boundary, self.rounding) {
            (Precision::F32, Boundary::Zero, Rounding::NearestEven) => Kernel::Direct,
            (Precision::F64, Boundary::Reflect, Rounding::Truncate) => Kernel::Paired,
            _ => Kernel::Configured,
        }
    }
}

impl Gaussian {
    // CPU numerics: match the tap order of the chosen precision. A column
    // maps one coordinate per tap. For X consume consecutive owner spans
    // and only resolve individual samples on the exterior.
    pub(super) fn configured<'a, T: Pixel + 'a>(
        &self,
        taps: &[f64],
        column: Option<(u64, u64)>,
        out: &mut [T],
        span: impl Fn(u64, usize) -> &'a [T],
    ) {
        let boundary = self.options.boundary;
        let width = out.len();
        let r = taps.len() / 2;
        for (block, dst) in out.chunks_mut(BLOCK).enumerate() {
            let start = block * BLOCK;
            let gather = |delta: i128, values: &mut [f64], second: bool| {
                let mut x = 0;
                let axis = if let Some((pos, len)) = column {
                    let Some(i) = boundary.map(pos as i128 + delta, len) else {
                        return;
                    };
                    i
                } else {
                    0
                };
                while x < values.len() {
                    let p = (start + x) as i128 + if column.is_some() { 0 } else { delta };
                    let exterior = p < 0 || p >= width as i128;
                    let i = if !exterior {
                        p as usize
                    } else if let Some(i) = boundary.map(p, width as u64) {
                        i as usize
                    } else if p < 0 {
                        x += (-p) as usize;
                        continue;
                    } else {
                        return;
                    };
                    let row = span(axis, i);
                    let n = if exterior {
                        1
                    } else {
                        row.len().min(values.len() - x)
                    };
                    for (a, &v) in values[x..x + n].iter_mut().zip(row) {
                        // CPU numerics: copying the first sample preserves -0.
                        // Only the second half of a symmetric pair is added.
                        *a = if second { *a + v.into() } else { v.into() };
                    }
                    x += n;
                }
            };
            let mut sums = [0.; BLOCK];
            let sums = &mut sums[..dst.len()];
            let mut tmp = [0.; BLOCK];
            let samples = &mut tmp[..dst.len()];
            match self.options.precision {
                Precision::F32 => {
                    for (j, &w) in taps.iter().enumerate() {
                        samples.fill(0.);
                        gather(j as i128 - r as i128, samples, false);
                        for (sum, &v) in sums.iter_mut().zip(samples.iter()) {
                            *sum = (v as f32).mul_add(w as f32, *sum as f32) as f64;
                        }
                    }
                }
                Precision::F64 => {
                    gather(0, samples, false);
                    for (sum, &v) in sums.iter_mut().zip(samples.iter()) {
                        *sum = taps[r].mul_add(v, 0.);
                    }
                    for (j, &w) in taps[..r].iter().enumerate() {
                        let d = (r - j) as i128;
                        samples.fill(0.);
                        gather(-d, samples, false);
                        gather(d, samples, true);
                        for (sum, &v) in sums.iter_mut().zip(samples.iter()) {
                            *sum = w.mul_add(v, *sum);
                        }
                    }
                }
            }
            for (v, &sum) in dst.iter_mut().zip(sums.iter()) {
                *v = match self.options.rounding {
                    Rounding::NearestEven => T::nearest(sum),
                    Rounding::Truncate => T::truncate(sum),
                }
            }
        }
    }
}
