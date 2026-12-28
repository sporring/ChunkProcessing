//! Independent exterior, precision and integer conversion choices.
use super::{Boundary, Gaussian, GaussianOptions, Pixel, Precision, Rounding, BLOCK};

pub(super) enum Kernel {
    Direct,
    Paired,
    Configured,
}

impl GaussianOptions {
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
    // and only resolve individual samples on a reflected exterior.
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
            let add = |delta: i128, values: &mut [f64]| {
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
                        *a += v.into();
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
                        add(j as i128 - r as i128, samples);
                        for (sum, &v) in sums.iter_mut().zip(samples.iter()) {
                            *sum = (v as f32).mul_add(w as f32, *sum as f32) as f64;
                        }
                    }
                }
                Precision::F64 => {
                    add(0, samples);
                    for (sum, &v) in sums.iter_mut().zip(samples.iter()) {
                        *sum = taps[r].mul_add(v, 0.);
                    }
                    for (j, &w) in taps[..r].iter().enumerate() {
                        let d = (r - j) as i128;
                        samples.fill(0.);
                        add(-d, samples);
                        add(d, samples);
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
