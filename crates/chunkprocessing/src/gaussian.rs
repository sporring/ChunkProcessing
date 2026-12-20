//! Three one-dimensional passes. Scratch belongs to the caller.
use crate::{region::Result, Boundary, ImageError, ImageViewMut, Shape, Window};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianMode {
    /// StackProcessing. Float32 accumulation and nearest-even UInt16.
    XyzZero,
    /// SciPy. Float64 accumulation and truncating UInt16.
    ZyxReflect,
}

/// Reusable normalized taps, indexed in ZYX order.
pub struct Gaussian {
    mode: GaussianMode,
    weights: [Vec<f64>; 3],
}

fn weights(sigma: f64, radius: Option<usize>, mode: GaussianMode) -> Result<Vec<f64>> {
    if !sigma.is_finite() || sigma <= 0. {
        return Err(ImageError::Kernel);
    }
    let r = radius.unwrap_or_else(|| match mode {
        GaussianMode::XyzZero => sigma.ceil() as usize,
        GaussianMode::ZyxReflect => (4. * sigma + 0.5) as usize,
    });
    let count = r
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or(ImageError::Overflow)?;
    let mut w = Vec::new();
    w.try_reserve_exact(count)
        .map_err(|_| ImageError::Overflow)?;
    let scale = -0.5 / (sigma * sigma);
    for i in 0..count {
        let d = i.abs_diff(r) as f64;
        w.push(if i == r { 1. } else { (scale * (d * d)).exp() });
    }
    match mode {
        GaussianMode::XyzZero => {
            let total: f32 = w.iter().map(|&v| v as f32).sum();
            for v in &mut w {
                *v = f64::from(*v as f32 / total)
            }
        }
        GaussianMode::ZyxReflect => {
            let total = pairwise_sum(&w);
            for v in &mut w {
                *v /= total
            }
        }
    }
    Ok(w)
}

// CPU numerics (docs/CPU.md): match NumPy's contiguous double reduction.
// One ulp in the denominator can change the truncated integer result.
fn pairwise_sum(values: &[f64]) -> f64 {
    if values.len() > 128 {
        let half = (values.len() / 2) / 8 * 8;
        return pairwise_sum(&values[..half]) + pairwise_sum(&values[half..]);
    }
    let (groups, tail) = values.as_chunks::<8>();
    let mut lanes = [0.; 8];
    for group in groups {
        for (sum, &v) in lanes.iter_mut().zip(group) {
            *sum += v
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let partial = ((a + b) + (c + d)) + ((e + f) + (g + h));
    tail.iter().fold(partial, |sum, &v| sum + v)
}

trait Pixel: Copy + Into<f64> {
    fn nearest(value: f32) -> Self;
    fn truncate(value: f64) -> Self;
}
impl Pixel for u16 {
    fn nearest(value: f32) -> Self {
        value.round_ties_even() as u16
    }
    fn truncate(value: f64) -> Self {
        value as u16
    }
}
impl Pixel for f32 {
    fn nearest(value: f32) -> Self {
        value
    }
    fn truncate(value: f64) -> Self {
        value as f32
    }
}

impl Gaussian {
    /// Sigma and optional radii are in array order, independent of pass order.
    pub fn new(sigma: [f64; 3], radius: Option<[usize; 3]>, mode: GaussianMode) -> Result<Self> {
        let axis = |i: usize| weights(sigma[i], radius.map(|r| r[i]), mode);
        Ok(Self {
            mode,
            weights: [axis(0)?, axis(1)?, axis(2)?],
        })
    }

    /// Number of scratch elements of the same type as the input.
    pub fn workspace_len(&self, domain: Shape<3>) -> Result<usize> {
        let [depth, h, w] = domain.extents();
        let area = Shape::new([h, w])?.elements()?;
        let planes = match self.mode {
            GaussianMode::XyzZero => 1 + depth.min(self.weights[0].len() as u64) as usize,
            GaussianMode::ZyxReflect => 2,
        };
        area.checked_mul(planes).ok_or(ImageError::Overflow)
    }

    pub fn apply_u16(
        &self,
        src: Window<u16, 3>,
        dst: ImageViewMut<u16, 3>,
        workspace: &mut [u16],
    ) -> Result<()> {
        self.apply(src, dst, workspace)
    }
    pub fn apply_f32(
        &self,
        src: Window<f32, 3>,
        dst: ImageViewMut<f32, 3>,
        workspace: &mut [f32],
    ) -> Result<()> {
        self.apply(src, dst, workspace)
    }

    fn apply<T: Pixel>(
        &self,
        src: Window<T, 3>,
        mut dst: ImageViewMut<T, 3>,
        work: &mut [T],
    ) -> Result<()> {
        let [depth, h, w] = src.shape().extents();
        let output = dst.region();
        if output.shape().extents()[1..] != [h, w] {
            return Err(ImageError::Layout);
        }
        let [kz, ky, kx] = &self.weights;
        let rz = (kz.len() / 2) as u64;
        let required = src.require(output, [rz, 0, 0])?;
        let n = self.workspace_len(src.shape())?;
        let area = h as usize * w as usize;
        let width = w as usize;
        let (tmp, buffer) = work
            .get_mut(..n)
            .ok_or(ImageError::Workspace)?
            .split_at_mut(area);
        let mut next = required.start[0];
        let slots = (buffer.len() / area) as u64;
        let slot = |z: u64| (z % slots) as usize * area;
        for z in output.start[0]..output.end[0] {
            match self.mode {
                GaussianMode::XyzZero => {
                    // Advance the ring only when a new source plane is needed.
                    while next < (z + 1).saturating_add(rz).min(depth) {
                        for (y, row) in tmp.chunks_exact_mut(width).enumerate() {
                            zero_row(kx, row, |delta, weight, x, acc| {
                                src.visit_shifted(
                                    [next, y as u64, x as u64],
                                    delta,
                                    acc,
                                    add_scaled(weight),
                                );
                            });
                        }
                        let base = slot(next);
                        for (y, row) in buffer[base..base + area]
                            .chunks_exact_mut(width)
                            .enumerate()
                        {
                            zero_columns(ky, y as u64, h, row, |sy| &tmp[sy as usize * width..]);
                        }
                        next += 1;
                    }
                    for y in 0..h {
                        zero_columns(kz, z, depth, dst.row_mut([z, y, 0]), |sz| {
                            &buffer[slot(sz) + y as usize * width..]
                        });
                    }
                }
                GaussianMode::ZyxReflect => {
                    for (y, row) in tmp.chunks_exact_mut(width).enumerate() {
                        reflect_columns(kz, z, depth, row, |sz, x| {
                            src.span([sz, y as u64, x as u64])
                        });
                    }
                    for (y, row) in buffer.chunks_exact_mut(width).enumerate() {
                        reflect_columns(ky, y as u64, h, row, |sy, x| {
                            &tmp[sy as usize * width + x..]
                        });
                    }
                    for (y, row) in buffer.chunks_exact(width).enumerate() {
                        reflect_x(kx, row, dst.row_mut([z, y as u64, 0]));
                    }
                }
            }
        }
        Ok(())
    }
}

// CPU tuning (docs/CPU.md): portable stack block in samples. No measured
// optimum yet. Count the per-call accumulator when changing its size.
const BLOCK: usize = 64;

fn add_scaled<T: Pixel>(weight: f32) -> impl Fn(&[T], &mut [f32]) {
    move |src, acc| {
        for (a, &v) in acc.iter_mut().zip(src) {
            *a += v.into() as f32 * weight;
        }
    }
}

fn zero_row<T: Pixel>(k: &[f64], out: &mut [T], mut add: impl FnMut(i128, f32, usize, &mut [f32])) {
    for (block, chunk) in out.chunks_mut(BLOCK).enumerate() {
        let mut acc = [0f32; BLOCK];
        for (i, &weight) in k.iter().enumerate() {
            add(
                i as i128 - (k.len() / 2) as i128,
                weight as f32,
                block * BLOCK,
                &mut acc[..chunk.len()],
            );
        }
        for (v, a) in chunk.iter_mut().zip(acc) {
            *v = T::nearest(a)
        }
    }
}

fn zero_columns<'a, T: Pixel + 'a>(
    k: &[f64],
    center: u64,
    len: u64,
    out: &mut [T],
    row: impl Fn(u64) -> &'a [T],
) {
    zero_row(k, out, |delta, weight, x, acc| {
        if let Some(i) = Boundary::Zero.map(i128::from(center) + delta, len) {
            add_scaled(weight)(&row(i)[x..], acc);
        }
    });
}

fn reflected(center: u64, delta: i128, len: u64) -> u64 {
    Boundary::Reflect
        .map(i128::from(center) + delta, len)
        .unwrap()
}

// CPU numerics (docs/CPU.md): the pinned SciPy arm64 build rounds products
// in complete eight-pair groups at radius >= 10. Its scalar loop uses FMA.
// The difference is observable for UInt16 even on a constant volume.
#[inline]
fn add_pair(sum: f64, weight: f64, pair: f64, i: usize, r: usize) -> f64 {
    if r >= 10 && i < r / 8 * 8 {
        sum + weight * pair
    } else {
        weight.mul_add(pair, sum)
    }
}

// SciPy's symmetric correlation starts with the center, then adds pairs
// from the outermost taps inwards. Preserve that order before truncation.
fn reflect_columns<'a, T: Pixel + 'a>(
    k: &[f64],
    center: u64,
    len: u64,
    out: &mut [T],
    span: impl Fn(u64, usize) -> &'a [T],
) {
    let r = k.len() / 2;
    for (block, chunk) in out.chunks_mut(BLOCK).enumerate() {
        let mut acc = [0f64; BLOCK];
        for i in std::iter::once(r).chain(0..r) {
            let left = reflected(center, i as i128 - r as i128, len);
            let right = reflected(center, (r - i) as i128, len);
            let mut j = 0;
            while j < chunk.len() {
                let x = block * BLOCK + j;
                let a = span(left, x);
                let b = span(right, x);
                let n = a.len().min(b.len()).min(chunk.len() - j);
                for t in 0..n {
                    let value = if i == r {
                        a[t].into()
                    } else {
                        a[t].into() + b[t].into()
                    };
                    acc[j + t] = add_pair(acc[j + t], k[i], value, i, r);
                }
                j += n;
            }
        }
        for (v, a) in chunk.iter_mut().zip(acc) {
            *v = T::truncate(a)
        }
    }
}

fn reflect_x<T: Pixel>(k: &[f64], src: &[T], out: &mut [T]) {
    let r = k.len() / 2;
    for (x, v) in out.iter_mut().enumerate() {
        let at = |delta: i128| src[reflected(x as u64, delta, src.len() as u64) as usize].into();
        let mut sum = k[r] * src[x].into();
        for (i, &w) in k[..r].iter().enumerate() {
            let d = (r - i) as i128;
            let pair = if x >= r && src.len() - x > r {
                src[x - (r - i)].into() + src[x + (r - i)].into()
            } else {
                at(-d) + at(d)
            };
            sum = add_pair(sum, w, pair, i, r);
        }
        *v = T::truncate(sum);
    }
}

/// Separable equal-weight plan with the same rolling storage as Gaussian.
pub fn box_filter(radius: [usize; 3]) -> Result<Gaussian> {
    let mut weights = [Vec::new(), Vec::new(), Vec::new()];
    for (v, r) in weights.iter_mut().zip(radius) {
        let n = r
            .checked_mul(2)
            .and_then(|x| x.checked_add(1))
            .ok_or(ImageError::Overflow)?;
        v.try_reserve_exact(n).map_err(|_| ImageError::Overflow)?;
        v.resize(n, f64::from(1f32 / n as f32));
    }
    Ok(Gaussian {
        mode: GaussianMode::XyzZero,
        weights,
    })
}
