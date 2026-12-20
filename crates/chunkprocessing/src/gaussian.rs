//! Up to three one-dimensional passes. Scratch belongs to the caller.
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

/// Allocation-free StackProcessing pass description. The optional size is
/// the public odd window length, unlike the radii accepted by Gaussian.
#[derive(Clone, Copy, Debug)]
pub struct GaussianPass {
    sigma: f64,
    count: usize,
}

impl GaussianPass {
    pub fn new(sigma: f64, window_size: Option<u32>) -> Result<Self> {
        if !sigma.is_finite() || sigma < 0. {
            return Err(ImageError::Kernel);
        }
        let width = window_size.unwrap_or_else(|| ((2. * sigma + 1.).ceil() as u32) | 1);
        if width.is_multiple_of(2) || width > i32::MAX as u32 {
            return Err(ImageError::Kernel);
        }
        Ok(Self {
            sigma,
            count: if sigma == 0. { 0 } else { width as usize },
        })
    }

    pub fn is_identity(self) -> bool {
        self.count == 0
    }
    pub fn radius(self) -> usize {
        self.count / 2
    }
    pub fn tap_count(self) -> usize {
        self.count
    }

    /// Fill exactly the requested storage without allocating a temporary.
    pub fn write_taps(self, dst: &mut [f32]) -> Result<()> {
        self.fill(dst)
    }

    // Resident plans store both profiles in f64. Round XYZ taps to f32
    // before summing and again after division, including for split calls.
    fn fill<T: Copy + From<f32> + Into<f64>>(self, dst: &mut [T]) -> Result<()> {
        if dst.len() != self.count {
            return Err(ImageError::Buffer);
        }
        if self.is_identity() {
            return Ok(());
        }
        let mut total = 0f32;
        for (i, tap) in dst.iter_mut().enumerate() {
            let v = coefficient(self.sigma, i.abs_diff(self.radius())) as f32;
            total += v;
            *tap = T::from(v);
        }
        for tap in dst {
            *tap = T::from((*tap).into() as f32 / total);
        }
        Ok(())
    }
}

fn coefficient(sigma: f64, offset: usize) -> f64 {
    if offset == 0 {
        return 1.;
    }
    let d = offset as f64;
    (-0.5 / (sigma * sigma) * (d * d)).exp()
}

fn width(radius: usize) -> Result<usize> {
    radius
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or(ImageError::Overflow)
}

fn weights(sigma: f64, radius: Option<usize>, mode: GaussianMode) -> Result<Vec<f64>> {
    if mode == GaussianMode::XyzZero {
        let size = radius
            .map(|r| u32::try_from(width(r)?).map_err(|_| ImageError::Overflow))
            .transpose()?;
        let pass = GaussianPass::new(sigma, size)?;
        let mut w = crate::filled(pass.tap_count(), 0.)?;
        pass.fill(&mut w)?;
        return Ok(w);
    }
    if !sigma.is_finite() || sigma < 0. {
        return Err(ImageError::Kernel);
    }
    let r = radius.unwrap_or((4. * sigma + 0.5) as usize);
    let count = width(r)?;
    if sigma == 0. {
        return Ok(Vec::new());
    }
    let mut w = Vec::new();
    w.try_reserve_exact(count)
        .map_err(|_| ImageError::Overflow)?;
    for i in 0..count {
        w.push(coefficient(sigma, i.abs_diff(r)));
    }
    let total = pairwise_sum(&w);
    for v in &mut w {
        *v /= total;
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

    /// The caller can forward the existing owner without invoking apply.
    pub fn is_identity(&self) -> bool {
        self.weights.iter().all(Vec::is_empty)
    }

    /// Effective input support in ZYX order. Active one-tap axes also have radius zero.
    pub fn radii(&self) -> [usize; 3] {
        self.weights.each_ref().map(|k| k.len() / 2)
    }

    /// Number of scratch elements of the same type as the input.
    pub fn workspace_len(&self, domain: Shape<3>) -> Result<usize> {
        let [depth, h, w] = domain.extents();
        let [z, y, x] = self.weights.each_ref().map(|k| !k.is_empty());
        let planes = match self.mode {
            GaussianMode::XyzZero => {
                let ring = if z && (x || y) {
                    depth.min(self.weights[0].len() as u64) as usize
                } else {
                    0
                };
                usize::from(x && y) + ring
            }
            GaussianMode::ZyxReflect => {
                (usize::from(x) + usize::from(y) + usize::from(z)).saturating_sub(1)
            }
        };
        if planes == 0 {
            return Ok(0);
        }
        Shape::new([h, w])?
            .elements()?
            .checked_mul(planes)
            .ok_or(ImageError::Overflow)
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
        let work = work.get_mut(..n).ok_or(ImageError::Workspace)?;
        if self.is_identity() {
            for p in output.rows() {
                src.visit_shifted(p, 0, dst.row_mut(p), |s, d| d.copy_from_slice(s));
            }
            return Ok(());
        }
        if n == 0 {
            let axis = self.weights.iter().position(|k| !k.is_empty()).unwrap();
            for p in output.rows() {
                self.source_row(src, axis, p, dst.row_mut(p));
            }
            return Ok(());
        }

        // Two or three active passes. Only XYZ needs a rolling Z window.
        let width = w as usize;
        let area = h as usize * width;
        let first = match self.mode {
            GaussianMode::XyzZero => {
                if kx.is_empty() {
                    1
                } else {
                    2
                }
            }
            GaussianMode::ZyxReflect => {
                if kz.is_empty() {
                    1
                } else {
                    0
                }
            }
        };
        let first_plane = |z, plane: &mut [T]| {
            for (y, row) in plane.chunks_exact_mut(width).enumerate() {
                self.source_row(src, first, [z, y as u64, 0], row);
            }
        };
        if self.mode == GaussianMode::ZyxReflect {
            let (tmp, buffer) = work.split_at_mut(area);
            for z in output.start[0]..output.end[0] {
                first_plane(z, tmp);
                let mut last = &tmp[..];
                if !kz.is_empty() && !ky.is_empty() {
                    for y in 0..h {
                        let j = y as usize * width;
                        let row = if kx.is_empty() {
                            dst.row_mut([z, y, 0])
                        } else {
                            &mut buffer[j..j + width]
                        };
                        reflect_columns(ky, y, h, row, |sy, x| &tmp[sy as usize * width + x..]);
                    }
                    last = buffer;
                }
                if !kx.is_empty() {
                    for (y, row) in last.chunks_exact(width).enumerate() {
                        reflect_x(kx, row, dst.row_mut([z, y as u64, 0]));
                    }
                }
            }
            return Ok(());
        }

        let xy = !kx.is_empty() && !ky.is_empty();
        let (tmp, buffer) = work.split_at_mut(if xy { area } else { 0 });
        let y_pass = |tmp: &[T], y, row: &mut [T]| {
            zero_columns(ky, y, h, row, |sy| &tmp[sy as usize * width..]);
        };
        let mut next = required.start[0];
        let slots = (buffer.len() / area) as u64;
        let slot = |z: u64| (z % slots) as usize * area;
        for z in output.start[0]..output.end[0] {
            if kz.is_empty() {
                first_plane(z, tmp);
                for y in 0..h {
                    y_pass(tmp, y, dst.row_mut([z, y, 0]));
                }
                continue;
            }
            while next < (z + 1).saturating_add(rz).min(depth) {
                let base = slot(next);
                let plane = &mut buffer[base..base + area];
                if xy {
                    first_plane(next, tmp);
                    for (y, row) in plane.chunks_exact_mut(width).enumerate() {
                        y_pass(tmp, y as u64, row);
                    }
                } else {
                    first_plane(next, plane);
                }
                next += 1;
            }
            for y in 0..h {
                zero_columns(kz, z, depth, dst.row_mut([z, y, 0]), |sz| {
                    &buffer[slot(sz) + y as usize * width..]
                });
            }
        }
        Ok(())
    }

    // Read the first active axis from the original owners, including when
    // a skipped pass would previously have produced a contiguous XY plane.
    fn source_row<T: Pixel>(&self, src: Window<T, 3>, axis: usize, p: [u64; 3], row: &mut [T]) {
        let k = &self.weights[axis];
        let len = src.shape().extents()[axis];
        match (self.mode, axis) {
            (GaussianMode::XyzZero, 2) => zero_row(k, row, |delta, weight, x, acc| {
                src.visit_shifted([p[0], p[1], x as u64], delta, acc, add_scaled(weight));
            }),
            (GaussianMode::XyzZero, _) => zero_row(k, row, |delta, weight, x, acc| {
                if let Some(i) = Boundary::Zero.map(i128::from(p[axis]) + delta, len) {
                    let mut q = p;
                    q[axis] = i;
                    q[2] = x as u64;
                    src.visit_shifted(q, 0, acc, add_scaled(weight));
                }
            }),
            (GaussianMode::ZyxReflect, 2) => {
                let span = src.span(p);
                if span.len() == row.len() {
                    reflect_x(k, span, row);
                } else {
                    // Resolve one owner per forward or backward run. A
                    // physical reflection can turn inside a single block.
                    reflect_blocks(k, row, |delta, x| {
                        let phase = (x as i128 + delta).rem_euclid(2 * i128::from(len));
                        if phase < i128::from(len) {
                            (src.span([p[0], p[1], phase as u64]), false)
                        } else {
                            let end = (2 * i128::from(len) - 1 - phase) as u64;
                            let view = src.view_at([p[0], p[1], end]);
                            let start = view.region().origin()[2];
                            let values = view.row([p[0], p[1], start]);
                            (&values[..=(end - start) as usize], true)
                        }
                    });
                }
            }
            (GaussianMode::ZyxReflect, _) => reflect_columns(k, p[axis], len, row, |i, x| {
                let mut q = p;
                q[axis] = i;
                q[2] = x as u64;
                src.span(q)
            }),
        }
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
    reflect_blocks(k, out, |delta, x| {
        (span(reflected(center, delta, len), x), false)
    })
}

fn reflect_blocks<'a, T: Pixel + 'a>(
    k: &[f64],
    out: &mut [T],
    span: impl Fn(i128, usize) -> (&'a [T], bool),
) {
    let get = |(values, reverse): (&[T], bool), i: usize| {
        values[if reverse { values.len() - 1 - i } else { i }].into()
    };
    let r = k.len() / 2;
    for (block, chunk) in out.chunks_mut(BLOCK).enumerate() {
        let mut acc = [0f64; BLOCK];
        for i in std::iter::once(r).chain(0..r) {
            let delta = (r - i) as i128;
            let mut j = 0;
            while j < chunk.len() {
                let x = block * BLOCK + j;
                let a = span(-delta, x);
                let b = span(delta, x);
                let n = a.0.len().min(b.0.len()).min(chunk.len() - j);
                for t in 0..n {
                    let value = if i == r {
                        get(a, t)
                    } else {
                        get(a, t) + get(b, t)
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
