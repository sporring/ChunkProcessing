//! Whole-array variants for selected-axis derivatives and non-flat morphology.
use super::*;
use crate::{Gaussian, GaussianMode};

/// Parameters of a separable sampled Gaussian derivative.
pub struct Derivative {
    /// Standard deviations in ZYX order. Zero skips the pass.
    pub sigma: [f64; 3],
    /// Optional support radii along Z, Y and X.
    pub radius: Option<[usize; 3]>,
    /// Derivative order 0 through 6 per axis. At least one must be nonzero for derivatives. Use all zeros for propagation-only smoothing.
    pub orders: [u8; 3],
    /// Axis and boundary pairs in execution order, including skipped axes.
    pub passes: [(usize, Mode); 3],
    /// Exterior sample used by constant mode.
    pub cval: f64,
}

/// Evaluate the sampled derivative polynomial on one half of each kernel.
fn derivative_taps(params: &Derivative) -> Result<[Vec<f64>; 3]> {
    validate(params)?;
    let mut taps = Gaussian::new(params.sigma, params.radius, GaussianMode::ZyxReflect)?.weights;
    for (axis, k) in taps.iter_mut().enumerate() {
        differentiate(k, params.orders[axis], params.sigma[axis])?;
    }
    Ok(taps)
}

pub(super) fn validate(params: &Derivative) -> Result<()> {
    let mut axes = params.passes.map(|(axis, _)| axis);
    axes.sort_unstable();
    if axes != [0, 1, 2]
        || params.orders == [0; 3]
        || params.orders.iter().any(|&v| v > 6)
        || !params.cval.is_finite()
    {
        return Err(ImageError::Kernel);
    }
    Ok(())
}

pub(super) fn differentiate(k: &mut [f64], order: u8, sigma: f64) -> Result<()> {
    if k.is_empty() || order == 0 {
        return Ok(());
    }
    let variance = sigma * sigma;
    let r = k.len() / 2;
    for (i, tap) in k[..=r].iter_mut().enumerate() {
        let d = (r - i) as f64;
        let (mut prev, mut p) = (1., d / variance);
        for j in 1..order {
            (prev, p) = (p, (d * p - f64::from(j) * prev) / variance);
        }
        *tap *= p;
        if !tap.is_finite() {
            return Err(ImageError::Kernel);
        }
    }
    Ok(())
}

/// Reuse the destination between axes and preserve a single line before overwriting.
pub fn gaussian_derivative_into<T: Scalar, U: AnalysisSample>(
    shape: [usize; 3],
    src: &[T],
    dst: &mut [U],
    work: &mut [U],
    params: &Derivative,
) -> Result<()> {
    let n = elements(shape)?;
    if src.len() != n || dst.len() != n {
        return Err(ImageError::Buffer);
    }
    if work.len() < *shape.iter().max().unwrap() {
        return Err(ImageError::Workspace);
    }
    let taps = derivative_taps(params)?;
    let mut first = true;
    for (axis, mode) in params.passes {
        let k = &taps[axis];
        if k.is_empty() {
            continue;
        }
        let odd = params.orders[axis] % 2 == 1;
        let stride = shape[axis + 1..].iter().product::<usize>();
        let len = shape[axis];
        let line = &mut work[..len];
        // CPU tuning: a first even derivative or smoothing pass can read
        // contiguous spans directly from the immutable volume.
        if first && !odd && stride > 1 {
            let group = stride * len;
            for (input, output) in src.chunks_exact(group).zip(dst.chunks_exact_mut(group)) {
                for (i, row) in output.chunks_exact_mut(stride).enumerate() {
                    smoothing::columns(k, mode, params.cval, input, i, row);
                }
            }
            first = false;
            continue;
        }
        for base in (0..n).step_by(len * stride) {
            for j in base..base + stride {
                let opts = (k.as_slice(), mode, params.cval, odd);
                if first {
                    // Keep the original integers through the first sum. In
                    // particular, adjacent UInt32 values may coincide in f32.
                    derivative_line(opts, &src[j..], stride, &mut dst[j..], stride, len);
                } else {
                    for (i, v) in line.iter_mut().enumerate() {
                        *v = dst[j + i * stride];
                    }
                    derivative_line(opts, line, 1, &mut dst[j..], stride, len);
                }
            }
        }
        first = false;
    }
    if first {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = U::truncate(v.into());
        }
    }
    Ok(())
}

fn derivative_line<T: Scalar, U: Scalar>(
    (k, mode, cval, odd): (&[f64], Mode, f64, bool),
    line: &[T],
    step: usize,
    dst: &mut [U],
    stride: usize,
    len: usize,
) {
    let r = k.len() / 2;
    let left = r.min(len);
    let right = len.saturating_sub(r).max(left);
    // CPU numerics: symmetric/antisymmetric pairs, farthest first.
    let pair = |a: T, b: T| {
        if odd {
            b.into() - a.into()
        } else {
            a.into() + b.into()
        }
    };
    for i in (0..left).chain(right..len) {
        let get = |d| {
            mode.shift(i, d, len)
                .map_or(cval, |q| line[q * step].into())
        };
        let mut sum = k[r] * line[i * step].into();
        for (t, &weight) in k[..r].iter().enumerate() {
            let d = (r - t) as i64;
            let v = if odd {
                get(d) - get(-d)
            } else {
                get(d) + get(-d)
            };
            sum = weight.mul_add(v, sum);
        }
        dst[i * stride] = U::truncate(sum);
    }
    // CPU tuning: accumulate the interior in fixed-size runs
    // before scattering a completed line back to its own axis.
    for i in (left..right).step_by(64) {
        let mut acc = [0.; 64];
        let sums = &mut acc[..64.min(right - i)];
        for (j, s) in sums.iter_mut().enumerate() {
            *s = k[r] * line[(i + j) * step].into();
        }
        for (t, &weight) in k[..r].iter().enumerate() {
            let d = r - t;
            for (j, s) in sums.iter_mut().enumerate() {
                *s = weight.mul_add(pair(line[(i + j - d) * step], line[(i + j + d) * step]), *s);
            }
        }
        for (offset, &s) in sums.iter().enumerate() {
            dst[(i + offset) * stride] = U::truncate(s);
        }
    }
}

// Arithmetic differs at the cache and final store. Keep support, physical
// edge handling, row reuse and the order of the two passes identical.
trait Votes<T>: Copy {
    type Cache: Copy + Into<Self>;
    fn initial(dilate: bool) -> Self;
    fn combine(self, sample: Self, height: Self, dilate: bool) -> Self;
    fn cache(self) -> Self::Cache;
    fn finish(self, original: T, operation: Operation) -> T;
}

impl<T: GreySample> Votes<T> for f64 {
    type Cache = T;
    fn initial(dilate: bool) -> Self {
        if dilate {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }
    }
    fn combine(self, sample: Self, height: Self, dilate: bool) -> Self {
        if dilate {
            self.max(sample + height)
        } else {
            self.min(sample - height)
        }
    }
    fn cache(self) -> T {
        T::structured_store(self)
    }
    fn finish(self, original: T, operation: Operation) -> T {
        let v = T::structured_store(self);
        match operation {
            WhiteTophat => original.difference(v),
            BlackTophat => v.difference(original),
            _ => v,
        }
    }
}

impl<T: GreySample + Into<i64> + TryFrom<i64>> Votes<T> for i64 {
    type Cache = i64;
    fn initial(dilate: bool) -> Self {
        if dilate {
            i64::MIN
        } else {
            i64::MAX
        }
    }
    fn combine(self, sample: Self, height: Self, dilate: bool) -> Self {
        if dilate {
            self.max(sample + height)
        } else {
            self.min(sample - height)
        }
    }
    fn cache(self) -> i64 {
        self
    }
    fn finish(self, original: T, operation: Operation) -> T {
        let x: i64 = original.into();
        let value = match operation {
            WhiteTophat => x - self,
            BlackTophat => self - x,
            _ => self,
        };
        T::try_from(value).unwrap_or(if value < 0 { T::LOW } else { T::HIGH })
    }
}

// Keep each physical row pinned until all X blocks of this output row
// have consumed it. A probe only crosses pinned slots, so a later lookup
// of the same key follows the same path. Both indices are below D * H.
#[derive(Clone, Copy)]
struct RowTag {
    key: usize,
    pinned_by: usize,
}

fn claim_row(tags: &mut [RowTag], start: usize, key: usize, output: usize) -> Option<usize> {
    let mut slot = start;
    loop {
        let tag = &mut tags[slot];
        if tag.key == key || tag.pinned_by != output {
            tag.pinned_by = output;
            return Some(slot);
        }
        slot += 1;
        if slot == tags.len() {
            slot = 0;
        }
        if slot == start {
            return None;
        }
    }
}

impl<T: GreySample> Neighborhood<'_, T> {
    /// Number of typed scratch elements for non-flat morphology.
    pub fn structured_workspace(&self, shape: [usize; 3]) -> Result<usize> {
        let [d, h, w] = shape;
        elements(shape)?;
        if self.offsets.is_empty() || !T::TOPHAT || matches!(self.operation, Median | Maximum) {
            return Err(ImageError::Kernel);
        }
        Ok(if matches!(self.operation, Minimum | Dilation) {
            0
        } else {
            self.offsets.len().min((d * h - 1).max(1)) * w
        })
    }

    /// Heights apply before the extrema and conversion occurs once per pass.
    pub fn structured_into(
        &self,
        shape: [usize; 3],
        src: &[T],
        dst: &mut [T],
        work: &mut [T],
        heights: &[f64],
    ) -> Result<()> {
        if heights.iter().any(|&v| !T::valid_height(v)) {
            return Err(ImageError::Kernel);
        }
        self.structured_passes(shape, src, dst, work, heights)
    }

    /// Keep exact signed votes through both passes and any top-hat difference.
    pub fn structured_wide_into(
        &self,
        shape: [usize; 3],
        src: &[T],
        dst: &mut [T],
        work: &mut [i64],
        heights: &[i64],
    ) -> Result<()>
    where
        T: Into<i64> + TryFrom<i64>,
    {
        // With <=32-bit pixels the largest expression uses at most two
        // samples and two heights, bounded in magnitude by 2^34.
        if heights.iter().any(|v| v.unsigned_abs() > 1 << 32) {
            return Err(ImageError::Kernel);
        }
        self.structured_passes(shape, src, dst, work, heights)
    }

    // CPU tuning: contiguous X spans keep the boundary and height
    // resolution outside the common inner loop, even for sparse supports.
    fn vote<A: Votes<T>, V: Copy + Into<A>>(
        &self,
        best: &mut [A],
        input: Option<&[V]>,
        x: usize,
        dx: i64,
        height: A,
        dilate: bool,
    ) where
        T: Into<A>,
    {
        let combine = |v: &mut A, s: V| {
            *v = A::combine(*v, s.into(), height, dilate);
        };
        let Some(row) = input else {
            for v in best {
                *v = A::combine(*v, self.cval.into(), height, dilate);
            }
            return;
        };
        let w = row.len();
        let start = x as i64 + dx;
        let left = (-start).clamp(0, best.len() as i64) as usize;
        let right = (w as i64 - start).clamp(0, best.len() as i64) as usize;
        if right > left {
            let from = (start + left as i64) as usize;
            for (v, &s) in best[left..right].iter_mut().zip(&row[from..]) {
                combine(v, s);
            }
        }
        for i in (0..left).chain(right..best.len()) {
            let value = self
                .mode
                .shift(x + i, dx, w)
                .map_or_else(|| self.cval.into(), |q| row[q].into());
            best[i] = A::combine(best[i], value, height, dilate);
        }
    }

    fn structured_passes<A: Votes<T>>(
        &self,
        shape: [usize; 3],
        src: &[T],
        dst: &mut [T],
        work: &mut [A::Cache],
        heights: &[A],
    ) -> Result<()>
    where
        T: Into<A>,
    {
        let n = elements(shape)?;
        if src.len() != n || dst.len() != n {
            return Err(ImageError::Buffer);
        }
        if heights.len() != self.offsets.len() {
            return Err(ImageError::Kernel);
        }
        let work = work
            .get_mut(..self.structured_workspace(shape)?)
            .ok_or(ImageError::Workspace)?;
        let [d, h, w] = shape;
        let opening = matches!(self.operation, Minimum | Opening | WhiteTophat);
        let location = |row: usize, [dz, dy, dx]: [i32; 3], dilate: bool| {
            let sign = if dilate { -1i64 } else { 1 };
            let z = self.mode.shift(row / h, sign * i64::from(dz), d);
            let y = self.mode.shift(row % h, sign * i64::from(dy), h);
            (z.zip(y), sign * i64::from(dx))
        };
        const BLOCK: usize = 64;
        let first = |row: usize, b: usize, len: usize| {
            #[cfg(test)]
            tests::FIRST_PIXELS.update(|n| n + len);
            let mut best = [A::initial(!opening); BLOCK];
            for (&offset, &height) in self.offsets.iter().zip(heights) {
                let (zy, dx) = location(row, offset, !opening);
                let input = zy.map(|(z, y)| &src[(z * h + y) * w..(z * h + y + 1) * w]);
                self.vote(&mut best[..len], input, b * BLOCK, dx, height, !opening);
            }
            best
        };
        if work.is_empty() {
            for (i, row) in dst.chunks_exact_mut(w).enumerate() {
                for (b, chunk) in row.chunks_mut(BLOCK).enumerate() {
                    let best = first(i, b, chunk.len());
                    for (v, value) in chunk.iter_mut().zip(best) {
                        *v = value.finish(self.cval, self.operation);
                    }
                }
            }
            return Ok(());
        }
        // CPU tuning: keep the spatial mapping for reuse across output
        // rows, but resolve conflicts before another block needs the row.
        let slots = work.len() / w;
        let planes = self.cache_layout(shape).0.min(d);
        let mut tags = crate::filled(
            slots,
            RowTag {
                key: usize::MAX,
                pinned_by: usize::MAX,
            },
        )?;
        // All physical rows can exceed scratch by one. Shifted X votes
        // often straddle the same two blocks. Keep both, even across a
        // wrap seam where the first and last blocks may have equal parity.
        let mut extra = [[A::initial(!opening); BLOCK]; 2];
        let mut cached = [None; 2];
        let mut recent = 0;
        let mut extra_sample = |key: usize, x: usize| {
            let k = x / BLOCK;
            if cached[recent] != Some((key, k)) {
                recent ^= 1;
                if cached[recent] != Some((key, k)) {
                    extra[recent] = first(key, k, BLOCK.min(w - k * BLOCK));
                    cached[recent] = Some((key, k));
                }
            }
            extra[recent][x % BLOCK].cache().into()
        };
        for (i, row) in dst.chunks_exact_mut(w).enumerate() {
            let mut overflow = None;
            for (b, chunk) in row.chunks_mut(BLOCK).enumerate() {
                let mut best = [A::initial(opening); BLOCK];
                let sums = &mut best[..chunk.len()];
                for (&offset, &height) in self.offsets.iter().zip(heights) {
                    let (zy, dx) = location(i, offset, opening);
                    let Some((z, y)) = zy else {
                        self.vote::<A, A::Cache>(sums, None, b * BLOCK, dx, height, opening);
                        continue;
                    };
                    let key = z * h + y;
                    let start = y.wrapping_mul(planes).wrapping_add(z) % slots;
                    let slot = if overflow == Some(key) {
                        None
                    } else {
                        claim_row(&mut tags, start, key, i)
                    };
                    let Some(slot) = slot else {
                        overflow = Some(key);
                        for (j, v) in sums.iter_mut().enumerate() {
                            let sample = self
                                .mode
                                .shift(b * BLOCK + j, dx, w)
                                .map_or_else(|| self.cval.into(), |x| extra_sample(key, x));
                            *v = A::combine(*v, sample, height, opening);
                        }
                        continue;
                    };
                    let block = &mut work[slot * w..(slot + 1) * w];
                    if tags[slot].key != key {
                        for (j, part) in block.chunks_mut(BLOCK).enumerate() {
                            let values = first(key, j, part.len());
                            for (v, value) in part.iter_mut().zip(values) {
                                *v = value.cache();
                            }
                        }
                        tags[slot].key = key;
                    }
                    self.vote(sums, Some(block), b * BLOCK, dx, height, opening);
                }
                for (x, v) in chunk.iter_mut().enumerate() {
                    *v = best[x].finish(src[i * w + b * BLOCK + x], self.operation);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/structured.rs"]
mod tests;
