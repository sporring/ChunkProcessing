//! Separable smoothing with temporary or caller-owned scratch.
use crate::{
    region::Result, Boundary, ImageError, Region, Scalar as Pixel, Shape, ViewMut, Window,
};

/// Order, exterior and arithmetic for separable smoothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianMode {
    /// Zero exterior. Fused Float32 accumulation and nearest-even UInt16.
    XyzZero,
    /// Reflected boundaries. Fused Float64 accumulation and truncating integers.
    ZyxReflect,
}

/// Reusable normalized taps, indexed in ZYX order.
pub struct Gaussian {
    pub(crate) mode: GaussianMode,
    pub(crate) weights: [Vec<f64>; 3],
}

/// Allocation-free StackProcessing pass description. The optional size is
/// the public odd window length, unlike the radii accepted by Gaussian.
#[derive(Clone, Copy, Debug)]
pub struct GaussianPass {
    sigma: f64,
    count: usize,
}

impl GaussianPass {
    /// Plan a nonnegative scale and an optional odd width. Zero scale skips the pass.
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

    /// Whether every requested smoothing pass can be skipped.
    pub fn is_identity(self) -> bool {
        self.count == 0
    }
    /// Required samples on each side of the output.
    pub fn radius(self) -> usize {
        self.count / 2
    }
    /// Number of coefficients required by [Self::write_taps].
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
    w.resize(count, 0.);
    normalized_into(sigma, &mut w);
    Ok(w)
}

pub(crate) fn normalized_into(sigma: f64, w: &mut [f64]) {
    let r = w.len() / 2;
    for (i, tap) in w.iter_mut().enumerate() {
        *tap = coefficient(sigma, i.abs_diff(r));
    }
    let total = pairwise_sum(w);
    for v in w {
        *v /= total;
    }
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

/// Smooth a window into a full-XY region with temporary coefficients and scratch.
/// For repeated calls use [Gaussian::new], [Gaussian::workspace_len] and
/// [Gaussian::apply_windowed] to reuse both.
pub fn gaussian_windowed_into<T: Pixel>(
    src: Window<T, 3>,
    sigma: [f64; 3],
    radius: Option<[usize; 3]>,
    mode: GaussianMode,
    dst: ViewMut<T, 3>,
) -> Result<()> {
    let plan = Gaussian::new(sigma, radius, mode)?;
    let required = plan.required(&src, dst.region())?;
    let mut work = crate::filled(plan.workspace_len(src.shape())?, T::default())?;
    plan.run(src, required, &mut work, dst)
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

    /// Smooth a borrowed window into a full-XY region with caller scratch.
    /// ZyxReflect accumulates in f64. XyzZero explicitly selects f32 arithmetic.
    pub fn apply_windowed<T: Pixel>(
        &self,
        src: Window<T, 3>,
        work: &mut [T],
        dst: ViewMut<T, 3>,
    ) -> Result<()> {
        let required = self.required(&src, dst.region())?;
        let n = self.workspace_len(src.shape())?;
        self.run(
            src,
            required,
            work.get_mut(..n).ok_or(ImageError::Workspace)?,
            dst,
        )
    }

    fn required<T: Pixel>(&self, src: &Window<T, 3>, output: Region<3>) -> Result<Region<3>> {
        if output.shape().extents()[1..] != src.shape().extents()[1..] {
            return Err(ImageError::Layout);
        }
        let rz = (self.weights[0].len() / 2) as u64;
        src.require(output, [rz, 0, 0])
    }

    fn run<T: Pixel>(
        &self,
        src: Window<T, 3>,
        required: Region<3>,
        work: &mut [T],
        mut dst: ViewMut<T, 3>,
    ) -> Result<()> {
        let [depth, h, w] = src.shape().extents();
        let output = dst.region();
        let [kz, ky, kx] = &self.weights;
        let rz = (kz.len() / 2) as u64;
        if self.is_identity() {
            return src.map_runs(dst, |s, d| d.copy_from_slice(s));
        }
        if work.is_empty() {
            let axis = self.weights.iter().position(|k| !k.is_empty()).unwrap();
            for z in output.start[0]..output.end[0] {
                self.source_plane(&src, axis, z, &mut dst);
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
        let first_plane = |z, plane: &mut [T]| -> Result<()> {
            let mut view = ViewMut::new(plane, [1, h, w])?.at([z, 0, 0])?;
            self.source_plane(&src, first, z, &mut view);
            Ok(())
        };
        if self.mode == GaussianMode::ZyxReflect {
            let (tmp, buffer) = work.split_at_mut(area);
            for z in output.start[0]..output.end[0] {
                first_plane(z, tmp)?;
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
                first_plane(z, tmp)?;
                for y in 0..h {
                    y_pass(tmp, y, dst.row_mut([z, y, 0]));
                }
                continue;
            }
            while next < (z + 1).saturating_add(rz).min(depth) {
                let base = slot(next);
                let plane = &mut buffer[base..base + area];
                if xy {
                    first_plane(next, tmp)?;
                    for (y, row) in plane.chunks_exact_mut(width).enumerate() {
                        y_pass(tmp, y as u64, row);
                    }
                } else {
                    first_plane(next, plane)?;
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

    // CPU tuning (docs/CPU.md): retain only references to complete XY owners
    // for the first pass. Handle pitched rows without packing a plane.
    fn source_plane<T: Pixel>(
        &self,
        src: &Window<T, 3>,
        axis: usize,
        z: u64,
        dst: &mut ViewMut<T, 3>,
    ) {
        const INLINE_PLANES: usize = 9;
        let shape = src.shape().extents();
        let k = &self.weights[axis];
        let r = if axis == 0 { (k.len() / 2) as u64 } else { 0 };
        let start = z.saturating_sub(r);
        let end = (z + 1).saturating_add(r).min(shape[0]);
        let first = src.view_at([start, 0, 0]);
        // A slab or a regular grid has the same transverse cuts at every Z.
        if first.region().end()[1..] != shape[1..] || end - start > INLINE_PLANES as u64 {
            for y in 0..shape[1] {
                let p = [z, y, 0];
                self.source_row(src, axis, p, dst.row_mut(p));
            }
            return;
        }
        let mut owners = [first; INLINE_PLANES];
        for (slot, i) in owners[1..].iter_mut().zip(start + 1..end) {
            *slot = src.view_at([i, 0, 0]);
        }
        for y in 0..shape[1] {
            let out = dst.row_mut([z, y, 0]);
            let row = |i| {
                if axis == 0 {
                    owners[(i - start) as usize].row([i, y, 0])
                } else {
                    first.row([z, i, 0])
                }
            };
            let center = if axis == 0 { z } else { y };
            match (self.mode, axis) {
                (GaussianMode::XyzZero, 2) => zero_x(k, row(y), out),
                (GaussianMode::ZyxReflect, 2) => reflect_x(k, row(y), out),
                (GaussianMode::XyzZero, _) => zero_columns(k, center, shape[axis], out, row),
                (GaussianMode::ZyxReflect, _) => {
                    reflect_columns(k, center, shape[axis], out, |i, x| &row(i)[x..])
                }
            }
        }
    }

    // Read the first active axis from the original owners, including when
    // a skipped pass would previously have produced a contiguous XY plane.
    fn source_row<T: Pixel>(&self, src: &Window<T, 3>, axis: usize, p: [u64; 3], row: &mut [T]) {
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
            // CPU numerics: match the dedicated XYZ axis passes.
            *a = (v.into() as f32).mul_add(weight, *a);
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
            *v = T::nearest(f64::from(a))
        }
    }
}

fn zero_x<T: Pixel>(k: &[f64], input: &[T], out: &mut [T]) {
    zero_row(k, out, |delta, w, x, acc| {
        let first = x as i128 + delta;
        let skip = (-first).max(0) as usize;
        let start = first.max(0) as usize;
        if skip < acc.len() && start < input.len() {
            add_scaled(w)(&input[start..], &mut acc[skip..]);
        }
    });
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

// CPU tuning (docs/CPU.md): most supports cross at most one edge.
// Avoid division on that path, even at the ends of very long axes.
#[inline]
fn reflected_pair(center: u64, d: u64, len: u64) -> (u64, u64) {
    if d <= len {
        let left = if d <= center {
            center - d
        } else {
            d - center - 1
        };
        let remaining = len - 1 - center;
        let right = if d <= remaining {
            center + d
        } else {
            len - (d - remaining)
        };
        (left, right)
    } else {
        let c = i128::from(center);
        let d = i128::from(d);
        (
            Boundary::Reflect.map(c - d, len).unwrap(),
            Boundary::Reflect.map(c + d, len).unwrap(),
        )
    }
}

// CPU numerics: fuse the center into +0, then apply one FMA per pair,
// outermost first. Preserve this order across row splits and all radii.
fn reflect_columns<'a, T: Pixel + 'a>(
    k: &[f64],
    center: u64,
    len: u64,
    out: &mut [T],
    span: impl Fn(u64, usize) -> &'a [T],
) {
    reflect_forward(
        k,
        out,
        |x| span(center, x),
        |d, x| {
            let (a, b) = reflected_pair(center, d as u64, len);
            (span(a, x), span(b, x))
        },
    );
}

// CPU tuning (docs/CPU.md): group independent samples along contiguous X.
// Slabs and regular grids share the same X cuts in every Y/Z row.
// On the X interior both shifted rows cover the entire destination run.
#[inline]
pub(crate) fn reflect_forward<'a, T: Pixel + 'a, U: Pixel>(
    k: &[f64],
    out: &mut [U],
    center: impl Fn(usize) -> &'a [T],
    spans: impl Fn(usize, usize) -> (&'a [T], &'a [T]),
) {
    let r = k.len() / 2;
    let mut x = 0;
    while x < out.len() {
        let src = center(x);
        let n = BLOCK.min(src.len()).min(out.len() - x);
        let mut acc = [0.; BLOCK];
        let sums = &mut acc[..n];
        for (sum, &v) in sums.iter_mut().zip(src) {
            *sum = k[r].mul_add(v.into(), 0.);
        }
        for (i, &w) in k[..r].iter().enumerate() {
            let (a, b) = spans(r - i, x);
            for ((sum, &u), &v) in sums.iter_mut().zip(&a[..n]).zip(&b[..n]) {
                *sum = w.mul_add(u.into() + v.into(), *sum);
            }
        }
        for (v, &a) in out[x..x + n].iter_mut().zip(sums.iter()) {
            *v = U::truncate(a);
        }
        x += n;
    }
}

// X-only pass across independently owned pieces, including backward spans.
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
                    acc[j + t] = k[i].mul_add(value, acc[j + t]);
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
    if r > src.len() / 2 {
        // Overlapping borders can reflect more than once.
        for (x, v) in out.iter_mut().enumerate() {
            let mut sum = k[r].mul_add(src[x].into(), 0.);
            for (i, &w) in k[..r].iter().enumerate() {
                let (a, b) = reflected_pair(x as u64, (r - i) as u64, src.len() as u64);
                sum = w.mul_add(src[a as usize].into() + src[b as usize].into(), sum);
            }
            *v = T::truncate(sum);
        }
        return;
    }
    reflect_forward(
        k,
        &mut out[r..src.len() - r],
        |x| &src[r + x..],
        |d, x| {
            let center = r + x;
            (&src[center - d..], &src[center + d..])
        },
    );
    // CPU tuning (docs/CPU.md): mirror the left indices for the right
    // edge. With disjoint borders x+d is always inside the row.
    let last = src.len() - 1;
    for x in 0..r {
        let mut left = k[r].mul_add(src[x].into(), 0.);
        let mut right = k[r].mul_add(src[last - x].into(), 0.);
        for (i, &w) in k[..r].iter().enumerate() {
            let d = r - i;
            let a = if d <= x { x - d } else { d - x - 1 };
            let b = x + d;
            left = w.mul_add(src[a].into() + src[b].into(), left);
            right = w.mul_add(src[last - b].into() + src[last - a].into(), right);
        }
        out[x] = T::truncate(left);
        out[last - x] = T::truncate(right);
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

#[cfg(test)]
#[path = "../tests/unit/gaussian.rs"]
mod tests;
