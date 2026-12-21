use super::*;
use crate::{Gaussian, GaussianMode, ImageViewMut, Shape, Window};

/// Dense ZYX smoothing. Keep the existing reflected implementation and tap planning.
pub fn gaussian_into<T: Scalar>(
    shape: [usize; 3],
    src: &[T],
    dst: &mut [T],
    work: &mut [T],
    plan: &Gaussian,
    mode: Mode,
    cval: f64,
) -> Result<()> {
    gaussian_passes(shape, src, dst, work, plan, mode, (cval, None))
}

/// One sampled first partial with smoothing on the other active axes.
/// Consume the plan to reuse its tap storage for the odd weights.
pub fn gaussian_partial_into<T: AnalysisSample>(
    shape: [usize; 3],
    src: &[T],
    dst: &mut [T],
    work: &mut [T],
    mut plan: Gaussian,
    mode: Mode,
    (axis, sigma): (usize, f64),
) -> Result<()> {
    if !matches!(mode, Mode::Reflect | Mode::Nearest)
        || axis >= 3
        || !sigma.is_finite()
        || sigma < 0.
    {
        return Err(ImageError::Kernel);
    }
    let k = &mut plan.weights[axis];
    if k.is_empty() != (sigma == 0.) {
        return Err(ImageError::Kernel);
    }
    let r = k.len() / 2;
    for (i, v) in k[..r].iter_mut().enumerate() {
        *v = *v * (r - i) as f64 / (sigma * sigma);
        if !v.is_finite() {
            return Err(ImageError::Kernel);
        }
    }
    gaussian_passes(shape, src, dst, work, &plan, mode, (0., Some(axis)))
}

// CPU numerics: positive slope gives a positive result, farthest pair first.
// Both modes supplied here always resolve a physical index.
pub(super) fn odd_x<T: Scalar>(weights: &[f64], mode: Mode, line: &[T], out: &mut [T]) {
    for (x, v) in out.iter_mut().enumerate() {
        let mut sum = 0.;
        let get = |d| line[mode.shift(x, d, line.len()).unwrap()].into();
        for (i, &wt) in weights.iter().enumerate() {
            let d = (weights.len() - i) as i64;
            sum = wt.mul_add(get(d) - get(-d), sum);
        }
        *v = T::truncate(sum);
    }
}

pub(super) fn odd_columns<T: Scalar>(
    weights: &[f64],
    mode: Mode,
    src: &[T],
    pos: usize,
    out: &mut [T],
) {
    let stride = out.len();
    let len = src.len() / stride;
    for (block, chunk) in out.chunks_mut(64).enumerate() {
        let mut sums = [0.; 64];
        let offset = |d| mode.shift(pos, d, len).unwrap() * stride + 64 * block;
        for (i, &wt) in weights.iter().enumerate() {
            let d = (weights.len() - i) as i64;
            let (lo, hi) = (offset(-d), offset(d));
            for (j, sum) in sums[..chunk.len()].iter_mut().enumerate() {
                *sum = wt.mul_add(src[hi + j].into() - src[lo + j].into(), *sum);
            }
        }
        for (v, sum) in chunk.iter_mut().zip(sums) {
            *v = T::truncate(sum);
        }
    }
}

fn gaussian_passes<T: Scalar>(
    shape: [usize; 3],
    src: &[T],
    dst: &mut [T],
    work: &mut [T],
    plan: &Gaussian,
    mode: Mode,
    (cval, derivative): (f64, Option<usize>),
) -> Result<()> {
    let n = elements(shape)?;
    if src.len() != n || dst.len() != n {
        return Err(ImageError::Buffer);
    }
    if plan.mode != GaussianMode::ZyxReflect || !cval.is_finite() {
        return Err(ImageError::Kernel);
    }
    let dims = shape.map(|v| v as u64);
    if mode == Mode::Reflect && derivative.is_none() {
        return plan.apply_into(
            Window::whole(src, dims)?,
            ImageViewMut::new(dst, dims)?,
            work,
        );
    }
    let work = work
        .get_mut(..plan.workspace_len(Shape::new(dims)?)?)
        .ok_or(ImageError::Workspace)?;
    let column = |axis: usize, src: &[T], pos: usize, out: &mut [T]| {
        let k = &plan.weights[axis];
        if derivative == Some(axis) {
            odd_columns(&k[..k.len() / 2], mode, src, pos, out);
        } else {
            columns(k, mode, cval, src, pos, out);
        }
    };
    let row = |x: &[f64], line: &[T], out: &mut [T]| {
        if derivative == Some(2) {
            odd_x(&x[..x.len() / 2], mode, line, out);
        } else {
            smooth_x(x, mode, cval, line, out);
        }
    };
    plane_passes(shape, src, dst, work, plan, column, row);
    Ok(())
}

// The caller has checked the dense image lengths and reserved one plane
// per intermediate pass. Keep order and scratch reuse common to both policies.
pub(super) fn plane_passes<T: Scalar>(
    shape: [usize; 3],
    src: &[T],
    dst: &mut [T],
    work: &mut [T],
    plan: &Gaussian,
    column: impl Fn(usize, &[T], usize, &mut [T]),
    row_pass: impl Fn(&[f64], &[T], &mut [T]),
) {
    let w = shape[2];
    let area = shape[1] * shape[2];
    let [z, y, x] = &plan.weights;
    for (p, out) in dst.chunks_exact_mut(area).enumerate() {
        let mut plane = &src[p * area..(p + 1) * area];
        let mut scratch = &mut *work;
        if !z.is_empty() {
            if y.is_empty() && x.is_empty() {
                column(0, src, p, out);
                continue;
            }
            let (tmp, next) = scratch.split_at_mut(area);
            column(0, src, p, tmp);
            plane = tmp;
            scratch = next;
        }
        if !y.is_empty() {
            if x.is_empty() {
                for (i, row) in out.chunks_exact_mut(w).enumerate() {
                    column(1, plane, i, row);
                }
                continue;
            }
            for (i, row) in scratch.chunks_exact_mut(w).enumerate() {
                column(1, plane, i, row);
            }
            plane = scratch;
        }
        if !x.is_empty() {
            for (line, row) in plane.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
                row_pass(x, line, row);
            }
        } else {
            out.copy_from_slice(plane);
        }
    }
}

// CPU numerics: center then symmetric pairs, farthest first. Typed store per pass.
// CPU tuning: share the contiguous interior loop with the reflected path.
pub(super) fn smooth_x<T: Scalar, U: Scalar>(
    k: &[f64],
    mode: Mode,
    cval: f64,
    src: &[T],
    out: &mut [U],
) {
    let r = k.len() / 2;
    let n = src.len();
    let left = r.min(n);
    let right = n.saturating_sub(r).max(left);
    crate::gaussian::reflect_forward(
        k,
        &mut out[left..right],
        |x| &src[r + x..],
        |d, x| {
            let p = r + x;
            (&src[p - d..], &src[p + d..])
        },
    );
    for x in (0..left).chain(right..n) {
        out[x] = smooth_edge(k, mode, cval, src, x);
    }
}

fn smooth_edge<T: Scalar, U: Scalar>(k: &[f64], mode: Mode, cval: f64, src: &[T], x: usize) -> U {
    let r = k.len() / 2;
    let mut sum = k[r].mul_add(src[x].into(), 0.);
    let get = |shift| {
        mode.shift(x, shift, src.len())
            .map_or(cval, |q| src[q].into())
    };
    for (i, &wt) in k[..r].iter().enumerate() {
        let d = (r - i) as i64;
        sum = wt.mul_add(get(-d) + get(d), sum);
    }
    U::truncate(sum)
}

// One Z plane or Y row. Resolve missing constant spans outside the interior loop.
pub(super) fn columns<T: Scalar, U: Scalar>(
    k: &[f64],
    mode: Mode,
    cval: f64,
    src: &[T],
    pos: usize,
    out: &mut [U],
) {
    const BLOCK: usize = 64;
    let r = k.len() / 2;
    let stride = out.len();
    let len = src.len() / stride;
    for (block, chunk) in out.chunks_mut(BLOCK).enumerate() {
        let span = |q: usize| &src[q * stride + block * BLOCK..][..chunk.len()];
        let mut acc = [0.; BLOCK];
        let sums = &mut acc[..chunk.len()];
        for (sum, &v) in sums.iter_mut().zip(span(pos)) {
            *sum = k[r].mul_add(v.into(), 0.);
        }
        for (i, &wt) in k[..r].iter().enumerate() {
            let d = (r - i) as i64;
            let get = |shift| mode.shift(pos, shift, len).map(span);
            match (get(-d), get(d)) {
                (Some(a), Some(b)) => {
                    for ((sum, &u), &v) in sums.iter_mut().zip(a).zip(b) {
                        *sum = wt.mul_add(u.into() + v.into(), *sum);
                    }
                }
                (Some(a), None) | (None, Some(a)) => {
                    for (sum, &v) in sums.iter_mut().zip(a) {
                        *sum = wt.mul_add(v.into() + cval, *sum);
                    }
                }
                (None, None) => {
                    for sum in &mut *sums {
                        *sum = wt.mul_add(cval + cval, *sum);
                    }
                }
            }
        }
        for (v, &sum) in chunk.iter_mut().zip(sums.iter()) {
            *v = U::truncate(sum);
        }
    }
}

/// Arithmetic for the reflected unnormalized Sobel operator.
pub trait SobelSample: Scalar {
    /// Storage type for the final magnitude.
    type Output;
    /// Take the directional difference in this arithmetic.
    fn diff(hi: Self, lo: Self) -> Self {
        Self::truncate(hi.into() - lo.into())
    }
    /// Apply the unnormalized three-tap smoothing weights 1, 2, 1.
    fn smooth(a: Self, b: Self, c: Self) -> Self {
        Self::truncate(2. * b.into() + (a.into() + c.into()))
    }
    /// Combine directional responses into a magnitude.
    fn magnitude(a: Self, b: Self, c: Self) -> Self::Output;
}

macro_rules! float_sobel {
    ($t:ty) => {
        impl SobelSample for $t {
            type Output = Self;
            fn magnitude(a: Self, b: Self, c: Self) -> Self {
                (a * a + b * b + c * c).sqrt()
            }
        }
    };
}
float_sobel!(f32);
float_sobel!(f64);

// The only binary16 outputs are roots of bytes. Nonzero roots are normal.
// Round the Float32 significand to ten fraction bits, ties to even.
fn half_root(x: f32) -> u16 {
    if x < 0. {
        return 0x7e00;
    }
    if x == 0. {
        return 0;
    }
    let bits = x.sqrt().to_bits();
    ((bits + 0xfff + ((bits >> 13) & 1) - (112 << 23)) >> 13) as u16
}

macro_rules! integer_sobel {
    ($t:ty,$out:ty,$root:expr) => {
        impl SobelSample for $t {
            type Output = $out;
            // CPU tuning: rectangular Sobel sums can stay in the
            // original ring of integers modulo 2^bits throughout.
            fn diff(hi: Self, lo: Self) -> Self {
                hi.wrapping_sub(lo)
            }
            fn smooth(a: Self, b: Self, c: Self) -> Self {
                a.wrapping_add(c).wrapping_add(b.wrapping_add(b))
            }
            fn magnitude(a: Self, b: Self, c: Self) -> Self::Output {
                let v = a
                    .wrapping_mul(a)
                    .wrapping_add(b.wrapping_mul(b))
                    .wrapping_add(c.wrapping_mul(c));
                $root(v as _)
            }
        }
    };
}
integer_sobel!(u8, u16, half_root);
integer_sobel!(i8, u16, half_root);
integer_sobel!(u16, f32, f32::sqrt);
integer_sobel!(i16, f32, f32::sqrt);
integer_sobel!(u32, f64, f64::sqrt);
integer_sobel!(i32, f64, f64::sqrt);

/// Compute reflected Sobel magnitudes in two or three dimensions. Integer arithmetic wraps.
pub fn sobel_magnitude_into<T: SobelSample>(
    shape: [usize; 3],
    rank: usize,
    src: &[T],
    dst: &mut [T::Output],
) -> Result<()> {
    sobel(
        shape,
        rank,
        src,
        dst,
        |v| v,
        (T::diff, T::smooth, T::magnitude),
    )
}

/// Explicit alternate directional stores for consumers using saturation.
/// Squaring and addition retain the input width and always wrap.
pub fn sobel_saturating_into<T: SobelSample<Output = f64>>(
    shape: [usize; 3],
    rank: usize,
    src: &[T],
    dst: &mut [f64],
) -> Result<()> {
    sobel(
        shape,
        rank,
        src,
        dst,
        |v| v,
        (
            |hi: T, lo: T| T::truncate(hi.into() - lo.into()),
            |a: T, b: T, c: T| T::truncate(2. * b.into() + (a.into() + c.into())),
            T::magnitude,
        ),
    )
}

/// Only 8, 16 and 32 bit integer input types implement this profile.
pub trait WideSobel: SobelSample + Into<i64> {
    /// Convert a nonnegative square root to the promoted output precision.
    fn store_root(root: f64) -> Self::Output;
}
macro_rules! wide {
    ($t:ty,$convert:expr) => {
        impl WideSobel for $t {
            fn store_root(root: f64) -> Self::Output {
                ($convert)(root)
            }
        }
    };
}
// A nonzero root for byte input is normal binary16 (1..=sqrt(3)*4080).
// CPU numerics: round directly from binary64, avoiding an extra Float32 tie.
fn wide_half(root: f64) -> u16 {
    if root == 0. {
        return 0;
    }
    let bits = root.to_bits();
    ((bits + (1u64 << 41) - 1 + ((bits >> 42) & 1) - ((1023 - 15) << 52)) >> 42) as u16
}
wide!(u8, wide_half);
wide!(i8, wide_half);
wide!(u16, |v| v as f32);
wide!(i16, |v| v as f32);
wide!(u32, |v| v);
wide!(i32, |v| v);

/// Compute reflected Sobel magnitudes with signed 64-bit directions and exact 128-bit squared sums.
pub fn sobel_wide_into<T: WideSobel>(
    shape: [usize; 3],
    rank: usize,
    src: &[T],
    dst: &mut [T::Output],
) -> Result<()> {
    sobel(
        shape,
        rank,
        src,
        dst,
        |v: T| -> i64 { v.into() },
        (
            |a, b| a - b,
            |a, b, c| a + 2 * b + c,
            |a, b, c| {
                let sq = |v: i64| i128::from(v).unsigned_abs().pow(2);
                T::store_root(((sq(a) + sq(b) + sq(c)) as f64).sqrt())
            },
        ),
    )
}

fn sobel<T: Copy, V: Copy + Default, U>(
    shape: [usize; 3],
    rank: usize,
    src: &[T],
    dst: &mut [U],
    load: impl Fn(T) -> V,
    (diff, smooth, magnitude): (
        impl Fn(V, V) -> V,
        impl Fn(V, V, V) -> V,
        impl Fn(V, V, V) -> U,
    ),
) -> Result<()> {
    let n = elements(shape)?;
    if src.len() != n || dst.len() != n {
        return Err(ImageError::Buffer);
    }
    if rank != 3 && !(rank == 2 && shape[0] == 1) {
        return Err(ImageError::Rank);
    }
    // CPU numerics: the selected profile determines directional and magnitude precision.
    let [_, h, w] = shape;
    for (row, out) in dst.chunks_exact_mut(w).enumerate() {
        let adjacent = |p: usize, n: usize| [p.saturating_sub(1), p, (p + 1).min(n - 1)];
        let planes = adjacent(row / h, shape[0]).map(|z| z * h * w);
        let rows = adjacent(row % h, h).map(|y| y * w);
        for (x, v) in out.iter_mut().enumerate() {
            let columns = adjacent(x, w);
            let at =
                |z: usize, y: usize, x: usize| -> V { load(src[planes[z] + rows[y] + columns[x]]) };
            let across = |f: &dyn Fn(usize) -> V| smooth(f(0), f(1), f(2));
            let dy = |z, x| diff(at(z, 2, x), at(z, 0, x));
            let dx = |z, y| diff(at(z, y, 2), at(z, y, 0));
            *v = if rank == 2 {
                let b = across(&|x| dy(1, x));
                let c = across(&|y| dx(1, y));
                magnitude(b, c, V::default())
            } else {
                let a = across(&|x| across(&|y| diff(at(2, y, x), at(0, y, x))));
                let b = across(&|x| across(&|z| dy(z, x)));
                let c = across(&|y| across(&|z| dx(z, y)));
                magnitude(a, b, c)
            };
        }
    }
    Ok(())
}

/// Arbitrary pass order and per-axis modes. Borrow the original input on the first
/// pass. Preserve one input line before replacing it on later passes.
pub fn gaussian_lines_into<T: Scalar, U: Scalar>(
    shape: [usize; 3],
    src: &[T],
    dst: &mut [U],
    work: &mut [U],
    plan: &Gaussian,
    passes: [(usize, Mode); 3],
    cval: f64,
) -> Result<()> {
    let n = elements(shape)?;
    if src.len() != n || dst.len() != n {
        return Err(ImageError::Buffer);
    }
    if plan.mode != GaussianMode::ZyxReflect || !cval.is_finite() {
        return Err(ImageError::Kernel);
    }
    let mut axes = passes.map(|p| p.0);
    axes.sort_unstable();
    if axes != [0, 1, 2] {
        return Err(ImageError::Axis);
    }
    if work.len() < *shape.iter().max().unwrap() {
        return Err(ImageError::Workspace);
    }
    let mut first = true;
    for (axis, mode) in passes {
        let k = &plan.weights[axis];
        if k.is_empty() {
            continue;
        }
        let r = k.len() / 2;
        let length = shape[axis];
        let stride = shape[axis + 1..].iter().product::<usize>();
        let line = &mut work[..length];
        // CPU tuning: contiguous blocks for the first strided pass, directly
        // from the original scalar type. Later passes must read before replacing.
        if first && stride > 1 {
            let group = length * stride;
            for (input, output) in src.chunks_exact(group).zip(dst.chunks_exact_mut(group)) {
                for (pos, row) in output.chunks_exact_mut(stride).enumerate() {
                    columns(k, mode, cval, input, pos, row);
                }
            }
        } else {
            for base in (0..n).step_by(length * stride) {
                for j in base..base + stride {
                    if first {
                        smooth_x(k, mode, cval, &src[j..j + length], &mut dst[j..j + length]);
                        continue;
                    }
                    for (i, v) in line.iter_mut().enumerate() {
                        *v = dst[j + i * stride];
                    }
                    if stride == 1 {
                        smooth_x(k, mode, cval, line, &mut dst[j..j + length]);
                        continue;
                    }
                    // CPU numerics: match smooth_x, including farthest pair first.
                    let left = r.min(length);
                    let right = length.saturating_sub(r).max(left);
                    for i in (0..left).chain(right..length) {
                        dst[j + i * stride] = smooth_edge(k, mode, cval, line, i);
                    }
                    let mut block = [U::default(); 64];
                    for i in (left..right).step_by(block.len()) {
                        let chunk = &mut block[..(right - i).min(64)];
                        crate::gaussian::reflect_forward(
                            k,
                            chunk,
                            |x| &line[i + x..],
                            |d, x| (&line[i + x - d..], &line[i + x + d..]),
                        );
                        for (t, &v) in chunk.iter().enumerate() {
                            dst[j + (i + t) * stride] = v;
                        }
                    }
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
