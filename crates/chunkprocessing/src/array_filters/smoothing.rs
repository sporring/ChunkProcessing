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
    let n = elements(shape)?;
    if src.len() != n || dst.len() != n {
        return Err(ImageError::Buffer);
    }
    if plan.mode != GaussianMode::ZyxReflect || !cval.is_finite() {
        return Err(ImageError::Kernel);
    }
    let dims = shape.map(|v| v as u64);
    if mode == Mode::Reflect {
        return plan.apply_into(
            Window::whole(src, dims)?,
            ImageViewMut::new(dst, dims)?,
            work,
        );
    }
    let work = work
        .get_mut(..plan.workspace_len(Shape::new(dims)?)?)
        .ok_or(ImageError::Workspace)?;
    let w = shape[2];
    let area = shape[1] * shape[2];
    let [z, y, x] = &plan.weights;
    for (p, out) in dst.chunks_exact_mut(area).enumerate() {
        let mut plane = &src[p * area..(p + 1) * area];
        let mut scratch = &mut *work;
        if !z.is_empty() {
            if y.is_empty() && x.is_empty() {
                columns(z, mode, cval, src, p, out);
                continue;
            }
            let (tmp, next) = scratch.split_at_mut(area);
            columns(z, mode, cval, src, p, tmp);
            plane = tmp;
            scratch = next;
        }
        if !y.is_empty() {
            if x.is_empty() {
                for (i, row) in out.chunks_exact_mut(w).enumerate() {
                    columns(y, mode, cval, plane, i, row);
                }
                continue;
            }
            for (i, row) in scratch.chunks_exact_mut(w).enumerate() {
                columns(y, mode, cval, plane, i, row);
            }
            plane = scratch;
        }
        if !x.is_empty() {
            for (line, row) in plane.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
                smooth_x(x, mode, cval, line, row);
            }
        } else {
            out.copy_from_slice(plane);
        }
    }
    Ok(())
}

// CPU numerics: center then symmetric pairs, farthest first. Typed store per pass.
// CPU tuning: share the contiguous interior loop with the reflected path.
pub(super) fn smooth_x<T: Scalar>(k: &[f64], mode: Mode, cval: f64, src: &[T], out: &mut [T]) {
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
        let mut sum = k[r].mul_add(src[x].into(), 0.);
        for (i, &wt) in k[..r].iter().enumerate() {
            let delta = (r - i) as i64;
            let get = |shift| mode.shift(x, shift, n).map_or(cval, |q| src[q].into());
            sum = wt.mul_add(get(-delta) + get(delta), sum);
        }
        out[x] = T::truncate(sum);
    }
}

// One Z plane or Y row. Resolve missing constant spans outside the interior loop.
pub(super) fn columns<T: Scalar>(
    k: &[f64],
    mode: Mode,
    cval: f64,
    src: &[T],
    pos: usize,
    out: &mut [T],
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
            *v = T::truncate(sum);
        }
    }
}

pub trait SobelSample: Scalar {
    type Output;
    fn diff(hi: Self, lo: Self) -> Self {
        Self::truncate(hi.into() - lo.into())
    }
    fn smooth(a: Self, b: Self, c: Self) -> Self {
        Self::truncate(2. * b.into() + (a.into() + c.into()))
    }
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

pub fn sobel_magnitude_into<T: SobelSample>(
    shape: [usize; 3],
    rank: usize,
    src: &[T],
    dst: &mut [T::Output],
) -> Result<()> {
    sobel(shape, rank, src, dst, T::diff, T::smooth)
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
        |hi, lo| T::truncate(hi.into() - lo.into()),
        |a, b, c| T::truncate(2. * b.into() + (a.into() + c.into())),
    )
}

fn sobel<T: SobelSample>(
    shape: [usize; 3],
    rank: usize,
    src: &[T],
    dst: &mut [T::Output],
    diff: impl Fn(T, T) -> T,
    smooth: impl Fn(T, T, T) -> T,
) -> Result<()> {
    let n = elements(shape)?;
    if src.len() != n || dst.len() != n {
        return Err(ImageError::Buffer);
    }
    if rank != 3 && !(rank == 2 && shape[0] == 1) {
        return Err(ImageError::Rank);
    }
    // CPU numerics: each directional pass rounds to T. Square and add in T.
    let [_, h, w] = shape;
    for (row, out) in dst.chunks_exact_mut(w).enumerate() {
        let adjacent = |p: usize, n: usize| [p.saturating_sub(1), p, (p + 1).min(n - 1)];
        let planes = adjacent(row / h, shape[0]).map(|z| z * h * w);
        let rows = adjacent(row % h, h).map(|y| y * w);
        for (x, v) in out.iter_mut().enumerate() {
            let columns = adjacent(x, w);
            let at = |z: usize, y: usize, x: usize| -> T { src[planes[z] + rows[y] + columns[x]] };
            let across = |f: &dyn Fn(usize) -> T| smooth(f(0), f(1), f(2));
            let dy = |z, x| diff(at(z, 2, x), at(z, 0, x));
            let dx = |z, y| diff(at(z, y, 2), at(z, y, 0));
            *v = if rank == 2 {
                let b = across(&|x| dy(1, x));
                let c = across(&|y| dx(1, y));
                T::magnitude(b, c, T::default())
            } else {
                let a = across(&|x| across(&|y| diff(at(2, y, x), at(0, y, x))));
                let b = across(&|x| across(&|z| dy(z, x)));
                let c = across(&|y| across(&|z| dx(z, y)));
                T::magnitude(a, b, c)
            };
        }
    }
    Ok(())
}
