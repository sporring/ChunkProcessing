//! Single-axis cross-correlation with the separately specified StackProcessing
//! rounding profile. See spec/operations/axis-pass.md and docs/CPU.md.
use crate::ConvolutionError;
use std::ops::Range;

pub const MAX_AXIS_TAPS: usize = 63;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

/// Half-open global Z interval, clipped only to physical bounds.
pub fn axis_input_range(
    depth: usize,
    z: usize,
    axis: Axis,
    tap_count: usize,
) -> Result<Range<usize>, ConvolutionError> {
    if z >= depth {
        return Err(ConvolutionError::Shape);
    }
    if tap_count.is_multiple_of(2) || tap_count > MAX_AXIS_TAPS {
        return Err(ConvolutionError::Kernel);
    }
    let r = if axis == Axis::Z { tap_count / 2 } else { 0 };
    Ok(z.saturating_sub(r)..(z + 1).saturating_add(r).min(depth))
}

mod sealed {
    pub trait Sample: Copy + Into<f32> {
        fn from_sum(sum: f32) -> Self;
    }
    impl Sample for f32 {
        fn from_sum(sum: f32) -> Self {
            sum
        }
    }
    impl Sample for u16 {
        fn from_sum(sum: f32) -> Self {
            sum.round_ties_even() as u16
        }
    }
}
use sealed::Sample;

fn support(i: usize, size: usize, r: usize) -> Range<usize> {
    r.saturating_sub(i)..(2 * r + 1).min((size - i).saturating_add(r))
}

// CPU numerics: the M1 reference rounds products in complete groups of
// four, starting at the first valid tap. Additions stay in tap order.
#[inline]
fn mixed<T: Sample>(input: &[T], taps: &[f32]) -> T {
    let split = taps.len() / 4 * 4;
    let mut acc = 0.;
    for (&x, &t) in input[..split].iter().zip(taps) {
        acc += x.into() * t;
    }
    for (&x, &t) in input[split..].iter().zip(&taps[split..]) {
        acc = x.into().mul_add(t, acc);
    }
    T::from_sum(acc)
}

const BLOCK: usize = 128;
#[inline]
fn add<T: Sample>(acc: &mut [f32], input: &[T], tap: f32, fused: bool) {
    if fused {
        for (sum, &v) in acc.iter_mut().zip(input) {
            *sum = v.into().mul_add(tap, *sum)
        }
    } else {
        for (sum, &v) in acc.iter_mut().zip(input) {
            *sum += v.into() * tap
        }
    }
}

// One contiguous run per contributing tap. Bound the partial sums even
// for very wide rows and convert to the destination type just once.
#[inline]
fn blocks<'a, T: Sample + 'a>(
    out: &mut [T],
    taps: &[f32],
    split: usize,
    source: impl Fn(usize) -> &'a [T],
) {
    for (i, dst) in out.chunks_mut(BLOCK).enumerate() {
        let mut sums = [0.; BLOCK];
        let start = i * BLOCK;
        for (k, &t) in taps.iter().enumerate() {
            let row = &source(k)[start..start + dst.len()];
            add(&mut sums[..dst.len()], row, t, k >= split);
        }
        for (d, v) in dst.iter_mut().zip(&sums) {
            *d = T::from_sum(*v)
        }
    }
}

/// Write one full XY plane from the exact interval returned by axis_input_range.
/// Uses finite taps and assumes finite Float32 samples with representable partials.
pub fn convolve_axis_plane_into<T: Sample>(
    [d, h, w]: [usize; 3],
    z: usize,
    planes: &[&[T]],
    axis: Axis,
    taps: &[f32],
    dst: &mut [T],
) -> Result<(), ConvolutionError> {
    let need = axis_input_range(d, z, axis, taps.len())?;
    if dst.is_empty() || h.checked_mul(w) != Some(dst.len()) {
        return Err(ConvolutionError::Shape);
    }
    if planes.len() != need.len() || planes.iter().any(|p| p.len() != dst.len()) {
        return Err(ConvolutionError::Window);
    }
    if taps.iter().any(|v| !v.is_finite()) {
        return Err(ConvolutionError::Kernel);
    }
    let r = taps.len() / 2;
    match axis {
        Axis::Z => blocks(dst, &taps[support(z, d, r)], 0, |k| planes[k]),
        Axis::Y if w > 1 => {
            for (y, out) in dst.chunks_exact_mut(w).enumerate() {
                let first = y.saturating_sub(r);
                blocks(out, &taps[support(y, h, r)], 0, |k| {
                    &planes[0][(first + k) * w..]
                });
            }
        }
        Axis::X | Axis::Y => {
            let len = if axis == Axis::X { w } else { h };
            for (src, out) in planes[0].chunks_exact(len).zip(dst.chunks_exact_mut(len)) {
                let lo = r.min(len);
                let hi = len.saturating_sub(r).max(lo);
                let edge = |i: usize| mixed(&src[i.saturating_sub(r)..], &taps[support(i, len, r)]);
                for (i, v) in out[..lo].iter_mut().enumerate() {
                    *v = edge(i)
                }
                blocks(&mut out[lo..hi], taps, taps.len() / 4 * 4, |k| &src[k..]);
                for (i, v) in out[hi..].iter_mut().enumerate() {
                    *v = edge(hi + i)
                }
            }
        }
    }
    Ok(())
}
