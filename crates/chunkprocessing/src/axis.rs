//! Single-axis cross-correlation with the fused arithmetic in spec/numerics.md.
use crate::ConvolutionError;
use std::ops::Range;

/// Largest addressable odd Float32 slice on this target.
pub const MAX_AXIS_TAPS: usize = isize::MAX as usize / size_of::<f32>();
/// Spatial coordinate for a one-dimensional pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// Contiguous column coordinate.
    X,
    /// Row coordinate.
    Y,
    /// Plane coordinate.
    Z,
}

/// Applies only at the two physical ends of each in-plane axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneBoundary {
    /// Treat exterior samples as zero.
    Zero,
    /// Clamp each in-plane coordinate to the closest edge.
    Replicate,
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

pub trait Sample: Copy {
    fn sample(self) -> f32;
    fn from_sum(sum: f32) -> Self;
}
pub trait Integer: Sample {}
impl Sample for f32 {
    fn sample(self) -> f32 {
        self
    }
    fn from_sum(sum: f32) -> Self {
        sum
    }
}
macro_rules! integer {
    ($t:ty) => {
        impl Integer for $t {}
        impl Sample for $t {
            #[inline]
            fn sample(self) -> f32 {
                self as f32
            }
            #[inline]
            fn from_sum(sum: f32) -> Self {
                // Saturating cast maps NaN to zero. Never widen the accumulator.
                sum.round_ties_even() as Self
            }
        }
    };
}
integer!(u8);
integer!(i8);
integer!(u16);
integer!(i16);
integer!(i32);

fn support(i: usize, size: usize, r: usize) -> Range<usize> {
    r.saturating_sub(i)..(2 * r + 1).min((size - i).saturating_add(r))
}

// CPU numerics: use the same fused tap order at physical edges and in full blocks.
#[inline]
fn clipped_sum<T: Sample>(input: &[T], taps: &[f32]) -> f32 {
    let mut acc = 0.;
    for (&x, &t) in input.iter().zip(taps) {
        acc = x.sample().mul_add(t, acc);
    }
    acc
}

const BLOCK: usize = 128;
#[inline]
pub(crate) fn add_fused<T: Sample>(acc: &mut [f32], input: &[T], tap: f32) {
    for (sum, &v) in acc.iter_mut().zip(input) {
        *sum = v.sample().mul_add(tap, *sum)
    }
}

// One contiguous run per contributing tap. Bound the partial sums even
// for very wide rows and convert to the destination type just once.
#[inline]
fn blocks<'a, T: Sample + 'a>(out: &mut [T], taps: &[f32], source: impl Fn(usize) -> &'a [T]) {
    for (i, dst) in out.chunks_mut(BLOCK).enumerate() {
        let mut sums = [0.; BLOCK];
        let start = i * BLOCK;
        for (k, &t) in taps.iter().enumerate() {
            let row = &source(k)[start..start + dst.len()];
            add_fused(&mut sums[..dst.len()], row, t);
        }
        for (d, v) in dst.iter_mut().zip(&sums) {
            *d = T::from_sum(*v)
        }
    }
}

/// Write one full XY plane from the exact interval returned by axis_input_range.
/// Uses finite taps and assumes finite Float32 samples with representable partials.
pub fn convolve_axis_plane_into<T: Sample>(
    shape: [usize; 3],
    z: usize,
    planes: &[impl AsRef<[T]>],
    axis: Axis,
    taps: &[f32],
    dst: &mut [T],
) -> Result<(), ConvolutionError> {
    convolve::<T, false>(shape, z, planes, axis, taps, dst)
}

/// Float32 in-plane pass. The source covers the complete physical XY plane.
pub fn convolve_xy_plane_into(
    [h, w]: [usize; 2],
    src: &[f32],
    axis: Axis,
    taps: &[f32],
    boundary: PlaneBoundary,
    dst: &mut [f32],
) -> Result<(), ConvolutionError> {
    if axis == Axis::Z {
        return Err(ConvolutionError::Shape);
    }
    match boundary {
        PlaneBoundary::Zero => convolve::<_, false>([1, h, w], 0, &[src], axis, taps, dst),
        PlaneBoundary::Replicate => convolve::<_, true>([1, h, w], 0, &[src], axis, taps, dst),
    }
}

fn convolve<T: Sample, const REPLICATE: bool>(
    [d, h, w]: [usize; 3],
    z: usize,
    planes: &[impl AsRef<[T]>],
    axis: Axis,
    taps: &[f32],
    dst: &mut [T],
) -> Result<(), ConvolutionError> {
    let need = axis_input_range(d, z, axis, taps.len())?;
    if dst.is_empty() || h.checked_mul(w) != Some(dst.len()) {
        return Err(ConvolutionError::Shape);
    }
    if planes.len() != need.len() || planes.iter().any(|p| p.as_ref().len() != dst.len()) {
        return Err(ConvolutionError::Window);
    }
    if taps.iter().any(|v| !v.is_finite()) {
        return Err(ConvolutionError::Kernel);
    }
    let r = taps.len() / 2;
    match axis {
        Axis::Z => blocks(dst, &taps[support(z, d, r)], |k| planes[k].as_ref()),
        Axis::Y if w > 1 => {
            for (y, out) in dst.chunks_exact_mut(w).enumerate() {
                if REPLICATE && (y < r || h - y <= r) {
                    blocks(out, taps, |k| {
                        let j = (y + k).saturating_sub(r).min(h - 1);
                        &planes[0].as_ref()[j * w..]
                    });
                    continue;
                }
                let first = y.saturating_sub(r);
                blocks(out, &taps[support(y, h, r)], |k| {
                    &planes[0].as_ref()[(first + k) * w..]
                });
            }
        }
        Axis::X | Axis::Y => {
            let len = if axis == Axis::X { w } else { h };
            for (src, out) in planes[0]
                .as_ref()
                .chunks_exact(len)
                .zip(dst.chunks_exact_mut(len))
            {
                let lo = r.min(len);
                let hi = len.saturating_sub(r).max(lo);
                let edge = |i: usize| {
                    if REPLICATE {
                        let mut sum = 0.;
                        for (k, &t) in taps.iter().enumerate() {
                            let j = (i + k).saturating_sub(r).min(len - 1);
                            sum = src[j].sample().mul_add(t, sum);
                        }
                        return T::from_sum(sum);
                    }
                    T::from_sum(clipped_sum(
                        &src[i.saturating_sub(r)..],
                        &taps[support(i, len, r)],
                    ))
                };
                for (i, v) in out[..lo].iter_mut().enumerate() {
                    *v = edge(i)
                }
                blocks(&mut out[lo..hi], taps, |k| &src[k..]);
                for (i, v) in out[hi..].iter_mut().enumerate() {
                    *v = edge(hi + i)
                }
            }
        }
    }
    Ok(())
}
