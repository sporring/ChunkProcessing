//! Single-axis convolution with the fused arithmetic in spec/numerics.md.
use super::{Accumulator, ConvolutionSample};
use crate::{Boundary, ImageError, PlaneWindow, Shape, View, ViewMut};
use std::ops::Range;

// Largest addressable Float32 slice on this target.
const MAX_AXIS_TAPS: usize = isize::MAX as usize / size_of::<f32>();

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

/// Return the input planes needed to compute one output plane with
/// [`convolve_axis_plane_into`].
///
/// The range uses global Z indices and excludes its upper endpoint. X and Y
/// passes need only plane `z`. A Z pass also needs up to `tap_count / 2`
/// planes on either side, clipped at the ends of the volume.
///
/// # Arguments
///
/// * `depth` — Total plane count in the logical volume.
/// * `z` — Global zero-based index of the output plane.
/// * `axis` — Spatial direction of the one-dimensional pass.
/// * `tap_count` — Positive odd number of coefficients.
///
/// # Errors
///
/// Returns [`ImageError::Bounds`] if `z >= depth` and [`ImageError::Kernel`]
/// if the tap count is even or too large for a Float32 slice on this target.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::convolution::{required_z_planes, Axis};
///
/// assert_eq!(required_z_planes(20, 10, Axis::X, 5)?, 10..11); // true
/// assert_eq!(required_z_planes(20, 10, Axis::Z, 5)?, 8..13); // true
/// assert_eq!(required_z_planes(20, 0, Axis::Z, 5)?, 0..3); // true
/// # Ok(())
/// # }
/// ```
pub fn required_z_planes(
    depth: usize,
    z: usize,
    axis: Axis,
    tap_count: usize,
) -> Result<Range<usize>, ImageError> {
    if z >= depth {
        return Err(ImageError::Bounds);
    }
    if tap_count.is_multiple_of(2) || tap_count > MAX_AXIS_TAPS {
        return Err(ImageError::Kernel);
    }
    let r = if axis == Axis::Z { tap_count / 2 } else { 0 };
    Ok(z.saturating_sub(r)..(z + 1).saturating_add(r).min(depth))
}

fn support(i: usize, size: usize, r: usize) -> Range<usize> {
    // Pair increasing source indices with decreasing kernel indices.
    let n = 2 * r + 1;
    let first = r.saturating_sub(i);
    let end = n.min((size - i).saturating_add(r));
    n - end..n - first
}

// CPU numerics: use the same fused tap order at physical edges and in full blocks.
#[inline]
fn clipped_sum<T: ConvolutionSample>(input: &[T], taps: &[T::Weight]) -> T {
    let mut acc = T::Sum::default();
    for (&x, &t) in input.iter().zip(taps.iter().rev()) {
        acc = acc.add(x, t);
    }
    acc.store()
}

#[inline]
pub(crate) fn add_fused<A: Accumulator, T: Copy + Into<f64>, W: Copy + Into<f64>>(
    acc: &mut [A],
    input: &[T],
    tap: W,
) {
    for (sum, &v) in acc.iter_mut().zip(input) {
        *sum = sum.add(v, tap);
    }
}

// One contiguous run per contributing tap. Bound the partial sums even
// for very wide rows and convert to the destination type just once.
#[inline]
pub(super) fn blocks<'a, T: ConvolutionSample + 'a>(
    out: &mut [T],
    taps: &[T::Weight],
    source: impl Fn(usize) -> &'a [T],
) {
    super::fma_run(
        super::float32::<T>(),
        #[inline(always)]
        || block_runs(out, taps, source),
    );
}

#[inline(always)]
fn block_runs<'a, T: ConvolutionSample + 'a>(
    out: &mut [T],
    taps: &[T::Weight],
    source: impl Fn(usize) -> &'a [T],
) {
    let block_size = T::Sum::LEN;
    for (i, dst) in out.chunks_mut(block_size).enumerate() {
        let mut storage = T::Sum::zeros();
        let sums = storage.as_mut();
        let start = i * block_size;
        for (k, &t) in taps.iter().rev().enumerate() {
            let row = &source(k)[start..start + dst.len()];
            add_fused(&mut sums[..dst.len()], row, t);
        }
        for (d, v) in dst.iter_mut().zip(sums.iter()) {
            *d = v.store()
        }
    }
}

/// Convolve along the selected axis to produce one full XY plane from a window covering the range
/// returned by [`required_z_planes`].
/// Uses finite taps and assumes finite floating samples with representable partials.
///
/// # Arguments
///
/// * `src` — Borrowed planes covering the clipped support at z.
/// * `z` — Global zero-based index of the output plane.
/// * `axis` — Spatial direction of the one-dimensional pass.
/// * `taps` — Odd-length kernel reversed about its middle entry for convolution.
/// * `dst` — Exclusive output for one full XY plane.
pub fn convolve_axis_plane_into<T: ConvolutionSample>(
    src: PlaneWindow<'_, T, impl AsRef<[T]>>,
    z: usize,
    axis: Axis,
    taps: &[T::Weight],
    dst: &mut [T],
) -> Result<(), ImageError> {
    convolve::<T, false>(src, z, axis, taps, dst)
}

/// Convolve a single Float32 plane along X or Y without reading adjacent Z planes. The source
/// covers the complete physical XY plane.
///
/// # Arguments
///
/// * `src` — Contiguous YX input plane at the origin.
/// * `axis` — Spatial direction of the one-dimensional pass.
/// * `taps` — Odd-length kernel reversed about its middle entry for convolution.
/// * `boundary` — Exterior rule along the selected axis, including a finite constant.
/// * `dst` — Contiguous output at the origin with the same shape as `src`.
// CPU tuning: let callers reuse the checks from constructing both views.
#[inline]
pub fn convolve_xy_plane_into(
    src: View<f32, 2>,
    axis: Axis,
    taps: &[f32],
    boundary: Boundary,
    dst: ViewMut<f32, 2>,
) -> Result<(), ImageError> {
    if axis == Axis::Z {
        return Err(ImageError::Axis);
    }
    let shape = src.shape();
    let [h, w] = shape.extents();
    let table = [src.into_packed()?];
    let dst = dst.packed_for(shape)?;
    let domain = Shape::new([1, h, w])?;
    let input = PlaneWindow::new(domain, 0, &table)?;
    match boundary {
        Boundary::Nearest => convolve::<_, true>(input, 0, axis, taps, dst),
        Boundary::Constant(0.) => convolve::<_, false>(input, 0, axis, taps, dst),
        _ => super::Kernel::axis(axis, taps)?
            .boundary(boundary)
            .convolve(View::new(table[0], domain)?, ViewMut::new(dst, domain)?),
    }
}

#[inline]
// CPU tuning: specialize short X passes to keep partial sums in registers on M1.
fn interior<T: ConvolutionSample, const N: usize>(src: &[T], taps: &[T::Weight], dst: &mut [T]) {
    let taps: &[T::Weight; N] = taps.try_into().unwrap();
    for (d, w) in dst.iter_mut().zip(src.windows(N)) {
        let mut sum = T::Sum::default();
        for i in 0..N {
            sum = sum.add(w[i], taps[N - 1 - i]);
        }
        *d = sum.store();
    }
}

// CPU tuning: the Intel Mac repeat covered 512 and 1024 columns. Both
// AMD hosts favoured the ordinary loop. The trial forces the width policy
// only, never the hardware check or numerical eligibility.
#[cfg(any(test, all(target_arch = "x86_64", feature = "cpu-dispatch")))]
#[inline(always)]
fn group_five<T: ConvolutionSample>(
    width: usize,
    taps: usize,
    fma_x: bool,
    wide_rows: bool,
    force_trial: bool,
) -> bool {
    (force_trial || (wide_rows && width >= 512))
        && fma_x
        && taps == 5
        && !T::IS_INTEGER
        && T::EXACT_IN_F32
}

// CPU tuning: LLVM otherwise varied between two and four independent
// AVX vectors when unrelated kernels were compiled into the executable.
#[cfg(any(test, all(target_arch = "x86_64", feature = "cpu-dispatch")))]
#[inline(always)]
fn five_tap_groups<T: ConvolutionSample>(src: &[T], taps: &[T::Weight], dst: &mut [T]) {
    let weights: [_; 5] = taps.try_into().unwrap();
    let (groups, tail) = dst.as_chunks_mut::<32>();
    let done = groups.len() * 32;
    for (i, out) in groups.iter_mut().enumerate() {
        let window = &src[i * 32..i * 32 + 36];
        let mut sums = [T::Sum::default(); 32];
        // CPU numerics: only interleave pixels, never reassociate a sum.
        for (k, &tap) in weights.iter().rev().enumerate() {
            add_fused(&mut sums, &window[k..], tap);
        }
        for (d, sum) in out.iter_mut().zip(sums) {
            *d = sum.store();
        }
    }
    interior::<T, 5>(&src[done..], taps, tail);
}

fn convolve<T: ConvolutionSample, const REPLICATE: bool>(
    src: PlaneWindow<'_, T, impl AsRef<[T]>>,
    z: usize,
    axis: Axis,
    taps: &[T::Weight],
    dst: &mut [T],
) -> Result<(), ImageError> {
    let [d, h, w] = src.plane_extents();
    let need = required_z_planes(d, z, axis, taps.len())?;
    if dst.len() != h * w {
        return Err(ImageError::Buffer);
    }
    let planes = src.require(need)?;
    if taps.iter().any(|&v| !v.into().is_finite()) {
        return Err(ImageError::Kernel);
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
            let input = planes[0].as_ref();
            // CPU tuning: select once per validated Float32 X plane. Keep
            // integer, Float64, other axes and longer kernels on the baseline.
            #[cfg(all(
                target_arch = "x86_64",
                feature = "cpu-dispatch",
                not(target_feature = "fma")
            ))]
            if axis == Axis::X && !T::IS_INTEGER && T::EXACT_IN_F32 && matches!(taps.len(), 3 | 5) {
                chunkprocessing_cpu::with_fma(
                    #[inline(always)]
                    |fma| rows::<T, REPLICATE>(input, len, taps, dst, fma),
                );
                return Ok(());
            }
            let fma_x = cfg!(target_feature = "fma") && axis == Axis::X;
            rows::<T, REPLICATE>(input, len, taps, dst, fma_x);
        }
    }
    Ok(())
}

// CPU tuning: inline the same loop in both target contexts. Keep the
// numerical operations in one place, including the two physical edges.
#[inline(always)]
fn rows<T: ConvolutionSample, const REPLICATE: bool>(
    input: &[T],
    len: usize,
    taps: &[T::Weight],
    dst: &mut [T],
    _fma: bool,
) {
    let r = taps.len() / 2;
    #[cfg(all(target_arch = "x86_64", feature = "cpu-dispatch"))]
    let grouped = group_five::<T>(
        len,
        taps.len(),
        _fma,
        cfg!(all(feature = "x86-image-defaults", target_os = "macos")),
        cfg!(feature = "x86-axis-trial"),
    );
    for (src, out) in input.chunks_exact(len).zip(dst.chunks_exact_mut(len)) {
        let lo = r.min(len);
        let hi = len.saturating_sub(r).max(lo);
        let edge = |i: usize| {
            if REPLICATE {
                let mut sum = T::Sum::default();
                for (k, &t) in taps.iter().rev().enumerate() {
                    let j = (i + k).saturating_sub(r).min(len - 1);
                    sum = sum.add(src[j], t);
                }
                return sum.store();
            }
            clipped_sum(&src[i.saturating_sub(r)..], &taps[support(i, len, r)])
        };
        for (i, v) in out[..lo].iter_mut().enumerate() {
            *v = edge(i)
        }
        match taps.len() {
            3 => interior::<T, 3>(src, taps, &mut out[lo..hi]),
            #[cfg(all(target_arch = "x86_64", feature = "cpu-dispatch"))]
            5 if grouped => five_tap_groups(src, taps, &mut out[lo..hi]),
            5 => interior::<T, 5>(src, taps, &mut out[lo..hi]),
            _ => block_runs(&mut out[lo..hi], taps, |k| &src[k..]),
        }
        for (i, v) in out[hi..].iter_mut().enumerate() {
            *v = edge(hi + i)
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/axis.rs"]
mod tests;
