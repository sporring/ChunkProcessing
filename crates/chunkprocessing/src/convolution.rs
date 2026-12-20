//! StackProcessing's fixed-kernel convention, with zero exterior.
use crate::{Boundary, ImageError, ImageView, ImageViewMut, Window};

/// Accumulate Float32 weights in ZYX sampling order over the destination box.
/// The caller supplies finite input and non-overflowing sums.
pub fn convolve_into(
    src: Window<f32, 3>,
    kernel: ImageView<f32, 3>,
    mut dst: ImageViewMut<f32, 3>,
) -> Result<(), ImageError> {
    let k = kernel.region().shape().extents();
    if k.iter().any(|d| d % 2 == 0)
        || kernel
            .region()
            .rows()
            .any(|p| kernel.row(p).iter().any(|v| !v.is_finite()))
    {
        return Err(ImageError::Kernel);
    }
    let radius = k.map(|d| d / 2);
    let shape = src.shape().extents();
    let output = dst.region();
    let need = src.require(output, radius)?;
    // Reuse the plane kernel when every required XY plane is contiguous.
    // Larger supports and partial rows use the unrestricted span loop below.
    const INLINE_PLANES: usize = 11;
    if k[0] <= INLINE_PLANES as u64 && output.shape().extents()[1..] == shape[1..] {
        let plane = |z| src.view_at([z, 0, 0]).plane(z, shape);
        if let (Some(taps), Some(out)) = (kernel.dense_data(), dst.dense_data_mut()) {
            if (need.start[0]..need.end[0]).all(|z| plane(z).is_some()) {
                let [_, h, w] = shape.map(|n| n as usize);
                let r = radius[0];
                let mut table = [&[][..]; INLINE_PLANES];
                for (z, target) in (output.start[0]..output.end[0]).zip(out.chunks_exact_mut(h * w))
                {
                    let first = z.saturating_sub(r);
                    let end = (z + 1).saturating_add(r).min(shape[0]);
                    let planes = &mut table[..(end - first) as usize];
                    for (p, i) in planes.iter_mut().zip(first..end) {
                        *p = plane(i).unwrap()
                    }
                    accumulate_plane(
                        h,
                        w,
                        r.saturating_sub(z) as usize,
                        planes,
                        k.map(|n| n as usize),
                        taps,
                        target,
                    );
                }
                return Ok(());
            }
        }
    }
    let ko = kernel.region().origin();
    for [z, y, x] in dst.region().rows() {
        let out = dst.row_mut([z, y, x]);
        out.fill(0.);
        for iz in 0..k[0] {
            let Some(sz) = Boundary::Zero.map(z as i128 + iz as i128 - radius[0] as i128, shape[0])
            else {
                continue;
            };
            for iy in 0..k[1] {
                let Some(sy) =
                    Boundary::Zero.map(y as i128 + iy as i128 - radius[1] as i128, shape[1])
                else {
                    continue;
                };
                let taps = kernel.row([ko[0] + iz, ko[1] + iy, ko[2]]);
                if x == 0 && out.len() as u64 == shape[2] {
                    let row = src.span([sz, sy, 0]);
                    if row.len() == out.len() {
                        accumulate_full_row(out, row, taps);
                        continue;
                    }
                }
                for (ix, &weight) in taps.iter().enumerate() {
                    src.visit_shifted([sz, sy, x], ix as i128 - radius[2] as i128, out, |s, d| {
                        for (to, &v) in d.iter_mut().zip(s) {
                            *to += v * weight
                        }
                    });
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn accumulate_full_row(out: &mut [f32], row: &[f32], taps: &[f32]) {
    // CPU tuning (docs/CPU.md): these X widths were measured on M1.
    // Check register pressure and short rows before expanding the set.
    // Other widths use the general shifted-row loop below.
    if row.len() >= taps.len() {
        match taps.len() {
            3 => return accumulate_fixed::<3>(out, row, taps),
            5 => return accumulate_fixed::<5>(out, row, taps),
            7 => return accumulate_fixed::<7>(out, row, taps),
            9 => return accumulate_fixed::<9>(out, row, taps),
            11 => return accumulate_fixed::<11>(out, row, taps),
            _ => {}
        }
    }
    let radius = taps.len() / 2;
    for (kx, &weight) in taps.iter().enumerate() {
        let count = row.len().saturating_sub(kx.abs_diff(radius));
        if count == 0 {
            continue;
        }
        let src_x = kx.saturating_sub(radius);
        let dst_x = radius.saturating_sub(kx);
        let src = &row[src_x..src_x + count];
        for (to, &from) in out[dst_x..dst_x + count].iter_mut().zip(src) {
            *to += from * weight;
        }
    }
}

fn accumulate_fixed<const N: usize>(out: &mut [f32], row: &[f32], taps: &[f32]) {
    let taps: &[f32; N] = taps.try_into().unwrap();
    let r = N / 2;
    // CPU numerics (docs/CPU.md): vectorize across independent outputs.
    // Preserve ZYX order and separate multiply/add rounding for each sum.
    for (dst, w) in out[r..].iter_mut().zip(row.windows(N)) {
        let mut sum = *dst;
        for i in 0..N {
            sum += w[i] * taps[i];
        }
        *dst = sum;
    }
    // Clip the two edges independently, visiting taps in increasing order
    // on both sides. The caller guarantees row.len() >= N.
    let head = &row[..N];
    let tail = &row[row.len() - N..];
    for x in 0..r {
        let right = row.len() - 1 - x;
        let mut a = out[x];
        let mut b = out[right];
        for i in 0..N {
            if x + i >= r {
                a += head[x + i - r] * taps[i];
            }
            if i <= r + x {
                b += tail[r - x + i] * taps[i];
            }
        }
        out[x] = a;
        out[right] = b;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvolutionError {
    Shape,
    Kernel,
    Window,
}

/// Compute one XY plane by cross-correlation with the supplied weights.
///
/// Shapes and flattened weights use ZYX order. Supply full, X-contiguous
/// planes in ascending Z, exactly covering z ± half the kernel depth clipped
/// to the volume. The caller supplies finite input and non-overflowing sums.
/// Validation precedes all writes. No allocation or halo assembly is needed.
pub fn convolve_f32_plane_into(
    [depth, height, width]: [usize; 3],
    z: usize,
    planes: &[&[f32]],
    kernel_shape: [usize; 3],
    weights: &[f32],
    dst: &mut [f32],
) -> Result<(), ConvolutionError> {
    let first_tap = validate_plane(
        [depth, height, width],
        z,
        planes,
        kernel_shape,
        weights,
        dst,
    )?;
    accumulate_plane(height, width, first_tap, planes, kernel_shape, weights, dst);
    Ok(())
}

fn validate_plane<T>(
    [depth, height, width]: [usize; 3],
    z: usize,
    planes: &[&[T]],
    kernel_shape: [usize; 3],
    weights: &[f32],
    dst: &[T],
) -> Result<usize, ConvolutionError> {
    let len = height.checked_mul(width).ok_or(ConvolutionError::Shape)?;
    if z >= depth || len == 0 || dst.len() != len {
        return Err(ConvolutionError::Shape);
    }
    if kernel_shape.iter().any(|d| d % 2 == 0)
        || kernel_shape
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            != Some(weights.len())
        || weights.iter().any(|w| !w.is_finite())
    {
        return Err(ConvolutionError::Kernel);
    }
    let kd = kernel_shape[0];
    let first = z.saturating_sub(kd / 2);
    let end = (z + 1).saturating_add(kd / 2).min(depth);
    if planes.len() != end - first || planes.iter().any(|p| p.len() != len) {
        return Err(ConvolutionError::Window);
    }

    Ok((kd / 2).saturating_sub(z))
}

/// Fixed UInt16 cross-correlation with the same window as the Float32 path.
/// Widen only active samples and narrow once after the last contributing tap.
pub fn convolve_u16_plane_into(
    shape: [usize; 3],
    z: usize,
    planes: &[&[u16]],
    kernel_shape: [usize; 3],
    weights: &[f32],
    dst: &mut [u16],
) -> Result<(), ConvolutionError> {
    let first = validate_plane(shape, z, planes, kernel_shape, weights, dst)?;
    let [_, h, w] = shape;
    let [_, kh, kw] = kernel_shape;
    // CPU tuning (docs/CPU.md): bound partial sums independently of row length.
    const BLOCK: usize = 128;
    for (y, row) in dst.chunks_exact_mut(w).enumerate() {
        for (block, out) in row.chunks_mut(BLOCK).enumerate() {
            let x = block * BLOCK;
            let mut sums = [0.0f32; BLOCK];
            for (i, plane) in planes.iter().enumerate() {
                let base = (first + i) * kh * kw;
                for ky in 0..kh {
                    let Some(sy) = (y + ky).checked_sub(kh / 2).filter(|&v| v < h) else {
                        continue;
                    };
                    let input = &plane[sy * w..(sy + 1) * w];
                    let start = base + ky * kw;
                    for (kx, &tap) in weights[start..start + kw].iter().enumerate() {
                        let shifted = x + kx;
                        let lo = (kw / 2).saturating_sub(shifted);
                        let src = shifted.saturating_sub(kw / 2);
                        let n = out.len().saturating_sub(lo).min(w.saturating_sub(src));
                        if n == 0 {
                            continue;
                        }
                        // CPU numerics (docs/CPU.md): the reference UInt16 build
                        // contracts each tap. Separate rounding changes exact ties.
                        for (sum, &sample) in sums[lo..lo + n].iter_mut().zip(&input[src..src + n])
                        {
                            *sum = f32::from(sample).mul_add(tap, *sum);
                        }
                    }
                }
            }
            for (to, &sum) in out.iter_mut().zip(&sums) {
                // Rust's float-to-integer cast saturates and maps NaN to zero.
                *to = sum.round_ties_even() as u16;
            }
        }
    }
    Ok(())
}

// Clip each shifted row once so the inner loop has contiguous operands.
fn accumulate_plane(
    height: usize,
    width: usize,
    first_tap: usize,
    planes: &[&[f32]],
    [_, kh, kw]: [usize; 3],
    weights: &[f32],
    dst: &mut [f32],
) {
    for (y, out) in dst.chunks_exact_mut(width).enumerate() {
        out.fill(0.);
        for (i, plane) in planes.iter().enumerate() {
            let base = (first_tap + i) * kh * kw;
            for ky in 0..kh {
                let Some(sy) = y
                    .checked_add_signed(ky as isize - (kh / 2) as isize)
                    .filter(|&v| v < height)
                else {
                    continue;
                };
                let row = &plane[sy * width..(sy + 1) * width];
                let start = base + ky * kw;
                accumulate_full_row(out, row, &weights[start..start + kw]);
            }
        }
    }
}

/// ZYX correlation with binary64 accumulation and a single rounded store.
/// A fixed row block keeps partial sums independent of image and kernel size.
pub fn correlate_wide_into<T: crate::Scalar, K: Copy + Into<f64>>(
    src: Window<T, 3>,
    kernel: ImageView<K, 3>,
    mut dst: ImageViewMut<T, 3>,
) -> Result<(), ImageError> {
    let k = kernel.region().shape().extents();
    if k.iter().any(|d| d % 2 == 0)
        || kernel
            .region()
            .rows()
            .any(|p| kernel.row(p).iter().any(|&v| !v.into().is_finite()))
    {
        return Err(ImageError::Kernel);
    }
    let radius = k.map(|d| d / 2);
    src.require(dst.region(), radius)?;
    let shape = src.shape().extents();
    let ko = kernel.region().origin();
    const BLOCK: usize = 64;
    for [z, y, x] in dst.region().rows() {
        for (i, out) in dst.row_mut([z, y, x]).chunks_mut(BLOCK).enumerate() {
            let mut sums = [0f64; BLOCK];
            let start = x + (i * BLOCK) as u64;
            for iz in 0..k[0] {
                let Some(sz) =
                    Boundary::Zero.map(z as i128 + iz as i128 - radius[0] as i128, shape[0])
                else {
                    continue;
                };
                for iy in 0..k[1] {
                    let Some(sy) =
                        Boundary::Zero.map(y as i128 + iy as i128 - radius[1] as i128, shape[1])
                    else {
                        continue;
                    };
                    let taps = kernel.row([ko[0] + iz, ko[1] + iy, ko[2]]);
                    for (ix, &tap) in taps.iter().enumerate() {
                        let weight = tap.into();
                        src.visit_shifted(
                            [sz, sy, start],
                            ix as i128 - radius[2] as i128,
                            &mut sums[..out.len()],
                            |s, d| {
                                for (a, &v) in d.iter_mut().zip(s) {
                                    *a += v.into() * weight;
                                }
                            },
                        );
                    }
                }
            }
            for (dst, sum) in out.iter_mut().zip(sums) {
                *dst = T::nearest(sum);
            }
        }
    }
    Ok(())
}
