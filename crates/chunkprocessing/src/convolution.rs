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
                        crate::axis::add_fused(d, s, weight);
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
        crate::axis::add_fused(&mut out[dst_x..dst_x + count], src, weight);
    }
}

fn accumulate_fixed<const N: usize>(out: &mut [f32], row: &[f32], taps: &[f32]) {
    let taps: &[f32; N] = taps.try_into().unwrap();
    let r = N / 2;
    // CPU numerics (docs/CPU.md): vectorize across independent outputs.
    // Preserve ZYX order and one fused rounding per tap, including both edges.
    for (dst, w) in out[r..].iter_mut().zip(row.windows(N)) {
        let mut sum = *dst;
        for i in 0..N {
            sum = w[i].mul_add(taps[i], sum);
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
                a = head[x + i - r].mul_add(taps[i], a);
            }
            if i <= r + x {
                b = tail[r - x + i].mul_add(taps[i], b);
            }
        }
        out[x] = a;
        out[right] = b;
    }
}

/// Invalid convolution support, shape or plane coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvolutionError {
    /// Image dimensions, sample counts or output coordinates are invalid.
    Shape,
    /// The kernel or numerical parameters are invalid.
    Kernel,
    /// The supplied planes do not form the required neighborhood.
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
    planes: &[impl AsRef<[f32]>],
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
    planes: &[impl AsRef<[T]>],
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
    if planes.len() != end - first || planes.iter().any(|p| p.as_ref().len() != len) {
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
    convolve_integer_plane_into(shape, z, planes, kernel_shape, weights, dst)
}

/// Fixed cross-correlation with typed samples, Float32 partials and one
/// saturating nearest-even store. See spec/numerics.md for contraction.
pub fn convolve_integer_plane_into<T: crate::axis::Integer>(
    shape: [usize; 3],
    z: usize,
    planes: &[impl AsRef<[T]>],
    kernel_shape: [usize; 3],
    weights: &[f32],
    dst: &mut [T],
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
                    let input = &plane.as_ref()[sy * w..(sy + 1) * w];
                    let start = base + ky * kw;
                    let taps = &weights[start..start + kw];
                    let acc = &mut sums[..out.len()];
                    // CPU numerics: fuse every integer tap, including clipped rows.
                    for (kx, &tap) in taps.iter().enumerate() {
                        let shifted = x + kx;
                        let lo = (kw / 2).saturating_sub(shifted);
                        let src = shifted.saturating_sub(kw / 2);
                        let n = acc.len().saturating_sub(lo).min(w.saturating_sub(src));
                        if n != 0 {
                            crate::axis::add_fused(&mut acc[lo..lo + n], &input[src..src + n], tap);
                        }
                    }
                }
            }
            for (to, &sum) in out.iter_mut().zip(&sums) {
                *to = T::from_sum(sum);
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
    planes: &[impl AsRef<[f32]>],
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
                let row = &plane.as_ref()[sy * width..(sy + 1) * width];
                let start = base + ky * kw;
                accumulate_full_row(out, row, &weights[start..start + kw]);
            }
        }
    }
}

// CPU tuning: three adjacent taps share the same contiguous input row.
// Cover each clipped endpoint once and vectorize across interior outputs.
#[inline]
fn wide_three<T: crate::Scalar, K: Copy + Into<f64>>(
    sums: &mut [f64],
    row: &[T],
    taps: &[K],
    missing: usize,
) {
    let (a, b, c) = (taps[0].into(), taps[1].into(), taps[2].into());
    if missing == 1 {
        sums[0] = row[1].into().mul_add(c, row[0].into().mul_add(b, sums[0]));
    }
    for (s, w) in sums[missing..].iter_mut().zip(row.windows(3)) {
        *s = w[2]
            .into()
            .mul_add(c, w[1].into().mul_add(b, w[0].into().mul_add(a, *s)));
    }
    if row.len() == sums.len() + 1 - missing {
        let j = row.len() - 2;
        let s = sums.last_mut().unwrap();
        *s = row[j + 1].into().mul_add(b, row[j].into().mul_add(a, *s));
    }
}

/// ZYX correlation with fused binary64 accumulation and a single rounded store.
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
            let left = start.saturating_sub(radius[2]);
            let right = (start + out.len() as u64)
                .saturating_add(radius[2])
                .min(shape[2]);
            let missing = radius[2].saturating_sub(start) as usize;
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
                    // CPU tuning: reuse each contiguous source run across X taps.
                    // CPU numerics: ascending source runs preserve tap order at seams.
                    let mut pos = left;
                    while pos < right {
                        let row = src.span([sz, sy, pos]);
                        let n = row.len().min((right - pos) as usize);
                        if taps.len() == 3 && pos == left && n >= 3 && n as u64 == right - left {
                            wide_three(&mut sums[..out.len()], &row[..n], taps, missing);
                            break;
                        }
                        let offset = missing + (pos - left) as usize;
                        // Tap t and output j address source position t+j
                        // in the unclipped support of this output block.
                        let first = offset.saturating_sub(out.len() - 1);
                        let end = taps.len().min(offset + n);
                        for (t, &tap) in taps.iter().enumerate().take(end).skip(first) {
                            let lo = offset.saturating_sub(t);
                            let hi = out.len().min(offset + n - t);
                            let from = t.saturating_sub(offset);
                            let weight = tap.into();
                            for (a, &v) in sums[lo..hi].iter_mut().zip(&row[from..]) {
                                *a = v.into().mul_add(weight, *a);
                            }
                        }
                        pos += n as u64;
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
