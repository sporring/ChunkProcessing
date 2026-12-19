//! StackProcessing's fixed-kernel convention, with zero exterior.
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
    let [kd, kh, kw] = kernel_shape;
    let first = z.saturating_sub(kd / 2);
    let end = (z + 1).saturating_add(kd / 2).min(depth);
    if planes.len() != end - first || planes.iter().any(|p| p.len() != len) {
        return Err(ConvolutionError::Window);
    }

    // Clip each shifted row once so the inner loop has contiguous operands.
    let first_tap = (kd / 2).saturating_sub(z);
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
                for (kx, &weight) in weights[start..start + kw].iter().enumerate() {
                    let count = width.saturating_sub(kx.abs_diff(kw / 2));
                    if count == 0 {
                        continue;
                    }
                    let src_x = kx.saturating_sub(kw / 2);
                    let dst_x = (kw / 2).saturating_sub(kx);
                    let src = &row[src_x..src_x + count];
                    for (to, &from) in out[dst_x..dst_x + count].iter_mut().zip(src) {
                        *to += from * weight;
                    }
                }
            }
        }
    }
    Ok(())
}
