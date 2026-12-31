//! Color operations. The RGB kernels use interleaved R, G, B bytes or
//! three separate channels in the same order.
use crate::types::check_lengths;
use crate::{region::Result, ImageError};

/// Split interleaved RGB bytes into three independent channel slices.
///
/// # Arguments
///
/// * `src` — Interleaved RGB bytes, three per pixel.
/// * `[r, g, b]` — Separate red, green and blue channels of equal length.
pub fn split_rgb_into(src: &[u8], [r, g, b]: [&mut [u8]; 3]) -> Result<()> {
    let (pixels, tail) = src.as_chunks::<3>();
    if !tail.is_empty() {
        return Err(ImageError::Buffer);
    }
    check_lengths(pixels.len(), [r.len(), g.len(), b.len()])?;
    for (i, &pixel) in pixels.iter().enumerate() {
        [r[i], g[i], b[i]] = pixel;
    }
    Ok(())
}
/// Combine separate red, green and blue channels into one RGB image.
///
/// Each output pixel stores its red, green and blue values in that order.
///
/// # Arguments
///
/// * `[r, g, b]` — Separate red, green and blue channels of equal length.
/// * `dst` — Space for three interleaved bytes per input pixel.
pub fn join_rgb_into([r, g, b]: [&[u8]; 3], dst: &mut [u8]) -> Result<()> {
    let (pixels, tail) = dst.as_chunks_mut::<3>();
    if !tail.is_empty() {
        return Err(ImageError::Buffer);
    }
    check_lengths(pixels.len(), [r.len(), g.len(), b.len()])?;
    for (i, pixel) in pixels.iter_mut().enumerate() {
        *pixel = [r[i], g[i], b[i]];
    }
    Ok(())
}
/// Split RGB bytes into floating channels scaled to the requested interval.
///
/// # Arguments
///
/// * `src` — Interleaved RGB bytes, three per pixel.
/// * `[low, high]` — Increasing endpoints for byte values 0 and 255. Both must fit finite
///   Float32.
/// * `[r, g, b]` — Separate red, green and blue channels of equal length.
pub fn rgb_scale_into(src: &[u8], [low, high]: [f64; 2], [r, g, b]: [&mut [f32]; 3]) -> Result<()> {
    if low >= high || !(low as f32).is_finite() || !(high as f32).is_finite() {
        return Err(ImageError::Kernel);
    }
    let (pixels, tail) = src.as_chunks::<3>();
    if !tail.is_empty() {
        return Err(ImageError::Buffer);
    }
    check_lengths(pixels.len(), [r.len(), g.len(), b.len()])?;
    for (i, pixel) in pixels.iter().enumerate() {
        [r[i], g[i], b[i]] = pixel.map(|v| (low + f64::from(v) * (high - low) / 255.) as f32);
    }
    Ok(())
}

/// Adjust the colors of an RGB image by mapping each channel through a lookup table.
///
/// Each pixel's red value selects an entry in the red table. The green and
/// blue values select entries in their own tables in the same way. Pass
/// `[&curve; 3]` to apply one curve to all three channels without copying it.
///
/// # Arguments
///
/// * `src` — Interleaved RGB bytes, three per pixel.
/// * `[red, green, blue]` — Three borrowed tables, each with one entry per byte value.
/// * `dst` — Interleaved RGB bytes in the same order and length as `src`.
///
/// # Errors
///
/// Returns [`ImageError::Buffer`] before writing if the lengths differ or
/// either buffer contains an incomplete pixel.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::color::map_rgb_into;
///
/// let invert = std::array::from_fn(|i| 255 - i as u8);
/// let keep = std::array::from_fn(|i| i as u8);
/// let src = [10, 20, 30];
/// let mut dst = [0; 3];
/// map_rgb_into(&src, [&invert, &keep, &keep], &mut dst)?;
/// assert_eq!(dst, [245, 20, 30]); // true
/// map_rgb_into(&src, [&invert; 3], &mut dst)?;
/// assert_eq!(dst, [245, 235, 225]); // true
/// # Ok(())
/// # }
/// ```
pub fn map_rgb_into(src: &[u8], [red, green, blue]: [&[u8; 256]; 3], dst: &mut [u8]) -> Result<()> {
    let (pixels, tail) = src.as_chunks::<3>();
    if !tail.is_empty() || src.len() != dst.len() {
        return Err(ImageError::Buffer);
    }
    for (&[r, g, b], d) in pixels.iter().zip(dst.as_chunks_mut::<3>().0) {
        *d = [red[r as usize], green[g as usize], blue[b as usize]];
    }
    Ok(())
}
