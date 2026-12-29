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
/// Interleave equal-length red, green and blue slices into RGB triples.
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

/// Three 256-element tables, ordered R, G, B.
///
/// # Arguments
///
/// * `src` — Interleaved RGB bytes, three per pixel.
/// * `table` — Three 256-entry byte lookup tables in red, green, blue order.
/// * `out` — Writable result storage with one element per active input position.
pub fn map_rgb_into(src: &[u8], table: &[u8], out: &mut [u8]) -> Result<()> {
    if table.len() != 768 || !src.len().is_multiple_of(3) || src.len() != out.len() {
        return Err(ImageError::Buffer);
    }
    for (&[r, g, b], d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<3>().0)
    {
        *d = [
            table[r as usize],
            table[256 + g as usize],
            table[512 + b as usize],
        ];
    }
    Ok(())
}
