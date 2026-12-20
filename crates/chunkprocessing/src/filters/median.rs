//! Zero-exterior cubic median. Only the caller's selection buffer is reordered.
use crate::{region::Result, ImageError, ImageViewMut, Window};

/// A zero default and an in-place order statistic for a nonempty odd cube.
/// Floating-point samples use total order, including signed zeros and NaNs.
pub trait MedianSample: Copy + Default {
    fn select_middle(cube: &mut [Self]) -> Self;
}

macro_rules! integer_samples {
    ($($t:ty),*) => {$(
        impl MedianSample for $t {
            fn select_middle(cube: &mut [Self]) -> Self {
                *cube.select_nth_unstable(cube.len()/2).1
            }
        }
    )*};
}
integer_samples!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);

impl MedianSample for f32 {
    fn select_middle(cube: &mut [Self]) -> Self {
        *cube
            .select_nth_unstable_by(cube.len() / 2, Self::total_cmp)
            .1
    }
}
impl MedianSample for f64 {
    fn select_middle(cube: &mut [Self]) -> Self {
        *cube
            .select_nth_unstable_by(cube.len() / 2, Self::total_cmp)
            .1
    }
}

/// Required number of typed elements per active worker.
pub fn median_scratch_len(radius: usize) -> Result<usize> {
    radius
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_pow(3))
        .ok_or(ImageError::Overflow)
}

// CPU tuning: bounded metadata for the common radii 1–5. Larger or X-fragmented
// neighborhoods can always use the general gather below.
const MAX_ROWS: usize = 11 * 11;

/// Compute a 3D median for exactly the requested output box. Supply the
/// complete clipped halo and at least median_scratch_len(radius) elements.
pub fn median_into<T: MedianSample>(
    src: Window<T, 3>,
    radius: usize,
    mut dst: ImageViewMut<T, 3>,
    scratch: &mut [T],
) -> Result<()> {
    let n = median_scratch_len(radius)?;
    let buf = scratch.get_mut(..n).ok_or(ImageError::Workspace)?;
    let r = radius as u64;
    let support = src.require(dst.region(), [r; 3])?;
    let [depth, height, width] = src.shape().extents();
    let left = support.origin()[2];
    let span = support.end()[2] - left;
    let mut rows = [&[][..]; MAX_ROWS];
    for [z, y, x] in dst.region().rows() {
        let out = dst.row_mut([z, y, x]);
        let zs = z.saturating_sub(r)..(z + 1).saturating_add(r).min(depth);
        let ys = y.saturating_sub(r)..(y + 1).saturating_add(r).min(height);
        let count = ((zs.end - zs.start) * (ys.end - ys.start)) as usize;
        if count <= MAX_ROWS {
            let mut used = 0;
            'gather: for k in zs.clone() {
                for i in ys.clone() {
                    let row = src.span([k, i, left]);
                    if (row.len() as u64) < span {
                        break 'gather;
                    }
                    rows[used] = row;
                    used += 1;
                }
            }
            if used == count {
                let rows = &rows[..count];
                if radius == 0 {
                    out.copy_from_slice(&rows[0][..out.len()]);
                    continue;
                }
                for (j, pixel) in out.iter_mut().enumerate() {
                    let center = x + j as u64;
                    let first = center.saturating_sub(r);
                    let end = (center + 1).saturating_add(r).min(width);
                    let start = (first - left) as usize;
                    let len = (end - first) as usize;
                    // Keep the small common row copies visible to the compiler.
                    match len {
                        3 => copy_rows(rows, start, 3, buf),
                        5 => copy_rows(rows, start, 5, buf),
                        7 => copy_rows(rows, start, 7, buf),
                        _ => copy_rows(rows, start, len, buf),
                    }
                    *pixel = T::select_middle(buf);
                }
                continue;
            }
        }
        // A row may cross multiple owners. Only the physical exterior votes
        // zero. Appending these votes preserves the order statistic.
        for (j, pixel) in out.iter_mut().enumerate() {
            let center = x + j as u64;
            let first = center.saturating_sub(r);
            let end = (center + 1).saturating_add(r).min(width);
            let mut used = 0;
            for k in zs.clone() {
                for i in ys.clone() {
                    let mut l = first;
                    while l < end {
                        let s = src.span([k, i, l]);
                        let len = s.len().min((end - l) as usize);
                        buf[used..used + len].copy_from_slice(&s[..len]);
                        used += len;
                        l += len as u64;
                    }
                }
            }
            buf[used..].fill(T::default());
            *pixel = T::select_middle(buf);
        }
    }
    Ok(())
}

#[inline(always)]
fn copy_rows<T: MedianSample>(rows: &[&[T]], start: usize, len: usize, buf: &mut [T]) {
    let (active, pad) = buf.split_at_mut(rows.len() * len);
    for (row, dst) in rows.iter().zip(active.chunks_exact_mut(len)) {
        dst.copy_from_slice(&row[start..start + len]);
    }
    pad.fill(T::default());
}
