use crate::{region::Result, view::whole, ImageError, View, ViewMut, Window};

/// Copy the region starting at the YX or ZYX offset into the entire destination.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `offset` — Nonnegative YX or ZYX input coordinates corresponding to the global output origin.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn crop_into<T: Copy, const D: usize>(
    src: View<T, D>,
    offset: [u64; D],
    dst: ViewMut<T, D>,
) -> Result<()> {
    crop_windowed_into(whole(src, &dst)?, offset, dst)
}

/// Copy the input region at the output origin plus a YX or ZYX offset into the destination.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `offset` — Nonnegative YX or ZYX input coordinates corresponding to the global output origin.
/// * `dst` — Output view defining the requested global region.
pub fn crop_windowed_into<T: Copy, const D: usize>(
    src: Window<T, D>,
    offset: [u64; D],
    dst: ViewMut<T, D>,
) -> Result<()> {
    src.shape().spatial()?;
    let output = dst.region();
    let mut origin = output.origin();
    for (a, b) in origin.iter_mut().zip(offset) {
        *a = a.checked_add(b).ok_or(ImageError::Overflow)?;
    }
    src.map_runs(dst.at(origin)?, |s, d| d.copy_from_slice(s))
}
