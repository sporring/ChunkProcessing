use crate::{region::Result, view::whole, ImageError, View, ViewMut, Window};

/// Copy the box starting at the ZYX offset into the entire destination.
pub fn crop_into<T: Copy>(src: View<T, 3>, offset: [u64; 3], dst: ViewMut<T, 3>) -> Result<()> {
    crop_windowed_into(whole(src, &dst)?, offset, dst)
}

/// Copy the input region at the output origin plus a ZYX offset into the destination.
pub fn crop_windowed_into<T: Copy>(
    src: Window<T, 3>,
    offset: [u64; 3],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    let output = dst.region();
    let mut origin = output.origin();
    for (a, b) in origin.iter_mut().zip(offset) {
        *a = a.checked_add(b).ok_or(ImageError::Overflow)?;
    }
    src.map_runs(dst.at(origin)?, |s, d| d.copy_from_slice(s))
}
