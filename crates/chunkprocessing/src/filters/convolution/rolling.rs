//! Shared storage for XYZ passes. The host owns the original Z window.
use crate::{region::Result, ImageError, Region, Shape};

pub(in crate::filters) fn workspace(shape: Shape<3>, planes: usize) -> Result<usize> {
    if planes == 0 {
        return Ok(0);
    }
    let [_, h, w] = shape.extents();
    Shape::new([h, w])?
        .elements()?
        .checked_mul(planes)
        .ok_or(ImageError::Overflow)
}

// The producer runs once for each required physical plane. Finish each
// output before recycling its oldest input. A partial slab starts at the
// clipped lower halo, never at the start of the dataset.
pub(in crate::filters) fn rolling_z<T>(
    output: Region<3>,
    required: Region<3>,
    radius: u64,
    buffer: &mut [T],
    mut produce: impl FnMut(u64, &mut [T]) -> Result<()>,
    mut consume: impl FnMut(u64, &[T], u64),
) -> Result<()> {
    let [_, h, w] = output.shape().extents();
    let area = h as usize * w as usize;
    let slots = (buffer.len() / area) as u64;
    let mut next = required.start[0];
    for z in output.start[0]..output.end[0] {
        while next < (z + 1).saturating_add(radius).min(required.end[0]) {
            let base = (next % slots) as usize * area;
            produce(next, &mut buffer[base..base + area])?;
            next += 1;
        }
        consume(z, buffer, slots);
    }
    Ok(())
}
