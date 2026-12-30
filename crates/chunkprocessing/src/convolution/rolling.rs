//! Shared storage for XYZ passes. The host owns the original Z window.
use crate::{region::Result, ImageError, Region, Shape};

pub(crate) fn workspace(shape: Shape<3>, planes: usize) -> Result<usize> {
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
pub(crate) fn rolling_z<T>(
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

// At the periodic seam, index by consecutive taps. Physical indices modulo
// the number of slots can otherwise alias two live planes.
pub(super) fn periodic_z<T>(
    output: Region<3>,
    depth: u64,
    rz: u64,
    buffer: &mut [T],
    mut prepare: impl FnMut(u64, &mut [T]) -> Result<()>,
    mut consume: impl FnMut(u64, &[T], usize, usize, u64),
) -> Result<()> {
    let [_, h, w] = output.shape().extents();
    let area = (h * w) as usize;
    let slots = buffer.len() / area;
    let start = output.start[0];
    let full = slots as u64 == depth;
    for (i, plane) in buffer.chunks_exact_mut(area).enumerate() {
        let z = if full {
            i as u64
        } else {
            crate::Boundary::<f64>::Periodic
                .map(start as i128 + i as i128 - rz as i128, depth)
                .unwrap()
        };
        prepare(z, plane)?;
    }
    let mut head = 0;
    for z in start..output.end[0] {
        if !full && z != start {
            let next = crate::Boundary::<f64>::Periodic
                .map(z as i128 + rz as i128, depth)
                .unwrap();
            prepare(next, &mut buffer[head * area..(head + 1) * area])?;
            head = (head + 1) % slots;
        }
        // A short ring contains exactly the tap sequence. With a
        // full-depth ring map each tap to its physical plane.
        let center = if full { z } else { rz };
        consume(z, buffer, slots, head, center);
    }
    Ok(())
}
