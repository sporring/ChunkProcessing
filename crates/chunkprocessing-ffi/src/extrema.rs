//! Radius-one extrema over separately owned XY planes or slabs.
use super::*;
use chunkprocessing::{extrema_output_windowed_into, OrderedSample};

macro_rules! extrema {
    ($name:ident, $t:ty, min = $min:literal, slabs = $slabs:literal) => {
        /// # Safety
        /// Keep descriptors and initialized samples live and immutable, and
        /// supply exclusive writable output for the synchronous call.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            depth: u64,
            height: u64,
            width: u64,
            z: u64,
            planes: *const Plane<$t>,
            count: u64,
            dst: *mut $t,
            dst_len: u64,
        ) -> i32 {
            // SAFETY: apply validates the table and all input/output ranges.
            status(|| unsafe {
                apply::<$t, $min, $slabs>(
                    [depth, height, width],
                    z,
                    (planes, count),
                    (dst, dst_len),
                )
            })
        }
    };
}

extrema!(cp_v1_maximum_u16, u16, min = false, slabs = false);
extrema!(cp_v1_maximum_i64, i64, min = false, slabs = false);
extrema!(cp_v1_maximum_u64, u64, min = false, slabs = false);
extrema!(cp_v1_minimum_i64, i64, min = true, slabs = false);
extrema!(cp_v1_minimum_u64, u64, min = true, slabs = false);
extrema!(cp_v1_maximum_slabs_u16, u16, min = false, slabs = true);

// SAFETY: callers guarantee live storage as specified on the exports.
unsafe fn apply<T: OrderedSample, const MIN: bool, const SLABS: bool>(
    [depth, height, width]: [u64; 3],
    z: u64,
    (planes, count): (*const Plane<T>, u64),
    (dst, dst_len): (*mut T, u64),
) -> Result<(), i32> {
    let shape = Shape::new([depth, height, width]).map_err(|_| INVALID)?;
    let area = height.checked_mul(width).ok_or(INVALID)?;
    let thickness = |len: u64| {
        if len == 0 || !len.is_multiple_of(area) || (!SLABS && len != area) {
            return Err(INVALID);
        }
        Ok(len / area)
    };
    let end = z.checked_add(thickness(dst_len)?).ok_or(INVALID)?;
    if end > depth || count > depth {
        return Err(INVALID);
    }
    let first = z.saturating_sub(1);
    let limit = end.saturating_add(1).min(depth);
    if !SLABS && count != limit - first {
        return Err(INVALID);
    }
    let n = size(dst_len)?;
    let output = range(dst, n)?;
    // SAFETY: read checks alignment, nonempty lengths and destination aliases.
    let table = unsafe { read(planes, size(count)?, &output)? };
    let view = |p: &Plane<T>| {
        let d = thickness(p.len)?;
        // SAFETY: caller keeps each owner live. Check against the whole output.
        let data = unsafe { read(p.data, size(p.len)?, &output)? };
        View::new(data, Shape::new([d, height, width]).map_err(|_| INVALID)?)
            .and_then(|v| v.at([p.z, 0, 0]))
            .map_err(|_| INVALID)
    };

    // Preflight even unused owners. Keep the first group so the common
    // case (one center and up to two neighbors) visits each input once.
    let mut views = [view(&table[0])?; 3];
    let mut next = views[0].region().end()[0];
    for (i, p) in table.iter().enumerate().skip(1) {
        if p.z != next {
            return Err(INVALID);
        }
        let v = view(p)?;
        next = v.region().end()[0];
        if i < views.len() {
            views[i] = v;
        }
    }
    if table[0].z > first || next < limit || next > depth {
        return Err(INVALID);
    }

    // SAFETY: every input, including the table, is disjoint from this range.
    let out = unsafe { slice::from_raw_parts_mut(dst, n) };
    let slots = table.len().min(views.len());
    let mut start = z;
    for used in slots..=table.len() {
        // With more owners ahead the third slab supplies the right halo.
        // Slide by one owner and keep both neighbors for the next group.
        let stop = if used == table.len() {
            end
        } else {
            end.min(table[used - 1].z)
        };
        if start < stop {
            let window = Window::slabs(shape, 0, &views[..slots]).map_err(|_| INVALID)?;
            let offset = size((start - z) * area)?;
            let target = ViewMut::new(
                &mut out[offset..size((stop - z) * area)?],
                Shape::new([stop - start, height, width]).map_err(|_| INVALID)?,
            )
            .and_then(|v| v.at([start, 0, 0]))
            .map_err(|_| INVALID)?;
            extrema_output_windowed_into::<3, MIN, T, T>(window, [true; 3], target)
                .map_err(|_| INVALID)?;
            start = stop;
        }
        if start == end {
            break;
        }
        views.rotate_left(1);
        views[2] = view(&table[used])?;
    }
    Ok(())
}
