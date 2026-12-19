//! Private, synchronous C boundary. No foreign owner survives a call here.
#![deny(unsafe_op_in_unsafe_fn)]

use chunkprocessing::{
    convolve_f32_plane_into, maximum_into, threshold_into, Comparison, ImageView, ImageViewMut,
    Shape, Window,
};
use std::{mem::size_of, ops::Range, panic::catch_unwind, slice};

#[cfg(test)]
mod tests;

const OK: i32 = 0;
const INVALID: i32 = 1;
const OVERLAP: i32 = 2;
const PANIC: i32 = 3;
const MAX_PLANES: usize = 11;

#[repr(C)]
pub struct Plane<T = f32> {
    data: *const T,
    len: u64,
    z: u64,
}

#[no_mangle]
pub extern "C" fn cp_v1_abi() -> u32 {
    1
}

/// # Safety
/// Caller provides live, immutable plane descriptors and initialized samples.
/// Output must remain writable and exclusive for the synchronous call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_maximum_u16(
    depth: u64,
    height: u64,
    width: u64,
    z: u64,
    planes: *const Plane<u16>,
    count: u64,
    dst: *mut u16,
    dst_len: u64,
) -> i32 {
    status(|| {
        let shape = Shape::new([depth, height, width]).map_err(|_| INVALID)?;
        if z >= depth || height.checked_mul(width) != Some(dst_len) {
            return Err(INVALID);
        }
        let first = z.saturating_sub(1);
        if count != z.saturating_add(2).min(depth) - first {
            return Err(INVALID);
        }
        let n = size(dst_len)?;
        let output = range(dst, n)?;
        // SAFETY: the caller keeps the table and sample buffers live.
        // read checks alignment and disjointness against the destination.
        let table = unsafe { read(planes, size(count)?, &output)? };
        let view = |i: usize| {
            let p = &table[i];
            if p.z != first + i as u64 || p.len != dst_len {
                return Err(INVALID);
            }
            let data = unsafe { read(p.data, n, &output)? };
            ImageView::new(data, [1, height, width])
                .and_then(|v| v.at([p.z, 0, 0]))
                .map_err(|_| INVALID)
        };
        let mut views = [view(0)?; 3];
        for (i, v) in views[..table.len()].iter_mut().enumerate().skip(1) {
            *v = view(i)?
        }
        let src = Window::slabs(shape, 0, &views[..table.len()]).map_err(|_| INVALID)?;
        // SAFETY: output range is valid and disjoint from all inputs.
        let out = unsafe { slice::from_raw_parts_mut(dst, n) };
        let target = ImageViewMut::new(out, [1, height, width])
            .and_then(|v| v.at([z, 0, 0]))
            .map_err(|_| INVALID)?;
        maximum_into(src, [true; 3], target).map_err(|_| INVALID)
    })
}

fn size(n: u64) -> Result<usize, i32> {
    usize::try_from(n).map_err(|_| INVALID)
}

// Nonempty spans only. Validate addresses numerically before creating borrows.
// Allocation bounds and lifetimes are necessarily guaranteed by the caller.
fn range<T>(p: *const T, n: usize) -> Result<Range<usize>, i32> {
    let bytes = n.checked_mul(size_of::<T>()).ok_or(INVALID)?;
    if bytes == 0 || bytes > isize::MAX as usize || p.is_null() || !p.is_aligned() {
        return Err(INVALID);
    }
    let start = p as usize;
    Ok(start..start.checked_add(bytes).ok_or(INVALID)?)
}

/// # Safety
/// Caller provides a live, initialized, immutable array for the returned lifetime.
unsafe fn read<'a, T>(p: *const T, n: usize, output: &Range<usize>) -> Result<&'a [T], i32> {
    let input = range(p, n)?;
    if input.start < output.end && output.start < input.end {
        return Err(OVERLAP);
    }
    // SAFETY: checked range and alignment, caller guarantees valid storage.
    Ok(unsafe { slice::from_raw_parts(p, n) })
}

fn status(f: impl FnOnce() -> Result<(), i32> + std::panic::UnwindSafe) -> i32 {
    match catch_unwind(f) {
        Ok(Ok(())) => OK,
        Ok(Err(code)) => code,
        Err(_) => PANIC,
    }
}

/// # Safety
/// The caller must provide initialized, live input and writable output for
/// their stated lengths, with no concurrent writers or other output users.
/// Empty arrays may use null. Overlap is rejected before use.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_threshold(
    src: *const u16,
    len: u64,
    level: u16,
    inclusive: u8,
    dst: *mut u8,
    dst_len: u64,
) -> i32 {
    status(|| {
        let comparison = match inclusive {
            0 => Comparison::Greater,
            1 => Comparison::GreaterOrEqual,
            _ => return Err(INVALID),
        };
        if len != dst_len {
            return Err(INVALID);
        }
        if len == 0 {
            return Ok(());
        }
        let n = size(len)?;
        let output = range(dst, n)?;
        // SAFETY: caller keeps storage alive. read checks disjointness first.
        let input = unsafe { read(src, n, &output)? };
        let mask = unsafe { slice::from_raw_parts_mut(dst, n) };
        threshold_into(input, level, comparison, mask).map_err(|_| INVALID)
    })
}

/// # Safety
/// Caller guarantees the table and all input spans are initialized, readable,
/// stable and live through return. The output must be writable and exclusive.
/// All spans are contiguous and use element counts. Overlap is checked here.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_convolve(
    depth: u64,
    height: u64,
    width: u64,
    z: u64,
    planes: *const Plane,
    count: u64,
    kz: u64,
    ky: u64,
    kx: u64,
    weights: *const f32,
    weight_count: u64,
    dst: *mut f32,
    dst_len: u64,
) -> i32 {
    status(|| {
        let shape = [size(depth)?, size(height)?, size(width)?];
        let kernel = [size(kz)?, size(ky)?, size(kx)?];
        let count = size(count)?;
        if z >= depth
            || kernel[0] > MAX_PLANES
            || kernel.iter().any(|d| d % 2 == 0)
            || height.checked_mul(width) != Some(dst_len)
            || kz.checked_mul(ky).and_then(|n| n.checked_mul(kx)) != Some(weight_count)
        {
            return Err(INVALID);
        }
        let first = z.saturating_sub(kz / 2);
        let end = (z + 1).saturating_add(kz / 2).min(depth);
        if count != size(end - first)? {
            return Err(INVALID);
        }
        let n = size(dst_len)?;
        let output = range(dst, n)?;
        // SAFETY: read checks alignment, length arithmetic and output aliasing.
        // Foreign owners guarantee storage for each descriptor and its samples.
        let table = unsafe { read(planes, count, &output)? };
        let taps = unsafe { read(weights, size(weight_count)?, &output)? };
        let mut views = [&[][..]; MAX_PLANES];
        for (i, p) in table.iter().enumerate() {
            if p.z != first + i as u64 || p.len != dst_len {
                return Err(INVALID);
            }
            views[i] = unsafe { read(p.data, n, &output)? };
        }
        // SAFETY: all inputs, including the table, are disjoint from this
        // checked output range and the caller guarantees exclusive access.
        let out = unsafe { slice::from_raw_parts_mut(dst, n) };
        convolve_f32_plane_into(shape, size(z)?, &views[..count], kernel, taps, out)
            .map_err(|_| INVALID)
    })
}
