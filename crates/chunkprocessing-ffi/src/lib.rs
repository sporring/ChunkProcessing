//! Private, synchronous C boundary. No foreign owner survives a call here.
#![deny(unsafe_op_in_unsafe_fn)]

use chunkprocessing::{
    convolve_plane_into, Comparison, PlaneWindow, Shape, SymmetricMatrix3, View, ViewMut, Window,
};
use std::{mem::size_of, ops::Range, panic::catch_unwind, slice};

mod binary;
pub use binary::*;
mod drawing;
mod eigen;
pub use drawing::*;
mod geometry;
pub use geometry::*;
mod surface;
pub use surface::*;
mod slab_labels;
pub use slab_labels::*;
mod fft;
#[cfg(test)]
#[path = "../tests/unit/mod.rs"]
mod tests;

const OK: i32 = 0;
const INVALID: i32 = 1;
const OVERLAP: i32 = 2;
const PANIC: i32 = 3;
const OVERFLOW: i32 = 4;

/// Borrowed packed XY input with active element count and global Z index.
#[repr(C)]
pub struct Plane<T = f32> {
    data: *const T,
    len: u64,
    z: u64,
}

/// ABI generation for the paired native and managed or Python bindings.
#[no_mangle]
pub extern "C" fn cp_v1_abi() -> u32 {
    3
}

/// Highest cumulative numerical contract supported within ABI generation 3.
#[no_mangle]
pub extern "C" fn cp_v1_api_revision() -> u32 {
    10
}

mod extrema;
pub use extrema::*;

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
    separate(&input, output)?;
    // SAFETY: checked range and alignment, caller guarantees valid storage.
    Ok(unsafe { slice::from_raw_parts(p, n) })
}

fn separate(a: &Range<usize>, b: &Range<usize>) -> Result<(), i32> {
    if a.start < b.end && b.start < a.end {
        Err(OVERLAP)
    } else {
        Ok(())
    }
}

fn disjoint(ranges: &[Range<usize>]) -> Result<(), i32> {
    for (i, a) in ranges.iter().enumerate() {
        if ranges[..i]
            .iter()
            .any(|b| a.start < b.end && b.start < a.end)
        {
            return Err(OVERLAP);
        }
    }
    Ok(())
}

fn status(f: impl FnOnce() -> Result<(), i32> + std::panic::UnwindSafe) -> i32 {
    match catch_unwind(f) {
        Ok(Ok(())) => OK,
        Ok(Err(code)) => code,
        Err(_) => PANIC,
    }
}

// A checked table borrows the caller's descriptors in place. The private
// wrapper has the same layout and is never constructed for unvalidated data.
#[repr(transparent)]
struct CheckedPlane<T>(Plane<T>);

impl<T> AsRef<[T]> for CheckedPlane<T> {
    fn as_ref(&self) -> &[T] {
        // SAFETY: only validated tables are exposed as CheckedPlane.
        unsafe { slice::from_raw_parts(self.0.data, self.0.len as usize) }
    }
}

// SAFETY: caller keeps descriptors and initialized samples immutable and
// live for the entire borrow. The supplied ranges cover all writable spans.
unsafe fn checked_planes<'a, T>(
    planes: *const Plane<T>,
    count: usize,
    first: u64,
    n: usize,
    outputs: &[Range<usize>],
) -> Result<&'a [CheckedPlane<T>], i32> {
    let table = range(planes, count)?;
    for o in outputs {
        separate(&table, o)?;
    }
    // SAFETY: checked table range, caller guarantees descriptor storage.
    let entries = unsafe { slice::from_raw_parts(planes, count) };
    for (i, p) in entries.iter().enumerate() {
        if first.checked_add(i as u64) != Some(p.z) || p.len != n as u64 {
            return Err(INVALID);
        }
        let samples = range(p.data, n)?;
        for o in outputs {
            separate(&samples, o)?;
        }
    }
    // SAFETY: all sample ranges and descriptor lifetimes checked above.
    Ok(unsafe { validated_table(entries) })
}

// SAFETY: each descriptor must refer to an initialized, aligned slice of
// the declared length, live and immutable for the table borrow.
unsafe fn validated_table<T>(entries: &[Plane<T>]) -> &[CheckedPlane<T>] {
    // SAFETY: CheckedPlane is transparent over Plane.
    unsafe { slice::from_raw_parts(entries.as_ptr().cast(), entries.len()) }
}

macro_rules! fixed_export {
    ($name:ident,$ty:ty) => {
        /// # Safety
        /// Keep the table, planes and weights live and immutable, with
        /// initialized exclusive storage for the output until return.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            depth: u64,
            height: u64,
            width: u64,
            z: u64,
            planes: *const Plane<$ty>,
            count: u64,
            kz: u64,
            ky: u64,
            kx: u64,
            weights: *const f32,
            weight_count: u64,
            dst: *mut $ty,
            dst_len: u64,
        ) -> i32 {
            // SAFETY: convolve checks lengths, order, alignment and aliases.
            status(|| unsafe {
                convolve(
                    [depth, height, width],
                    z,
                    (planes, count),
                    [kz, ky, kx],
                    (weights, weight_count),
                    (dst, dst_len),
                    |src, z, shape, weights, dst| {
                        let kernel = View::new(weights, shape)?;
                        convolve_plane_into(src, z, kernel, dst)
                    },
                )
            })
        }
    };
}
fixed_export!(cp_v1_convolve, f32);
fixed_export!(cp_v1_convolve_u8, u8);
fixed_export!(cp_v1_convolve_i8, i8);
fixed_export!(cp_v1_convolve_u16, u16);
fixed_export!(cp_v1_convolve_i16, i16);
fixed_export!(cp_v1_convolve_i32, i32);

// SAFETY: the caller upholds the storage contract of the exported plane calls.
unsafe fn convolve<T>(
    [depth, height, width]: [u64; 3],
    z: u64,
    (planes, count): (*const Plane<T>, u64),
    [kz, ky, kx]: [u64; 3],
    (weights, weight_count): (*const f32, u64),
    (dst, dst_len): (*mut T, u64),
    apply: impl FnOnce(
        PlaneWindow<'_, T, CheckedPlane<T>>,
        usize,
        Shape<3>,
        &[f32],
        &mut [T],
    ) -> Result<(), chunkprocessing::ImageError>,
) -> Result<(), i32> {
    let shape = Shape::new([depth, height, width]).map_err(|_| INVALID)?;
    let kernel = Shape::new([kz, ky, kx]).map_err(|_| INVALID)?;
    let count = size(count)?;
    if z >= depth
        || kernel.extents().iter().any(|d| d % 2 == 0)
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
    let table = unsafe { checked_planes(planes, count, first, n, std::slice::from_ref(&output))? };
    let taps = unsafe { read(weights, size(weight_count)?, &output)? };
    // SAFETY: all inputs, including the table, are disjoint from this
    // checked output range and the caller guarantees exclusive access.
    let out = unsafe { slice::from_raw_parts_mut(dst, n) };
    let src = PlaneWindow::from_owners(shape, size(first)?, table).map_err(|_| INVALID)?;
    apply(src, size(z)?, kernel, taps, out).map_err(|_| INVALID)
}

mod regions;
pub use regions::*;
mod volume;
pub use volume::*;

mod spatial;
pub use spatial::*;

mod axis;
pub use axis::*;
mod pointwise;
pub use pointwise::*;

mod statistics;
pub use statistics::*;

mod replay;
pub use replay::*;

mod median;
pub use median::*;

mod keypoints;
pub use keypoints::*;

mod planes;
pub use planes::*;

mod dense_spatial;
pub use dense_spatial::*;
