//! Geometry borrowing and output layout for the drawing kernels.
use super::*;
use chunkprocessing::{
    geometry::{CriticalPoint, Draw, ZOrder},
    Line, Point2, Point3, Triangle,
};
use std::ffi::c_void;

// Check the discriminants through the all-bit-patterns-valid ABI type before
// constructing a slice of the repr(C) Rust records.
unsafe fn check_records(data: *const c_void, n: usize, output: &Range<usize>) -> Result<(), i32> {
    if n == 0 {
        return Ok(());
    }
    const _: () = assert!(size_of::<CriticalPoint>() == size_of::<CriticalRecord>());
    // SAFETY: caller provides n live records. read checks alignment and separation.
    let raw = unsafe { read(data.cast::<CriticalRecord>(), n, output)? };
    if raw.iter().any(|r| r.kind > 4) {
        return Err(INVALID);
    }
    Ok(())
}

/// # Safety
/// Keep the declared primitive array and one replacement value initialized
/// and live, and lend the initialized destination exclusively for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_draw(
    dim: u64,
    vertices: u64,
    data: *const c_void,
    count: u64,
    d: u64,
    h: u64,
    w: u64,
    x: u64,
    y: u64,
    z: u64,
    width: u64,
    value: *const c_void,
    dst: *mut c_void,
    length: u64,
) -> i32 {
    status(|| {
        let n = size(count)?;
        let len = size(length)?;
        macro_rules! paint {
            ($t:ty,$p:ty,$shape:expr,$origin:expr) => {{
                let shape = Shape::new($shape).map_err(|_| INVALID)?;
                if shape.elements().map_err(|_| INVALID)? != len {
                    return Err(INVALID);
                }
                let out = dst.cast::<$t>();
                let region = range(out, len)?;
                // SAFETY: initialized sample, checked alignment and disjointness.
                let ink = unsafe { read(value.cast::<$t>(), 1, &region)? }[0];
                if vertices == 0 {
                    // SAFETY: a zero vertex count denotes live critical records.
                    unsafe { check_records(data, n, &region)? };
                }
                let items = if n == 0 {
                    &[][..]
                } else {
                    // SAFETY: repr(C) records with checked tags, length and separation.
                    unsafe { read(data.cast::<$p>(), n, &region)? }
                };
                // SAFETY: the initialized output has a checked, exclusive range.
                let pixels = unsafe { slice::from_raw_parts_mut(out, len) };
                ViewMut::new(pixels, shape)
                    .and_then(|v| v.at($origin))
                    .and_then(|v| items.draw_into(ink, v))
                    .map_err(|_| INVALID)
            }};
        }
        // Only copy the sample bits. No arithmetic or conversion of the paint value.
        macro_rules! dispatch {
            ($t:ty) => {
                match (dim, vertices) {
                    (2, 1) if d == 1 && z == 0 => paint!($t, Point2<f64>, [h, w], [y, x]),
                    (2, 2) if d == 1 && z == 0 => paint!($t, Line<Point2<f64>>, [h, w], [y, x]),
                    (3, 0) => paint!($t, CriticalPoint, [d, h, w], [z, y, x]),
                    (3, 1) => paint!($t, Point3<f64>, [d, h, w], [z, y, x]),
                    (3, 2) => paint!($t, Line<Point3<f64>>, [d, h, w], [z, y, x]),
                    (3, 3) => paint!($t, Triangle<f64>, [d, h, w], [z, y, x]),
                    _ => Err(INVALID),
                }
            };
        }
        match width {
            1 => dispatch!(u8),
            2 => dispatch!(u16),
            4 => dispatch!(u32),
            8 => dispatch!(u64),
            _ => Err(INVALID),
        }
    })
}

/// # Safety
/// Supply initialized XYZ records, exclusively writable for sort=1,
/// and a disjoint writable array of three signed 64-bit values.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_z_order(
    vertices: u64,
    data: *mut c_void,
    count: u64,
    sort: u64,
    span: *mut i64,
) -> i32 {
    status(|| {
        let n = size(count)?;
        let out = range(span, 3)?;
        if vertices == 0 {
            // SAFETY: caller guarantees the declared critical records.
            unsafe { check_records(data, n, &out)? };
        }
        macro_rules! inspect {
            ($t:ty) => {{
                let p = data.cast::<$t>();
                if n > 0 {
                    separate(&range(p, n)?, &out)?;
                }
                match sort {
                    0 => {
                        // SAFETY: verified layout, record tags and separation.
                        let input = if n == 0 {
                            &[][..]
                        } else {
                            unsafe { slice::from_raw_parts(p, n) }
                        };
                        input.z_order()
                    }
                    1 => {
                        // SAFETY: same checks and caller grants exclusive access.
                        let input = if n == 0 {
                            &mut [][..]
                        } else {
                            unsafe { slice::from_raw_parts_mut(p, n) }
                        };
                        input.sort_by_z_in_place()
                    }
                    _ => return Err(INVALID),
                }
            }};
        }
        let result = match vertices {
            0 => inspect!(CriticalPoint),
            1 => inspect!(Point3<f64>),
            2 => inspect!(Line<Point3<f64>>),
            3 => inspect!(Triangle<f64>),
            _ => return Err(INVALID),
        }
        .map_err(|_| INVALID)?;
        // SAFETY: checked three disjoint writable entries.
        unsafe {
            span.cast::<[i64; 3]>().write([
                result.first_plane,
                result.end_plane,
                i64::from(result.is_sorted),
            ])
        };
        Ok(())
    })
}
