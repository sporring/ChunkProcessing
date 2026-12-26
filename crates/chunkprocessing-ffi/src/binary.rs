//! Binary rows, with all word lengths measured in native UInt64 elements.
use super::*;
use chunkprocessing::{
    binary_lines,
    intensity::{Logic, Relation},
    BinaryOp, BinaryView as Mask, BinaryViewMut as Out,
};

// SAFETY: the caller keeps active spans live, sources immutable and output
// exclusive until the returned borrows end. No writes before all checks.
unsafe fn spans<'a, T, U>(
    src: *const T,
    n: u64,
    dst: *mut U,
    m: u64,
) -> Result<(&'a [T], &'a mut [U]), i32> {
    let output = range(dst, size(m)?)?;
    // SAFETY: both spans are live by contract, checked for overlap here.
    let a = unsafe { read(src, size(n)?, &output)? };
    Ok((a, unsafe { slice::from_raw_parts_mut(dst, size(m)?) }))
}

/// # Safety
/// Keep both spans live and output exclusive for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_pack_mask(
    src: *const u8,
    n: u64,
    width: u64,
    strict: u8,
    dst: *mut u64,
    m: u64,
) -> i32 {
    status(|| {
        let w = size(width)?;
        // SAFETY: caller provides the active spans.
        let (a, d) = unsafe { spans(src, n, dst, m)? };
        let mask = match strict {
            0 => Mask::bytes(a, w),
            1 => Mask::canonical(a, w),
            _ => return Err(INVALID),
        }
        .map_err(|_| INVALID)?;
        mask.copy_into(Out::packed(d, w).map_err(|_| INVALID)?)
            .map_err(|_| INVALID)
    })
}

/// # Safety
/// Keep both spans live and output exclusive for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_unpack_mask(
    src: *const u64,
    n: u64,
    width: u64,
    dst: *mut u8,
    m: u64,
) -> i32 {
    status(|| {
        let w = size(width)?;
        // SAFETY: caller provides the active spans.
        let (a, d) = unsafe { spans(src, n, dst, m)? };
        Mask::packed(a, w)
            .map_err(|_| INVALID)?
            .copy_into(Out::bytes(d, w).map_err(|_| INVALID)?)
            .map_err(|_| INVALID)
    })
}

/// # Safety
/// Keep both spans live and output exclusive for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_threshold_packed_u16(
    src: *const u16,
    n: u64,
    level: u16,
    inclusive: u8,
    width: u64,
    dst: *mut u64,
    m: u64,
) -> i32 {
    status(|| {
        let op = match inclusive {
            0 => Comparison::Greater,
            1 => Comparison::GreaterOrEqual,
            _ => return Err(INVALID),
        };
        // SAFETY: caller provides the active spans.
        let (a, d) = unsafe { spans(src, n, dst, m)? };
        Out::packed(d, size(width)?)
            .map_err(|_| INVALID)?
            .threshold_into(a, level, op)
            .map_err(|_| INVALID)
    })
}

/// # Safety
/// Keep all spans live and output exclusive for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_compare_packed_u16(
    op: i32,
    a: *const u16,
    n: u64,
    b: *const u16,
    k: u64,
    width: u64,
    dst: *mut u64,
    m: u64,
) -> i32 {
    status(|| {
        use Relation::*;
        let op = match op {
            0 => Equal,
            1 => NotEqual,
            2 => Less,
            3 => LessEqual,
            4 => Greater,
            5 => GreaterEqual,
            _ => return Err(INVALID),
        };
        // SAFETY: validate both sources against the destination before borrowing it.
        let b = unsafe { read(b, size(k)?, &range(dst, size(m)?)?)? };
        let (a, d) = unsafe { spans(a, n, dst, m)? };
        Out::packed(d, size(width)?)
            .map_err(|_| INVALID)?
            .compare_into(a, b, op)
            .map_err(|_| INVALID)
    })
}

/// # Safety
/// Keep all spans live and output exclusive for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_packed_logic(
    op: i32,
    a: *const u64,
    n: u64,
    b: *const u64,
    k: u64,
    width: u64,
    dst: *mut u64,
    m: u64,
) -> i32 {
    status(|| {
        let op = match op {
            0 => Logic::And,
            1 => Logic::Or,
            2 => Logic::Xor,
            3 => Logic::Difference,
            _ => return Err(INVALID),
        };
        let w = size(width)?;
        // SAFETY: validate both sources against the destination before borrowing it.
        let b = unsafe { read(b, size(k)?, &range(dst, size(m)?)?)? };
        let (a, d) = unsafe { spans(a, n, dst, m)? };
        Mask::packed(a, w)
            .map_err(|_| INVALID)?
            .logic_into(
                op,
                Mask::packed(b, w).map_err(|_| INVALID)?,
                Out::packed(d, w).map_err(|_| INVALID)?,
            )
            .map_err(|_| INVALID)
    })
}

/// # Safety
/// Keep both spans live and output exclusive for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_packed_not(
    src: *const u64,
    n: u64,
    width: u64,
    dst: *mut u64,
    m: u64,
) -> i32 {
    status(|| {
        let w = size(width)?;
        // SAFETY: caller provides the active spans.
        let (a, d) = unsafe { spans(src, n, dst, m)? };
        Mask::packed(a, w)
            .map_err(|_| INVALID)?
            .not_into(Out::packed(d, w).map_err(|_| INVALID)?)
            .map_err(|_| INVALID)
    })
}

/// # Safety
/// Keep the source and one exclusive writable UInt64 live for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_packed_count(
    src: *const u64,
    n: u64,
    width: u64,
    dst: *mut u64,
) -> i32 {
    status(|| {
        // SAFETY: caller supplies one exclusive result word.
        let (a, d) = unsafe { spans(src, n, dst, 1)? };
        d[0] = Mask::packed(a, size(width)?).map_err(|_| INVALID)?.count();
        Ok(())
    })
}

/// # Safety
/// Keep the table, independent input planes and exclusive output alive
/// for this call. Descriptor lengths and output length count words.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_binary_line_packed(
    radius: u32,
    index: u32,
    erode: u8,
    depth: u64,
    height: u64,
    width: u64,
    z: u64,
    planes: *const Plane<u64>,
    count: u64,
    dst: *mut u64,
    len: u64,
) -> i32 {
    status(|| {
        let op = match erode {
            0 => BinaryOp::Dilate,
            1 => BinaryOp::Erode,
            _ => return Err(INVALID),
        };
        let line = binary_lines(radius)
            .map_err(|_| INVALID)?
            .nth(index as usize)
            .ok_or(INVALID)?;
        let (depth, h, w, z) = (size(depth)?, size(height)?, size(width)?, size(z)?);
        let need = line.input_range(depth, z).map_err(|_| INVALID)?;
        let n = size(len)?;
        let pitch = w.div_ceil(64);
        if need.len() != size(count)?
            || h.checked_mul(pitch) != Some(n)
            || h.checked_mul(w).is_none()
        {
            return Err(INVALID);
        }
        let output = range(dst, n)?;
        // SAFETY: validate all descriptors, including disjointness with the output.
        let table = unsafe { checked_planes(planes, need.len(), need.start as u64, n, &[output])? };
        let src =
            PlaneWindow::from_owners([depth, h, pitch], need.start, table).map_err(|_| INVALID)?;
        // SAFETY: output range is valid and disjoint from all inputs.
        let out = unsafe { slice::from_raw_parts_mut(dst, n) };
        line.apply_packed_into(op, src, w, z, out)
            .map_err(|_| INVALID)
    })
}

/// # Safety
/// Keep the entire input immutable and both writable spans exclusive
/// and live for this call. Radius zero takes no scratch.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_packed_zonohedral(
    depth: u64,
    height: u64,
    width: u64,
    filter: u8,
    radius: u32,
    src: *const u64,
    n: u64,
    dst: *mut u64,
    m: u64,
    scratch: *mut u64,
    k: u64,
) -> i32 {
    status(|| {
        use chunkprocessing::BinaryFilter::*;
        let filter = match filter {
            0 => Dilate,
            1 => Erode,
            2 => Open,
            3 => Close,
            _ => return Err(INVALID),
        };
        if m != n || k != if radius == 0 { 0 } else { n } {
            return Err(INVALID);
        }
        let shape = [size(depth)?, size(height)?, size(width)?];
        let temp = if k == 0 {
            &mut [][..]
        } else {
            let work = range(scratch, size(k)?)?;
            separate(&work, &range(src, size(n)?)?)?;
            separate(&work, &range(dst, size(m)?)?)?;
            // SAFETY: disjoint from both active spans and live by contract.
            unsafe { slice::from_raw_parts_mut(scratch, size(k)?) }
        };
        // SAFETY: validate both remaining ranges before creating the borrows.
        let (a, d) = unsafe { spans(src, n, dst, m)? };
        chunkprocessing::packed_zonohedral_into(shape, a, filter, radius, d, temp)
            .map_err(|_| INVALID)
    })
}
