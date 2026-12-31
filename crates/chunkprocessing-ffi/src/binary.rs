//! Binary rows, with all word lengths measured in native UInt64 elements.
use super::*;
use chunkprocessing::{
    types::Logic, BinaryOp, BinaryPlaneWindow, BinaryView as Mask, BinaryViewMut as Out,
};

// The flat mask ABI carries only row width and active span lengths.
// Preserve all rows and let the view constructors verify the exact lengths.
fn row_shape(words: u64, width: u64) -> Result<Shape<2>, i32> {
    let rows = words.checked_div(width.div_ceil(64)).ok_or(INVALID)?;
    Shape::new([rows, width]).map_err(|_| INVALID)
}

// A native span describes active samples only. View::new also accepts pool slack.
fn samples(data: &[u16], shape: Shape<2>) -> Result<View<'_, u16, 2>, i32> {
    if data.len() != shape.elements().map_err(|_| INVALID)? {
        return Err(INVALID);
    }
    View::new(data, shape).map_err(|_| INVALID)
}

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
        let shape = row_shape(m, width)?;
        // SAFETY: caller provides the active spans.
        let (a, d) = unsafe { spans(src, n, dst, m)? };
        let mask = match strict {
            0 => Mask::bytes(a, shape),
            1 => Mask::canonical(a, shape),
            _ => return Err(INVALID),
        }
        .map_err(|_| INVALID)?;
        mask.copy_into(Out::packed(d, shape).map_err(|_| INVALID)?)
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
        let shape = row_shape(n, width)?;
        // SAFETY: caller provides the active spans.
        let (a, d) = unsafe { spans(src, n, dst, m)? };
        Mask::packed(a, shape)
            .map_err(|_| INVALID)?
            .copy_into(Out::bytes(d, shape).map_err(|_| INVALID)?)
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
        let op = pointwise::threshold_comparison(inclusive.into())?;
        // SAFETY: caller provides the active spans.
        let (a, d) = unsafe { spans(src, n, dst, m)? };
        let shape = row_shape(m, width)?;
        let dst = Out::packed(d, shape).map_err(|_| INVALID)?;
        samples(a, shape)?
            .compare_into(level, op, dst)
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
        let op = pointwise::pair_comparison(op)?;
        // SAFETY: validate both sources against the destination before borrowing it.
        let b = unsafe { read(b, size(k)?, &range(dst, size(m)?)?)? };
        let (a, d) = unsafe { spans(a, n, dst, m)? };
        let shape = row_shape(m, width)?;
        let dst = Out::packed(d, shape).map_err(|_| INVALID)?;
        samples(a, shape)?
            .compare_into(samples(b, shape)?, op, dst)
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
        let shape = row_shape(n, width)?;
        // SAFETY: validate both sources against the destination before borrowing it.
        let b = unsafe { read(b, size(k)?, &range(dst, size(m)?)?)? };
        let (a, d) = unsafe { spans(a, n, dst, m)? };
        Mask::packed(a, shape)
            .map_err(|_| INVALID)?
            .logic_into(
                Mask::packed(b, shape).map_err(|_| INVALID)?,
                op,
                Out::packed(d, shape).map_err(|_| INVALID)?,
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
        let shape = row_shape(n, width)?;
        // SAFETY: caller provides the active spans.
        let (a, d) = unsafe { spans(src, n, dst, m)? };
        Mask::packed(a, shape)
            .map_err(|_| INVALID)?
            .not_into(Out::packed(d, shape).map_err(|_| INVALID)?)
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
        d[0] = Mask::packed(a, row_shape(n, width)?)
            .map_err(|_| INVALID)?
            .count();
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
        let line = crate::spatial::binary_line(radius, index)?;
        let shape = Shape::new([depth, height, width]).map_err(|_| INVALID)?;
        let (depth, h, w, z) = (size(depth)?, size(height)?, size(width)?, size(z)?);
        let need = line.input_range(op, depth, z).map_err(|_| INVALID)?;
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
            BinaryPlaneWindow::from_packed_owners(shape, need.start, table).map_err(|_| INVALID)?;
        // SAFETY: output range is valid and disjoint from all inputs.
        let out = unsafe { slice::from_raw_parts_mut(dst, n) };
        let plane = Shape::new([height, width]).map_err(|_| INVALID)?;
        let dst = Out::packed(out, plane).map_err(|_| INVALID)?;
        line.apply(src, op, z, dst).map_err(|_| INVALID)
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
        let planar = filter >= 4;
        if planar && depth != 1 {
            return Err(INVALID);
        }
        let filter = match if planar { filter - 4 } else { filter } {
            0 => Dilate,
            1 => Erode,
            2 => Open,
            3 => Close,
            _ => return Err(INVALID),
        };
        if m != n || k != if radius == 0 { 0 } else { n } {
            return Err(INVALID);
        }
        let shape = Shape::new([depth, height, width]).map_err(|_| INVALID)?;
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
        let ball = crate::spatial::approximate_ball(radius)?;
        if planar {
            let shape = Shape::new([height, width]).map_err(|_| INVALID)?;
            return ball
                .apply_packed_with_workspace(
                    Mask::packed(a, shape).map_err(|_| INVALID)?,
                    filter,
                    temp,
                    Out::packed(d, shape).map_err(|_| INVALID)?,
                )
                .map_err(|_| INVALID);
        }
        ball.apply_packed_with_workspace(
            Mask::packed(a, shape).map_err(|_| INVALID)?,
            filter,
            temp,
            Out::packed(d, shape).map_err(|_| INVALID)?,
        )
        .map_err(|_| INVALID)
    })
}

/// # Safety
/// Supply live initialized bytes or packed rows and one exclusive output slot.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_binary_volume(
    packed: u64,
    data: *const std::ffi::c_void,
    n: u64,
    d: u64,
    h: u64,
    w: u64,
    x: f64,
    y: f64,
    z: f64,
    volume: *mut f64,
) -> i32 {
    status(|| {
        let shape = Shape::new([d, h, w]).map_err(|_| INVALID)?;
        let output = range(volume, 1)?;
        let n = size(n)?;
        // SAFETY: read checks alignment, length and separation before borrowing.
        let mask = match packed {
            0 => Mask::bytes(unsafe { read(data.cast::<u8>(), n, &output)? }, shape),
            1 => Mask::packed(unsafe { read(data.cast::<u64>(), n, &output)? }, shape),
            _ => return Err(INVALID),
        }
        .map_err(|_| INVALID)?;
        let result = mask.volume([x, y, z]).map_err(|_| INVALID)?;
        // SAFETY: validated single exclusive output slot.
        unsafe { volume.write(result) };
        Ok(())
    })
}
