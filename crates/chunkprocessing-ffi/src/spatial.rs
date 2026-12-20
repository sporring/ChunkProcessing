//! Borrowed line windows and color/component spans.
use super::*;
use chunkprocessing::{binary_lines, components, BinaryOp};

/// # Safety
/// Caller provides a writable 27-byte buffer for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_binary_plan(radius: u32, dst: *mut u8, len: u64) -> i32 {
    status(|| {
        if len != 27 {
            return Err(INVALID);
        }
        range(dst, 27)?;
        let mut plan = [0u8; 27];
        for (i, line) in binary_lines(radius).map_err(|_| INVALID)?.enumerate() {
            // The longest line has fourteen samples. Query an interior point.
            let r = line.input_range(33, 16).map_err(|_| INVALID)?;
            plan[0] += 1;
            plan[1 + 2 * i] = (16 - r.start) as u8;
            plan[2 + 2 * i] = (r.end - 17) as u8;
        }
        // SAFETY: checked length and caller guarantees exclusive storage.
        unsafe { slice::from_raw_parts_mut(dst, 27) }.copy_from_slice(&plan);
        Ok(())
    })
}

/// # Safety
/// The caller keeps all input descriptors and samples live and immutable.
/// The destination must be writable and exclusive until return.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_binary_line(
    radius: u32,
    index: u32,
    erode: u8,
    depth: u64,
    height: u64,
    width: u64,
    z: u64,
    planes: *const Plane<u8>,
    count: u64,
    dst: *mut u8,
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
        let need = line
            .input_range(size(depth)?, size(z)?)
            .map_err(|_| INVALID)?;
        if need.len() != size(count)? || count > 14 || height.checked_mul(width) != Some(len) {
            return Err(INVALID);
        }
        let n = size(len)?;
        let output = range(dst, n)?;
        // SAFETY: read checks alignment and disjointness for caller-owned storage.
        let table = unsafe { read(planes, need.len(), &output)? };
        let mut views = [&[][..]; 14];
        for ((p, z), v) in table.iter().zip(need).zip(&mut views) {
            if p.z != z as u64 || p.len != len {
                return Err(INVALID);
            }
            *v = unsafe { read(p.data, n, &output)? };
        }
        // SAFETY: no active input overlaps this range.
        let out = unsafe { slice::from_raw_parts_mut(dst, n) };
        line.apply_into(
            op,
            [size(depth)?, size(height)?, size(width)?],
            size(z)?,
            &views[..table.len()],
            out,
        )
        .map_err(|_| INVALID)
    })
}

/// # Safety
/// Caller guarantees live readable input and exclusive output spans.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_rgb_split(
    src: *const u8,
    len: u64,
    r: *mut u8,
    nr: u64,
    g: *mut u8,
    ng: u64,
    b: *mut u8,
    nb: u64,
) -> i32 {
    status(|| {
        let n = size(nr)?;
        if nr != ng || nr != nb || nr.checked_mul(3) != Some(len) {
            return Err(INVALID);
        }
        let ranges = [
            range(r, n)?,
            range(g, n)?,
            range(b, n)?,
            range(src, size(len)?)?,
        ];
        for (i, a) in ranges.iter().enumerate() {
            if ranges[..i]
                .iter()
                .any(|b| a.start < b.end && b.start < a.end)
            {
                return Err(OVERLAP);
            }
        }
        // SAFETY: all four ranges checked pairwise above.
        unsafe {
            components::split_rgb_into(
                slice::from_raw_parts(src, size(len)?),
                [r, g, b].map(|p| slice::from_raw_parts_mut(p, n)),
            )
        }
        .map_err(|_| INVALID)
    })
}

macro_rules! components_into {
    ($name:ident,$ty:ty,$func:ident) => {
        /// # Safety
        /// Caller guarantees live immutable input spans and exclusive writable output.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            x: *const $ty,
            nx: u64,
            y: *const $ty,
            ny: u64,
            z: *const $ty,
            nz: u64,
            dst: *mut $ty,
            len: u64,
        ) -> i32 {
            status(|| {
                let n = size(len)?;
                let output = range(dst, n)?;
                // SAFETY: check all immutable ranges before creating the destination.
                let inputs = unsafe {
                    [
                        read(x, size(nx)?, &output)?,
                        read(y, size(ny)?, &output)?,
                        read(z, size(nz)?, &output)?,
                    ]
                };
                let out = unsafe { slice::from_raw_parts_mut(dst, n) };
                components::$func(inputs, out).map_err(|_| INVALID)
            })
        }
    };
}
components_into!(cp_v1_rgb_join, u8, join_rgb_into);
components_into!(cp_v1_magnitude_f32, f32, magnitude_into);

/// # Safety
/// Caller keeps source and table readable, destination exclusively writable.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_rgb_map(
    src: *const u8,
    len: u64,
    table: *const u8,
    entries: u64,
    dst: *mut u8,
    dst_len: u64,
) -> i32 {
    status(|| {
        if len != dst_len || entries != 768 {
            return Err(INVALID);
        }
        let n = size(len)?;
        let output = range(dst, n)?;
        // SAFETY: immutable ranges checked first, foreign storage stays live.
        let a = unsafe { read(src, n, &output)? };
        let lut = unsafe { read(table, 768, &output)? };
        let b = unsafe { slice::from_raw_parts_mut(dst, n) };
        components::map_rgb_into(a, lut, b).map_err(|_| INVALID)
    })
}
