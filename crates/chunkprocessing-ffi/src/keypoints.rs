use super::*;
use chunkprocessing::keypoints::{strict_maxima_plane_into, tensor_response3_into, TensorResponse};

/// # Safety
/// Keep the six initialized inputs live and the initialized output exclusive for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_tensor_response3_f32(
    xx: *const f32,
    nxx: u64,
    xy: *const f32,
    nxy: u64,
    xz: *const f32,
    nxz: u64,
    yy: *const f32,
    nyy: u64,
    yz: *const f32,
    nyz: u64,
    zz: *const f32,
    nzz: u64,
    kind: i32,
    k: f32,
    dst: *mut f32,
    len: u64,
) -> i32 {
    status(|| {
        let mode = match kind {
            0 => TensorResponse::Harris(k),
            1 => TensorResponse::Forstner,
            _ => return Err(INVALID),
        };
        if [nxx, nxy, nxz, nyy, nyz, nzz] != [len; 6] {
            return Err(INVALID);
        }
        let n = size(len)?;
        if n == 0 {
            return Ok(());
        }
        let target = range(dst, n)?;
        // SAFETY: read checks each caller-owned input against the output.
        let input = |p| unsafe { read(p, n, &target) };
        let components = [
            input(xx)?,
            input(xy)?,
            input(xz)?,
            input(yy)?,
            input(yz)?,
            input(zz)?,
        ];
        let out = unsafe { slice::from_raw_parts_mut(dst, n) };
        tensor_response3_into(components, mode, out).map_err(|_| INVALID)
    })
}

/// # Safety
/// Keep all planes initialized and stable and both outputs writable and exclusive.
/// The indices span must be initialized.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_strict_maxima_plane_f32(
    h: u64,
    w: u64,
    previous: *const f32,
    np: u64,
    center: *const f32,
    nc: u64,
    next: *const f32,
    nn: u64,
    threshold: f64,
    indices: *mut i32,
    capacity: u64,
    count: *mut u64,
) -> i32 {
    status(|| {
        let n = h.checked_mul(w).ok_or(INVALID)?;
        if [np, nc, nn] != [n; 3] || n == 0 || n - 1 > i32::MAX as u64 {
            return Err(INVALID);
        }
        let area = size(n)?;
        let result = range(count, 1)?;
        let cap = size(capacity)?;
        let target = if cap == 0 {
            result.clone()
        } else {
            let target = range(indices, cap)?;
            separate(&target, &result)?;
            target
        };
        let plane = |p| {
            separate(&range(p, area)?, &result)?;
            // SAFETY: the caller keeps the initialized planes alive.
            unsafe { read(p, area, &target) }
        };
        let inputs = [plane(previous)?, plane(center)?, plane(next)?];
        // SAFETY: all nonempty output ranges are exclusive and aligned.
        let out = if cap == 0 {
            &mut [][..]
        } else {
            unsafe { slice::from_raw_parts_mut(indices, cap) }
        };
        let found = strict_maxima_plane_into([size(h)?, size(w)?], inputs, threshold, out)
            .map_err(|_| INVALID)?;
        unsafe {
            count.write(found as u64);
        }
        Ok(())
    })
}
