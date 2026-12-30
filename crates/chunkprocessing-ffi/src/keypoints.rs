use super::*;
use chunkprocessing::{
    derivatives::{
        forstner_response3_into, harris_response3_into, hessian_response3_into, HessianResponse,
    },
    geometry::{fast_extrema_plane_into, scale_extrema_plane_into, CriticalKind},
};

// SAFETY: caller provides live input arrays and an exclusive initialized output.
unsafe fn response(
    inputs: [(*const f32, u64); 6],
    dst: *mut f32,
    len: u64,
    apply: impl FnOnce(SymmetricMatrix3<&[f32]>, &mut [f32]) -> Result<(), chunkprocessing::ImageError>,
) -> Result<(), i32> {
    if inputs.iter().any(|&(_, n)| n != len) {
        return Err(INVALID);
    }
    let n = size(len)?;
    if n == 0 {
        return apply(SymmetricMatrix3::from_array([&[]; 6]), &mut []).map_err(|_| INVALID);
    }
    let target = range(dst, n)?;
    let mut components = [&[][..]; 6];
    for (v, (p, _)) in components.iter_mut().zip(inputs) {
        *v = unsafe { read(p, n, &target)? };
    }
    // SAFETY: all input ranges have been validated against the output.
    apply(SymmetricMatrix3::from_array(components), unsafe {
        slice::from_raw_parts_mut(dst, n)
    })
    .map_err(|_| INVALID)
}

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
        if !matches!(kind, 0 | 1) {
            return Err(INVALID);
        }
        unsafe {
            response(
                [
                    (xx, nxx),
                    (xy, nxy),
                    (xz, nxz),
                    (yy, nyy),
                    (yz, nyz),
                    (zz, nzz),
                ],
                dst,
                len,
                |a, b| {
                    if kind == 0 {
                        harris_response3_into(a, k, b)
                    } else {
                        forstner_response3_into(a, b)
                    }
                },
            )
        }
    })
}

/// # Safety
/// Keep the six initialized inputs live and the initialized output exclusive for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_hessian_response3_f32(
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
    sigma: f64,
    dst: *mut f32,
    len: u64,
) -> i32 {
    status(|| {
        let mode = match kind {
            0 => HessianResponse::Blob,
            1 => HessianResponse::Tube,
            2 => HessianResponse::Sheet,
            _ => return Err(INVALID),
        };
        unsafe {
            response(
                [
                    (xx, nxx),
                    (xy, nxy),
                    (xz, nxz),
                    (yy, nyy),
                    (yz, nyz),
                    (zz, nzz),
                ],
                dst,
                len,
                |a, b| hessian_response3_into(a, mode, sigma, b),
            )
        }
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
        let found = fast_extrema_plane_into(
            inputs,
            Shape::new([h, w]).map_err(|_| INVALID)?,
            CriticalKind::Maximum,
            threshold,
            out,
        )
        .map_err(|_| INVALID)?;
        unsafe {
            count.write(found as u64);
        }
        Ok(())
    })
}

/// # Safety
/// Keep the table and every named plane live and immutable, indices
/// initialized, and both output ranges exclusive throughout the call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_strict_scale_extrema_plane_f32(
    h: u64,
    w: u64,
    src: *const Plane<f32>,
    n: u64,
    mask: u8,
    contrast: f64,
    indices: *mut i32,
    capacity: u64,
    count: *mut u64,
) -> i32 {
    status(|| {
        let area = h.checked_mul(w).ok_or(INVALID)?;
        if area == 0
            || area - 1 > i32::MAX as u64
            || !(1..=3).contains(&mask)
            || n != if mask == 3 { 9 } else { 6 }
        {
            return Err(INVALID);
        }
        let result = range(count, 1)?;
        let cap = size(capacity)?;
        let target = if cap == 0 {
            result.clone()
        } else {
            let target = range(indices, cap)?;
            separate(&target, &result)?;
            target
        };
        separate(&range(src, size(n)?)?, &result)?;
        // SAFETY: table is immutable and separate from both outputs.
        let table = unsafe { read(src, size(n)?, &target)? };
        let mut scales = [[&[][..]; 3]; 3];
        let first = usize::from(mask & 1 == 0);
        for (i, p) in table.iter().enumerate() {
            if p.len != area || table[0].z.checked_add((i % 3) as u64) != Some(p.z) {
                return Err(INVALID);
            }
            separate(&range(p.data, size(area)?)?, &result)?;
            // SAFETY: check the whole active input against both outputs.
            scales[first + i / 3][i % 3] = unsafe { read(p.data, size(area)?, &target)? };
        }
        let out = if cap == 0 {
            &mut [][..]
        } else {
            unsafe { slice::from_raw_parts_mut(indices, cap) }
        };
        let found = scale_extrema_plane_into(
            (mask & 1 != 0).then_some(scales[0]),
            scales[1],
            (mask & 2 != 0).then_some(scales[2]),
            Shape::new([h, w]).map_err(|_| INVALID)?,
            contrast,
            out,
        )
        .map_err(|_| INVALID)?;
        unsafe {
            count.write(found as u64);
        }
        Ok(())
    })
}
