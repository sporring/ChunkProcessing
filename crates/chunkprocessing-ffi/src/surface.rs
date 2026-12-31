use super::*;
use chunkprocessing::{
    geometry::{self, SurfaceArea},
    Point3, Triangle,
};
use std::ffi::c_void;

/// # Safety
/// Keep the two XYZ origins, active typed input planes, initialized triangle
/// destination and two writable progress entries live throughout this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_marching_tetrahedra_plane(
    kind: u64,
    height: u64,
    width: u64,
    lower: *const c_void,
    nl: u64,
    upper: *const c_void,
    nu: u64,
    origins: *const Point3<f64>,
    iso: f64,
    first_cell: u64,
    dst: *mut Triangle<f64>,
    capacity: u64,
    progress: *mut u64,
) -> i32 {
    // SAFETY: this entry supplies two origins and allows an exterior plane.
    unsafe {
        surface_batch(
            kind, height, width, lower, nl, upper, nu, origins, iso, first_cell, dst, capacity,
            progress, None,
        )
    }
}

/// # Safety
/// Keep the single XYZ origin, both active typed planes, initialized
/// output and two writable progress entries live throughout this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_surface_plane(
    kind: u64,
    height: u64,
    width: u64,
    lower: *const c_void,
    nl: u64,
    upper: *const c_void,
    nu: u64,
    origins: *const Point3<f64>,
    iso: f64,
    mode: u64,
    first_cell: u64,
    dst: *mut Triangle<f64>,
    capacity: u64,
    progress: *mut u64,
) -> i32 {
    // SAFETY: this entry supplies a single origin and two actual image planes.
    unsafe {
        surface_batch(
            kind,
            height,
            width,
            lower,
            nl,
            upper,
            nu,
            origins,
            iso,
            first_cell,
            dst,
            capacity,
            progress,
            Some(mode),
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn surface_batch(
    kind: u64,
    height: u64,
    width: u64,
    lower: *const c_void,
    nl: u64,
    upper: *const c_void,
    nu: u64,
    origins: *const Point3<f64>,
    iso: f64,
    first_cell: u64,
    dst: *mut Triangle<f64>,
    capacity: u64,
    progress: *mut u64,
    mode: Option<u64>,
) -> i32 {
    status(|| {
        let shape = Shape::new([height, width]).map_err(|_| INVALID)?;
        let area = shape.elements().map_err(|_| INVALID)?;
        let cap = size(capacity)?;
        let first = size(first_cell)?;
        let output = range(dst, cap)?;
        let state = range(progress, 2)?;
        separate(&state, &output)?;
        let origin_count = if mode.is_some() { 1 } else { 2 };
        separate(&range(origins, origin_count)?, &state)?;
        // SAFETY: origins are live, initialized and disjoint from both outputs.
        let origins = unsafe { read(origins, origin_count, &output)? };

        macro_rules! run {
            ($t:ty) => {{
                let plane = |p: *const c_void, n: u64| {
                    if n == 0 {
                        return Ok(None);
                    }
                    if size(n)? != area {
                        return Err(INVALID);
                    }
                    let p = p.cast::<$t>();
                    separate(&range(p, area)?, &state)?;
                    // SAFETY: the caller provides a range of the indicated
                    // type. Check alignment and both outputs before borrowing.
                    let data = unsafe { read(p, area, &output)? };
                    View::new(data, shape).map(Some).map_err(|_| INVALID)
                };
                let pair = [plane(lower, nl)?, plane(upper, nu)?];
                // SAFETY: output is initialized, exclusive and disjoint from all inputs.
                let out = unsafe { slice::from_raw_parts_mut(dst, cap) };
                if let Some(mode) = mode {
                    use geometry::SurfaceFace::*;
                    let pair = [pair[0].ok_or(INVALID)?, pair[1].ok_or(INVALID)?];
                    if mode == 0 {
                        geometry::marching_tetrahedra_plane_into(pair, origins[0], iso, first, out)
                    } else {
                        let face = match mode {
                            1 => MinX,
                            2 => MaxX,
                            3 => MinY,
                            4 => MaxY,
                            5 => MinZ,
                            6 => MaxZ,
                            _ => return Err(INVALID),
                        };
                        geometry::surface_caps_plane_into(pair, origins[0], iso, face, first, out)
                    }
                } else {
                    geometry::marching_tetrahedra_padded_plane_into(
                        pair,
                        [origins[0], origins[1]],
                        iso,
                        first,
                        out,
                    )
                }
            }};
        }
        let batch = match kind {
            1 => run!(u8),
            2 => run!(i8),
            3 => run!(u16),
            4 => run!(i16),
            5 => run!(u32),
            6 => run!(i32),
            7 => run!(f32),
            8 => run!(f64),
            _ => return Err(INVALID),
        }
        .map_err(|_| INVALID)?;
        // SAFETY: checked two exclusive progress slots above.
        unsafe {
            progress.write(batch.written as u64);
            progress
                .add(1)
                .write(batch.next_cell.map_or(u64::MAX, |i| i as u64));
        }
        Ok(())
    })
}

/// # Safety
/// Supply initialized triangles for nonzero count and a live exclusive output.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_surface_area(
    triangles: *const Triangle<f64>,
    count: u64,
    x: f64,
    y: f64,
    z: f64,
    area: *mut f64,
) -> i32 {
    status(|| {
        let output = range(area, 1)?;
        let data = if count == 0 {
            &[][..]
        } else {
            // SAFETY: read checks input alignment and output separation.
            unsafe { read(triangles, size(count)?, &output)? }
        };
        let sum = data.surface_area([x, y, z]).map_err(|_| INVALID)?;
        // SAFETY: validated exclusive scalar output.
        unsafe {
            area.write(sum);
        }
        Ok(())
    })
}
