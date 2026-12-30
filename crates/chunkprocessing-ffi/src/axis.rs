//! Axis passes share the fixed-plane arithmetic and validate axis-specific support.
use super::*;
use chunkprocessing::{convolution::required_z_planes, convolve_axis_plane_into, Axis};

fn axis(code: i32) -> Result<Axis, i32> {
    match code {
        0 => Ok(Axis::X),
        1 => Ok(Axis::Y),
        2 => Ok(Axis::Z),
        _ => Err(INVALID),
    }
}

/// # Safety
/// Caller provides a writable pair of u64 values (first, count).
#[no_mangle]
pub unsafe extern "C" fn cp_v1_axis_range(
    depth: u64,
    z: u64,
    code: i32,
    count: u64,
    pair: *mut u64,
) -> i32 {
    status(|| {
        range(pair, 2)?;
        let r = required_z_planes(size(depth)?, size(z)?, axis(code)?, size(count)?)
            .map_err(|_| INVALID)?;
        // SAFETY: active output length is fixed and checked.
        unsafe {
            pair.cast::<[u64; 2]>()
                .write([r.start as u64, r.len() as u64]);
        }
        Ok(())
    })
}

macro_rules! axis_export {
    ($name:ident,$ty:ty) => {
        /// # Safety
        /// Keep all descriptors and samples readable and stable through
        /// return. The output must be writable and exclusive.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            depth: u64,
            height: u64,
            width: u64,
            z: u64,
            planes: *const Plane<$ty>,
            count: u64,
            code: i32,
            taps: *const f32,
            n: u64,
            dst: *mut $ty,
            len: u64,
        ) -> i32 {
            status(|| {
                let axis = axis(code)?;
                required_z_planes(size(depth)?, size(z)?, axis, size(n)?).map_err(|_| INVALID)?;
                let kernel = match axis {
                    Axis::X => [1, 1, n],
                    Axis::Y => [1, n, 1],
                    Axis::Z => [n, 1, 1],
                };
                // SAFETY: shared plane validation checks the entire table,
                // lengths, alignment and destination overlap before execution.
                unsafe {
                    convolve(
                        [depth, height, width],
                        z,
                        (planes, count),
                        kernel,
                        (taps, n),
                        (dst, len),
                        |src, z, _, taps, out| convolve_axis_plane_into(src, z, axis, taps, out),
                    )
                }
            })
        }
    };
}
axis_export!(cp_v1_convolve_axis_f32, f32);
axis_export!(cp_v1_convolve_axis_u8, u8);
axis_export!(cp_v1_convolve_axis_i8, i8);
axis_export!(cp_v1_convolve_axis_u16, u16);
axis_export!(cp_v1_convolve_axis_i16, i16);
axis_export!(cp_v1_convolve_axis_i32, i32);

/// Plan once at stage construction. Null taps and zero length query support.
///
/// # Safety
/// Caller provides three writable u64 values and, for an active fill,
/// a separate writable buffer of exactly the reported number of floats.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_plan_gaussian_axis(
    sigma: f64,
    has_window: u8,
    window_size: u32,
    taps: *mut f32,
    len: u64,
    info: *mut u64,
) -> i32 {
    status(|| {
        let width = match (has_window, window_size) {
            (0, 0) => None,
            (1, w) => Some(w),
            _ => return Err(INVALID),
        };
        let pass = chunkprocessing::GaussianPass::new(sigma, width).map_err(|_| INVALID)?;
        let metadata = range(info, 3)?;
        if !taps.is_null() || len != 0 {
            let n = size(len)?;
            if n != pass.tap_count() {
                return Err(INVALID);
            }
            disjoint(&[metadata, range(taps, n)?])?;
            // SAFETY: range, alignment and disjointness checked above.
            let dst = unsafe { slice::from_raw_parts_mut(taps, n) };
            pass.write_taps(dst).map_err(|_| INVALID)?;
        }
        // SAFETY: caller provides a validated, exclusive three-value output.
        unsafe {
            info.cast::<[u64; 3]>().write([
                u64::from(pass.is_identity()),
                pass.radius() as u64,
                pass.tap_count() as u64,
            ]);
        }
        Ok(())
    })
}

/// # Safety
/// Provide initialized active spans and a disjoint writable destination.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_convolve_xy_f32(
    h: u64,
    w: u64,
    src: *const f32,
    n: u64,
    code: i32,
    taps: *const f32,
    nt: u64,
    boundary: i32,
    dst: *mut f32,
    len: u64,
) -> i32 {
    use chunkprocessing::{convolve_xy_plane_into, Boundary};
    status(|| {
        let edge = match boundary {
            0 => Boundary::default(),
            1 => Boundary::Nearest,
            _ => return Err(INVALID),
        };
        if n != len || h.checked_mul(w) != Some(len) {
            return Err(INVALID);
        }
        let area = size(n)?;
        let target = range(dst, area)?;
        // SAFETY: checked alignment and both input ranges before mutable access.
        let input = unsafe { read(src, area, &target)? };
        let weights = unsafe { read(taps, size(nt)?, &target)? };
        let out = unsafe { slice::from_raw_parts_mut(dst, area) };
        let shape = Shape::new([h, w]).map_err(|_| INVALID)?;
        convolve_xy_plane_into(
            View::new(input, shape).map_err(|_| INVALID)?,
            axis(code)?,
            weights,
            edge,
            ViewMut::new(out, shape).map_err(|_| INVALID)?,
        )
        .map_err(|_| INVALID)
    })
}
