//! Borrowed line windows and color/component spans.
use super::*;
use chunkprocessing::{
    color, linear_algebra, types::Logic, Ball, BallPass, BinaryOp, BinaryPlaneWindow, BinaryView,
    BinaryViewMut, Matrix3, Vector3,
};

const XY_BASE: u8 = 128;

// These binding operations explicitly request the directional algorithm.
pub(super) fn approximate_ball(radius: u32) -> Result<Ball, i32> {
    Ball::new(radius)
        .map(Ball::approximate)
        .map_err(|_| INVALID)
}

/// # Safety
/// Caller provides a writable 13-byte buffer for this call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_binary_plan_xy(radius: u32, dst: *mut u8, len: u64) -> i32 {
    status(|| {
        if len != 13 {
            return Err(INVALID);
        }
        range(dst, 13)?;
        let mut plan = [0u8; 13];
        let lines = approximate_ball(radius)?.xy().decompose();
        for (i, _) in lines.enumerate() {
            plan[0] += 1;
            plan[i + 1] = XY_BASE + i as u8;
        }
        // SAFETY: checked length and caller guarantees exclusive storage.
        unsafe { slice::from_raw_parts_mut(dst, 13) }.copy_from_slice(&plan);
        Ok(())
    })
}

pub(super) fn binary_line(radius: u32, index: u32) -> Result<BallPass, i32> {
    let ball = approximate_ball(radius)?;
    let (ball, i) = match index.checked_sub(u32::from(XY_BASE)) {
        Some(i) => (ball.xy(), i),
        None => (ball, index),
    };
    ball.decompose().nth(i as usize).ok_or(INVALID)
}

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
        for (i, line) in approximate_ball(radius)?.decompose().enumerate() {
            // The longest line has fourteen samples. Query an interior point.
            let r = line
                .input_range(BinaryOp::Dilate, 33, 16)
                .map_err(|_| INVALID)?;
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
        let line = crate::spatial::binary_line(radius, index)?;
        let need = line
            .input_range(op, size(depth)?, size(z)?)
            .map_err(|_| INVALID)?;
        if need.len() != size(count)? || count > 14 || height.checked_mul(width) != Some(len) {
            return Err(INVALID);
        }
        let n = size(len)?;
        let output = range(dst, n)?;
        // SAFETY: validate ordering and disjointness before borrowing the table in place.
        let table = unsafe { checked_planes(planes, need.len(), need.start as u64, n, &[output])? };
        let dims = Shape::new([depth, height, width]).map_err(|_| INVALID)?;
        let src =
            BinaryPlaneWindow::from_byte_owners(dims, need.start, table).map_err(|_| INVALID)?;
        // SAFETY: no active input overlaps this range.
        let out = unsafe { slice::from_raw_parts_mut(dst, n) };
        let plane = Shape::new([height, width]).map_err(|_| INVALID)?;
        let out = BinaryViewMut::bytes(out, plane).map_err(|_| INVALID)?;
        line.apply(src, op, size(z)?, out).map_err(|_| INVALID)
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
        disjoint(&ranges)?;
        // SAFETY: all four ranges checked pairwise above.
        unsafe {
            color::split_rgb_into(
                slice::from_raw_parts(src, size(len)?),
                [r, g, b].map(|p| slice::from_raw_parts_mut(p, n)),
            )
        }
        .map_err(|_| INVALID)
    })
}

macro_rules! components_into {
    ($name:ident,$ty:ty,$func:expr) => {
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
                ($func)(inputs, out).map_err(|_| INVALID)
            })
        }
    };
}
components_into!(cp_v1_rgb_join, u8, color::join_rgb_into);
components_into!(cp_v1_magnitude_f32, f32, |v, d| Vector3(v)
    .magnitude_into(d));
components_into!(cp_v1_squared_magnitude_f32, f32, |v, d| Vector3(v)
    .squared_magnitude_into(d));

/// # Safety
/// Caller provides live immutable input spans and three exclusive destinations.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_project3_f32(
    x: *const f32,
    nx: u64,
    y: *const f32,
    ny: u64,
    z: *const f32,
    nz: u64,
    rows: *const f32,
    nr: u64,
    a: *mut f32,
    na: u64,
    b: *mut f32,
    nb: u64,
    c: *mut f32,
    nc: u64,
) -> i32 {
    status(|| {
        if nr != 9 || [ny, nz, na, nb, nc] != [nx; 5] {
            return Err(INVALID);
        }
        let n = size(nx)?;
        let outputs = [range(a, n)?, range(b, n)?, range(c, n)?];
        disjoint(&outputs)?;
        // Only read-only inputs can alias one another.
        for src in [range(x, n)?, range(y, n)?, range(z, n)?, range(rows, 9)?] {
            if outputs
                .iter()
                .any(|d| d.start < src.end && src.start < d.end)
            {
                return Err(OVERLAP);
            }
        }
        // SAFETY: all seven spans validated before any exclusive borrow.
        unsafe {
            let inputs = [x, y, z].map(|p| slice::from_raw_parts(p, n));
            let basis = rows.cast::<[[f32; 3]; 3]>().read();
            let targets = [a, b, c].map(|p| slice::from_raw_parts_mut(p, n));
            Vector3(inputs).project_into(Matrix3(basis), Vector3(targets))
        }
        .map_err(|_| INVALID)
    })
}

/// # Safety
/// Caller supplies live, read-only byte spans and exclusive output storage.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_logic_u8(
    op: i32,
    a: *const u8,
    na: u64,
    b: *const u8,
    nb: u64,
    dst: *mut u8,
    len: u64,
) -> i32 {
    status(|| {
        let op = match op {
            0 => Logic::And,
            1 => Logic::Or,
            2 => Logic::Xor,
            3 => Logic::Difference,
            _ => return Err(INVALID),
        };
        // SAFETY: pair validates the lengths and excludes writable overlap.
        unsafe {
            pointwise::pair((a, na), (b, nb), (dst, len), |x, y, d| {
                let shape = Shape::new([len])?;
                // This ABI defines Difference on foreground, all other codes on bits.
                if matches!(op, Logic::Difference) {
                    BinaryView::bytes(x, shape)?.logic_into(
                        BinaryView::bytes(y, shape)?,
                        op,
                        BinaryViewMut::bytes(d, shape)?,
                    )
                } else {
                    View::new(x, shape)?.bitwise_into(
                        View::new(y, shape)?,
                        op,
                        ViewMut::new(d, shape)?,
                    )
                }
            })
        }
    })
}

/// # Safety
/// Caller supplies live, read-only input and exclusive output storage.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_not_u8(src: *const u8, count: u64, dst: *mut u8, len: u64) -> i32 {
    status(|| {
        // SAFETY: unary validates the lengths and excludes writable overlap.
        unsafe {
            pointwise::unary(src, count, dst, len, |x, d| {
                let shape = Shape::new([len])?;
                BinaryView::bytes(x, shape)?.not_into(BinaryViewMut::bytes(d, shape)?)
            })
        }
    })
}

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
        let ([red, green, blue], []) = lut.as_chunks::<256>() else {
            return Err(INVALID);
        };
        let b = unsafe { slice::from_raw_parts_mut(dst, n) };
        color::map_rgb_into(a, [red, green, blue], b).map_err(|_| INVALID)
    })
}

/// # Safety
/// Keep the gradient spans live and immutable and the six output spans
/// live and exclusively writable throughout this synchronous call.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_outer_product3_f32(
    gx: *const f32,
    nx: u64,
    gy: *const f32,
    ny: u64,
    gz: *const f32,
    nz: u64,
    xx: *mut f32,
    nxx: u64,
    xy: *mut f32,
    nxy: u64,
    xz: *mut f32,
    nxz: u64,
    yy: *mut f32,
    nyy: u64,
    yz: *mut f32,
    nyz: u64,
    zz: *mut f32,
    nzz: u64,
) -> i32 {
    status(|| {
        if [ny, nz, nxx, nxy, nxz, nyy, nyz, nzz] != [nx; 8] {
            return Err(INVALID);
        }
        let n = size(nx)?;
        let outputs = [
            range(xx, n)?,
            range(xy, n)?,
            range(xz, n)?,
            range(yy, n)?,
            range(yz, n)?,
            range(zz, n)?,
        ];
        disjoint(&outputs)?;
        for input in [gx, gy, gz] {
            let src = range(input, n)?;
            for dst in &outputs {
                separate(&src, dst)?;
            }
        }
        // SAFETY: all nine ranges validated before borrowing. Only immutable
        // inputs can overlap and the call does not retain any borrow.
        unsafe {
            linear_algebra::outer_product3_into(
                Vector3([gx, gy, gz].map(|p| slice::from_raw_parts(p, n))),
                SymmetricMatrix3::from_array(
                    [xx, xy, xz, yy, yz, zz].map(|p| slice::from_raw_parts_mut(p, n)),
                ),
            )
        }
        .map_err(|_| INVALID)
    })
}
