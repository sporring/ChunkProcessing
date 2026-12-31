//! Borrowed geometry buffers. All geometric predicates and solves live in the Rust core.
use super::*;
use chunkprocessing::{
    geometry::{self, CriticalPoint},
    linear_algebra::Transform,
    Line, Matrix3, Point2, Point3, Triangle,
};
use std::ffi::c_void;

/// Native output record. Unlike the Rust enum, every UInt64 bit pattern
/// in a destination buffer is valid before initialization.
#[repr(C)]
pub struct CriticalRecord {
    position: Point3<f64>,
    eigenvalues: [f64; 3],
    pub(super) kind: u64,
}

impl From<CriticalPoint> for CriticalRecord {
    fn from(p: CriticalPoint) -> Self {
        Self {
            position: p.position,
            eigenvalues: p.eigenvalues,
            kind: p.kind as u64,
        }
    }
}

/// # Safety
/// Keep the initialized descriptors and samples live. Supply writable
/// records and two progress slots, or a point and six writable doubles.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_stationary(
    kind: u64,
    d: u64,
    h: u64,
    w: u64,
    table: *const c_void,
    count: u64,
    first: u64,
    point: *const Point3<f64>,
    out: *mut c_void,
    capacity: u64,
    progress: *mut u64,
) -> i32 {
    status(|| {
        let shape = Shape::new([d, h, w]).map_err(|_| INVALID)?;
        let n = size(count)?;
        if n != 1 && n != 4 {
            return Err(INVALID);
        }
        let dense = n == 1;
        let len = if dense {
            shape.elements()
        } else {
            Shape::new([h, w]).map_err(|_| INVALID)?.elements()
        }
        .map_err(|_| INVALID)?;
        let cap = size(capacity)?;
        let first = size(first)?;
        let sampling = !point.is_null();
        let dst = if sampling {
            if cap != 6 || first != 0 {
                return Err(INVALID);
            }
            range(out.cast::<f64>(), 6)?
        } else {
            range(out.cast::<CriticalRecord>(), cap)?
        };
        let state = if sampling { 0..0 } else { range(progress, 2)? };
        separate(&dst, &state)?;
        let outputs = [dst, state];
        macro_rules! run {
            ($t:ty) => {{
                let entries = table.cast::<Plane<$t>>();
                range(entries, n)?;
                // SAFETY: the live descriptor table has been checked for size and alignment.
                let start = if dense { 0 } else { unsafe { (*entries).z } };
                // SAFETY: checked_planes rejects overlap with every writable span.
                let planes = unsafe { checked_planes(entries, n, start, len, &outputs)? };
                let volume = || View::new(planes[0].as_ref(), shape);
                let base = size(start)?;
                let window = || PlaneWindow::from_owners(shape, base, planes);
                if sampling {
                    // SAFETY: point is a live XYZ triple, checked disjoint from the destination.
                    let p = unsafe { read(point, 1, &outputs[0])? }[0];
                    // SAFETY: six checked, disjoint Float64 slots.
                    let dst = unsafe { &mut *out.cast::<[f64; 6]>() };
                    if dense {
                        volume().and_then(|v| v.hessian_at_into(p, dst))
                    } else {
                        window().and_then(|v| v.hessian_plane_at_into(p, dst))
                    }
                    .map_err(|_| INVALID)?;
                } else {
                    // SAFETY: all input and output ranges were checked above.
                    let records =
                        unsafe { slice::from_raw_parts_mut(out.cast::<CriticalRecord>(), cap) };
                    let b = if dense {
                        volume().and_then(|v| v.extrema_into(first, records))
                    } else {
                        window().and_then(|v| v.extrema_plane_into(base + 1, first, records))
                    }
                    .map_err(|_| INVALID)?;
                    // SAFETY: progress has two disjoint writable slots.
                    unsafe {
                        progress
                            .cast::<[u64; 2]>()
                            .write([b.written as u64, b.next_cell.map_or(u64::MAX, |i| i as u64)])
                    };
                }
            }};
        }
        match kind {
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
        Ok(())
    })
}

/// # Safety
/// Keep both primitive lists live and initialized. The exclusive destination
/// and progress arrays must have the declared capacities.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_intersections(
    mode: u64,
    a: *const c_void,
    na: u64,
    b: *const c_void,
    nb: u64,
    first: u64,
    out: *mut c_void,
    capacity: u64,
    progress: *mut u64,
) -> i32 {
    status(|| {
        let (na, nb, cap) = (size(na)?, size(nb)?, size(capacity)?);
        let first = size(first)?;
        let state = range(progress, 2)?;
        macro_rules! apply {
            ($left:ty,$right:ty,$result:ty,$op:path) => {{
                let ptr = out.cast::<$result>();
                let dst = range(ptr, cap)?;
                separate(&dst, &state)?;
                macro_rules! input {
                    ($p:ident,$n:ident,$t:ty) => {{
                        let p = $p.cast::<$t>();
                        if $n == 0 {
                            &[][..]
                        } else {
                            separate(&range(p, $n)?, &state)?;
                            // SAFETY: the caller keeps the initialized, disjoint input live.
                            unsafe { read(p, $n, &dst)? }
                        }
                    }};
                }
                let left = input!(a, na, $left);
                let right = input!(b, nb, $right);
                // SAFETY: checked alignment, capacity and separation from inputs and progress.
                let output = unsafe { slice::from_raw_parts_mut(ptr, cap) };
                $op(left, right, first, output).map_err(|_| INVALID)?
            }};
        }
        let batch = match mode {
            1 => apply!(
                Line<Point2<f64>>,
                Line<Point2<f64>>,
                Point2<f64>,
                geometry::intersect_lines_into
            ),
            2 => apply!(
                Line<Point3<f64>>,
                Triangle<f64>,
                Point3<f64>,
                geometry::intersect_line_surface_into
            ),
            3 => apply!(
                Triangle<f64>,
                Triangle<f64>,
                Line<Point3<f64>>,
                geometry::intersect_surfaces_into
            ),
            _ => return Err(INVALID),
        };
        // SAFETY: checked two slots disjoint from both lists and output.
        unsafe {
            progress.cast::<[u64; 2]>().write([
                batch.written as u64,
                batch.next_pair.map_or(u64::MAX, |i| i as u64),
            ])
        };
        Ok(())
    })
}

/// # Safety
/// Supply initialized exclusive XY or XYZ vertices and live affine rows.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_transform_points(
    dim: u64,
    points: *mut f64,
    n: u64,
    rows: *const f64,
    len: u64,
) -> i32 {
    status(|| {
        let n = size(n)?;
        if !matches!(dim, 2 | 3) || len != dim * (dim + 1) {
            return Err(INVALID);
        }
        let output = if n == 0 {
            0..0
        } else {
            range(points, n.checked_mul(size(dim)?).ok_or(INVALID)?)?
        };
        // SAFETY: validate rows and read only across their declared length.
        let m = unsafe { read(rows, size(len)?, &output)? };
        if m.iter().any(|v| !v.is_finite()) {
            return Err(INVALID);
        }
        if n == 0 {
            return Ok(());
        }
        // SAFETY: repr(C) points contain only consecutive doubles. Both ranges checked.
        unsafe {
            if dim == 2 {
                slice::from_raw_parts_mut(points.cast::<Point2<f64>>(), n)
                    .transform_in_place(*rows.cast::<[[f64; 3]; 2]>());
            } else {
                slice::from_raw_parts_mut(points.cast::<Point3<f64>>(), n)
                    .transform_in_place(*rows.cast::<[[f64; 4]; 3]>());
            }
        }
        Ok(())
    })
}

/// # Safety
/// Supply six upper triangle entries or nine row-major doubles and an exclusive scalar output.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_matrix3(data: *const f64, n: u64, op: u64, out: *mut f64) -> i32 {
    status(|| {
        let dst = range(out, 1)?;
        // SAFETY: checked live matrix storage and output separation.
        let a = unsafe { read(data, size(n)?, &dst)? };
        let m: Matrix3<f64> = match a {
            [a, b, c, d, e, f] => SymmetricMatrix3::from_array([*a, *b, *c, *d, *e, *f]).into(),
            [a, b, c, d, e, f, g, h, i] => Matrix3([[*a, *b, *c], [*d, *e, *f], [*g, *h, *i]]),
            _ => return Err(INVALID),
        };
        let value = match op {
            1 => m.determinant(),
            2 => m.trace(),
            _ => return Err(INVALID),
        };
        // SAFETY: the scalar output is exclusive and live.
        unsafe { out.write(value) };
        Ok(())
    })
}

/// # Safety
/// Keep the declared XY or XYZ endpoint pairs live and the output exclusive.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_length(
    dim: u64,
    lines: *const c_void,
    count: u64,
    x: f64,
    y: f64,
    z: f64,
    length: *mut f64,
) -> i32 {
    use geometry::Length;
    status(|| {
        let output = range(length, 1)?;
        let n = size(count)?;
        macro_rules! measure {
            ($p:ty,$spacing:expr) => {{
                let data = if n == 0 {
                    &[][..]
                } else {
                    // SAFETY: caller provides n live segments. Check ranges and separation.
                    unsafe { read(lines.cast::<Line<$p>>(), n, &output)? }
                };
                data.length($spacing)
            }};
        }
        let sum = match dim {
            2 => measure!(Point2<f64>, [x, y]),
            3 => measure!(Point3<f64>, [x, y, z]),
            _ => return Err(INVALID),
        }
        .map_err(|_| INVALID)?;
        // SAFETY: checked one disjoint writable Float64 slot.
        unsafe { length.write(sum) };
        Ok(())
    })
}
