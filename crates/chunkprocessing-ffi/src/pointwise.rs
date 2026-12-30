//! Active pointwise spans. Only immutable ranges may overlap.
use super::*;
use chunkprocessing::types::{Arithmetic, Operand, Unary};

// SAFETY: caller provides valid, live storage for the active span lengths
// and keeps each input immutable and the destination exclusive during f.
pub(super) unsafe fn unary<T, U>(
    src: *const T,
    n: u64,
    dst: *mut U,
    len: u64,
    f: impl FnOnce(&[T], &mut [U]) -> Result<(), chunkprocessing::ImageError>,
) -> Result<(), i32> {
    if n != len {
        return Err(INVALID);
    }
    let n = size(len)?;
    let output = range(dst, n)?;
    // SAFETY: both ranges checked for valid addresses and disjointness.
    let x = unsafe { read(src, n, &output)? };
    f(x, unsafe { slice::from_raw_parts_mut(dst, n) }).map_err(|_| INVALID)
}

// SAFETY: same ownership contract as unary, for two read-only inputs.
pub(super) unsafe fn pair<T, U>(
    (a, na): (*const T, u64),
    (b, nb): (*const T, u64),
    (dst, len): (*mut U, u64),
    f: impl FnOnce(&[T], &[T], &mut [U]) -> Result<(), chunkprocessing::ImageError>,
) -> Result<(), i32> {
    if na != len || nb != len {
        return Err(INVALID);
    }
    let n = size(len)?;
    let output = range(dst, n)?;
    // SAFETY: reject overlap with either input before borrowing dst.
    let x = unsafe { read(a, n, &output)? };
    let y = unsafe { read(b, n, &output)? };
    f(x, y, unsafe { slice::from_raw_parts_mut(dst, n) }).map_err(|_| INVALID)
}

// The v1 threshold flag and the six .NET Relation codes are independent
// wire formats. Never interpret either as a Rust enum discriminant.
pub(super) fn threshold_comparison(inclusive: u64) -> Result<Comparison, i32> {
    match inclusive {
        0 => Ok(Comparison::Greater),
        1 => Ok(Comparison::GreaterOrEqual),
        _ => Err(INVALID),
    }
}

pub(super) fn pair_comparison(code: i32) -> Result<Comparison, i32> {
    use Comparison::*;
    Ok(match code {
        0 => Equal,
        1 => NotEqual,
        2 => Less,
        3 => LessOrEqual,
        4 => Greater,
        5 => GreaterOrEqual,
        _ => return Err(INVALID),
    })
}

fn arithmetic(op: i32) -> Result<Arithmetic, i32> {
    use Arithmetic::*;
    Ok(match op {
        0 => Add,
        1 => Subtract,
        2 => Multiply,
        3 => DivideIeee,
        4 => MinimumRight,
        5 => MaximumRight,
        _ => return Err(INVALID),
    })
}

/// # Safety
/// Provide live, readable inputs and an exclusive writable destination.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_arithmetic_f32(
    op: i32,
    a: *const f32,
    na: u64,
    b: *const f32,
    nb: u64,
    dst: *mut f32,
    len: u64,
) -> i32 {
    status(|| {
        let op = arithmetic(op)?;
        // SAFETY: pair validates the supplied spans.
        unsafe {
            pair((a, na), (b, nb), (dst, len), |a, b, out| {
                let shape = Shape::new([len])?;
                View::new(a, shape)?.arithmetic_into(
                    View::new(b, shape)?,
                    op,
                    ViewMut::new(out, shape)?,
                )
            })
        }
    })
}

/// # Safety
/// Provide live, readable input and an exclusive writable destination.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_scalar_f32(
    op: i32,
    left: i32,
    value: f32,
    src: *const f32,
    n: u64,
    dst: *mut f32,
    len: u64,
) -> i32 {
    status(|| {
        let op = arithmetic(op)?;
        if !matches!(left, 0 | 1) {
            return Err(INVALID);
        }
        // SAFETY: unary validates the supplied spans.
        unsafe {
            unary(src, n, dst, len, |a, out| {
                let shape = Shape::new([len])?;
                let src = View::new(a, shape)?;
                let dst = ViewMut::new(out, shape)?;
                if left == 1 {
                    Operand::Scalar(value).arithmetic_into(src, op, dst)
                } else {
                    src.arithmetic_into(value, op, dst)
                }
            })
        }
    })
}

/// # Safety
/// Provide live, readable input and an exclusive writable destination.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_unary_f32(
    op: i32,
    src: *const f32,
    n: u64,
    p: f32,
    q: f32,
    dst: *mut f32,
    len: u64,
) -> i32 {
    status(|| {
        use Unary::*;
        let op = match op {
            0 => Some(Abs),
            1 => Some(Square),
            2 => Some(Sqrt),
            3 => Some(Log),
            4 => Some(ShiftScale(p, q)),
            // Clamp is a separate View method. The strict v1 route checks
            // the interval before passing it to the shared kernel.
            5 if p.is_finite() && q.is_finite() && p <= q => None,
            _ => return Err(INVALID),
        };
        // SAFETY: unary validates the supplied spans.
        unsafe {
            unary(src, n, dst, len, |a, out| {
                let shape = Shape::new([len])?;
                let src = View::new(a, shape)?;
                let dst = ViewMut::new(out, shape)?;
                match op {
                    Some(op) => src.unary_into(op, dst),
                    None => src.clamp_into([p, q], dst),
                }
            })
        }
    })
}

/// # Safety
/// Provide a live immutable input and exclusive destination for nonempty spans.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_clamp_extended_f32(
    src: *const f32,
    n: u64,
    lo: f32,
    hi: f32,
    dst: *mut f32,
    len: u64,
) -> i32 {
    if n == 0 && len == 0 {
        return OK;
    }
    status(|| {
        // SAFETY: unary checks lengths, alignment and disjointness before borrowing.
        unsafe {
            unary(src, n, dst, len, |a, out| {
                let shape = Shape::new([len])?;
                View::new(a, shape)?.clamp_into([lo, hi], ViewMut::new(out, shape)?)
            })
        }
    })
}

macro_rules! compare {
    ($name:ident,$t:ty) => {
        /// # Safety
        /// Provide live, readable inputs and an exclusive writable destination.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            op: i32,
            a: *const $t,
            na: u64,
            b: *const $t,
            nb: u64,
            dst: *mut u8,
            len: u64,
        ) -> i32 {
            status(|| {
                let rel = pair_comparison(op)?;
                if na == 0 && nb == 0 && len == 0 {
                    return Ok(());
                }
                // SAFETY: pair validates the supplied spans.
                unsafe {
                    pair((a, na), (b, nb), (dst, len), |x, y, d| {
                        let shape = Shape::new([len])?;
                        View::new(x, shape)?.compare_into(
                            View::new(y, shape)?,
                            rel,
                            ViewMut::new(d, shape)?,
                        )
                    })
                }
            })
        }
    };
}
compare!(cp_v1_compare_u64, u64);
compare!(cp_v1_compare_i64, i64);
compare!(cp_v1_compare_f32, f32);
compare!(cp_v1_compare_u16, u16);
compare!(cp_v1_compare_u8, u8);

/// # Safety
/// Provide live, readable input and an exclusive writable destination.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_range_f32(
    src: *const f32,
    n: u64,
    lo: f32,
    hi: f32,
    dst: *mut u8,
    len: u64,
) -> i32 {
    // SAFETY: unary validates both supplied spans.
    status(|| unsafe {
        unary(src, n, dst, len, |x, d| {
            let shape = Shape::new([len])?;
            View::new(x, shape)?
                .range_into([lo, hi], chunkprocessing::BinaryViewMut::bytes(d, shape)?)
        })
    })
}

macro_rules! cast {
    ($name:ident,$t:ty,$u:ty) => {
        /// # Safety
        /// Provide live, readable input and an exclusive writable destination.
        #[no_mangle]
        pub unsafe extern "C" fn $name(src: *const $t, n: u64, dst: *mut $u, len: u64) -> i32 {
            // SAFETY: unary validates both supplied spans.
            status(|| unsafe {
                unary(src, n, dst, len, |x, d| {
                    let shape = Shape::new([len])?;
                    View::new(x, shape)?.saturating_cast_into(ViewMut::new(d, shape)?)
                })
            })
        }
    };
}

macro_rules! stretch {
    ($name:ident, $t:ty, $u:ty) => {
        /// # Safety
        /// Provide live, readable input and an exclusive writable destination.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            src: *const $t,
            n: u64,
            lo: f64,
            hi: f64,
            start: f64,
            end: f64,
            dst: *mut $u,
            len: u64,
        ) -> i32 {
            // SAFETY: unary checks sizes, alignment and disjointness.
            status(|| unsafe {
                unary(src, n, dst, len, |x, d| {
                    let shape = Shape::new([len])?;
                    View::new(x, shape)?.stretch_into(
                        [lo, hi],
                        [start, end],
                        ViewMut::new(d, shape)?,
                    )
                })
            })
        }
    };
}

macro_rules! cross3 {
    ($name:ident, $t:ty) => {
        /// # Safety
        /// Supply live, readable inputs and exclusive writable destinations.
        /// Null pointers are permitted when all counts are zero.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            ax: *const $t,
            nax: u64,
            ay: *const $t,
            nay: u64,
            az: *const $t,
            naz: u64,
            bx: *const $t,
            nbx: u64,
            by: *const $t,
            nby: u64,
            bz: *const $t,
            nbz: u64,
            cx: *mut $t,
            ncx: u64,
            cy: *mut $t,
            ncy: u64,
            cz: *mut $t,
            ncz: u64,
        ) -> i32 {
            status(|| {
                if [nay, naz, nbx, nby, nbz, ncx, ncy, ncz] != [nax; 8] {
                    return Err(INVALID);
                }
                let n = size(nax)?;
                if n == 0 {
                    return Ok(());
                }
                let outputs = [range(cx, n)?, range(cy, n)?, range(cz, n)?];
                disjoint(&outputs)?;
                for p in [ax, ay, az, bx, by, bz] {
                    let src = range(p, n)?;
                    for dst in &outputs {
                        separate(&src, dst)?;
                    }
                }
                // SAFETY: all nine ranges checked before borrowing. Only
                // read-only inputs may overlap, and nothing escapes the call.
                unsafe {
                    chunkprocessing::Vector3([ax, ay, az].map(|p| slice::from_raw_parts(p, n)))
                        .cross_fields_into(
                            chunkprocessing::Vector3(
                                [bx, by, bz].map(|p| slice::from_raw_parts(p, n)),
                            ),
                            chunkprocessing::Vector3(
                                [cx, cy, cz].map(|p| slice::from_raw_parts_mut(p, n)),
                            ),
                        )
                }
                .map_err(|_| INVALID)
            })
        }
    };
}
include!("intensity_exports.rs");
