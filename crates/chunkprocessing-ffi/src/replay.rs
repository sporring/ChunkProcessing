//! Two writable spans for equalization. Validate every pair before borrowing.
use super::*;
use chunkprocessing::{
    noise,
    statistics::{empty_span, HistogramView},
};

fn failure(error: chunkprocessing::ImageError) -> i32 {
    match error {
        chunkprocessing::ImageError::Overflow => OVERFLOW,
        _ => INVALID,
    }
}

// SAFETY: caller provides initialized readable memory for the call duration.
unsafe fn input<'a, T>(
    ptr: *const T,
    len: u64,
    a: &Range<usize>,
    b: &Range<usize>,
) -> Result<&'a [T], i32> {
    let n = size(len)?;
    let bytes = range(ptr, n)?;
    separate(&bytes, a)?;
    separate(&bytes, b)?;
    // SAFETY: address, size, alignment and disjointness checked above.
    Ok(unsafe { slice::from_raw_parts(ptr, n) })
}

/// # Safety
/// Keep counts live and immutable, prefix and rank initialized and exclusive.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_prepare_equalization(
    counts: *const u64,
    n: u64,
    prefix: *mut u64,
    np: u64,
    rank: *mut u64,
    nr: u64,
) -> i32 {
    status(|| {
        let (np, nr) = (size(np)?, size(nr)?);
        let a = range(prefix, np)?;
        let b = range(rank, nr)?;
        separate(&a, &b)?;
        // SAFETY: input checks both ranges before either output is borrowed.
        unsafe {
            let counts = input(counts, n, &a, &b)?;
            HistogramView::integer(0, counts)
                .map_err(failure)?
                .prepare_equalization(
                    slice::from_raw_parts_mut(prefix, np),
                    slice::from_raw_parts_mut(rank, nr),
                )
                .map_err(failure)
        }
    })
}

// Dense layouts derive the first bin from the destination type.
// Explicit buffers retain their native key type or Float64 left edges.
macro_rules! histogram {
    ($t:ty, $counts:expr) => {
        HistogramView::dense::<$t>($counts)
    };
    ($t:ty, $counts:expr, $keys:expr) => {
        HistogramView::explicit($keys, $counts)
    };
}

macro_rules! equalize {
    ($name:ident, $t:ty, $op:ident $(, $keys:ident:$k:ty)?) => {
        /// # Safety
        /// Keep all spans live and initialized. The rank and destination
        /// spans must be exclusively writable for this synchronous call.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            src: *const $t, n: u64,
            $($keys: *const $k, nkeys: u64,)?
            counts: *const u64, nc: u64,
            prefix: *const u64, np: u64,
            rank: *mut u64, nr: u64,
            dst: *mut $t, len: u64,
        ) -> i32 {
            status(|| {
                let (nr, len) = (size(nr)?, size(len)?);
                if size(n)? != len { return Err(INVALID); }
                // Only dense replay permits empty pixel spans.
                $(if len == 0 || $keys.is_null() { return Err(INVALID); })?
                let a = range(rank, nr)?;
                let b = if len == 0 { 0..0 } else { range(dst, len)? };
                separate(&a, &b)?;
                // SAFETY: inputs check both ranges before forming mutable slices.
                unsafe {
                    let x = if len == 0 { &[][..] } else { input(src, n, &a, &b)? };
                    $(let $keys = input($keys, nkeys, &a, &b)?;)?
                    let counts = input(counts, nc, &a, &b)?;
                    let prefix = input(prefix, np, &a, &b)?;
                    let hist = histogram!($t,counts $(,$keys)?).map_err(failure)?;
                    let rank = slice::from_raw_parts_mut(rank, nr);
                    if len == 0 {
                        return empty_span::validate(counts, prefix, rank).map_err(failure);
                    }
                    let shape = Shape::new([n]).map_err(failure)?;
                    hist.$op(
                        View::new(x, shape).map_err(failure)?, prefix, rank,
                        ViewMut::new(slice::from_raw_parts_mut(dst, len), shape).map_err(failure)?,
                    ).map_err(failure)
                }
            })
        }
    };
}

macro_rules! prepared_dense {
    ($name:ident,$t:ty) => {
        #[no_mangle]
        pub(crate) unsafe extern "C" fn $name(
            src: *const $t,
            n: u64,
            prefix: *const u64,
            np: u64,
            rank: *mut u64,
            nr: u64,
            dst: *mut $t,
            len: u64,
        ) -> i32 {
            status(|| {
                if n != len {
                    return Err(INVALID);
                }
                let (len, nr) = (size(len)?, size(nr)?);
                let a = range(rank, nr)?;
                let b = if len == 0 { 0..0 } else { range(dst, len)? };
                separate(&a, &b)?;
                // SAFETY: caller supplies live storage. Validate readable and
                // writable ranges before taking exclusive state and output.
                unsafe {
                    let p = input(prefix, np, &a, &b)?;
                    if len == 0 {
                        return empty_span::prepared_total::<$t>(
                            p,
                            slice::from_raw_parts(rank, nr),
                        )
                        .map(|_| ())
                        .map_err(failure);
                    }
                    let shape = Shape::new([n]).map_err(failure)?;
                    let x = View::new(input(src, n, &a, &b)?, shape).map_err(failure)?;
                    let r = slice::from_raw_parts_mut(rank, nr);
                    let y = ViewMut::new(slice::from_raw_parts_mut(dst, len), shape)
                        .map_err(failure)?;
                    HistogramView::equalize_prepared_dense_into(x, p, r, y).map_err(failure)
                }
            })
        }
    };
}

macro_rules! noise_span {
    ($name:ident, $t:ty, $op:ident, $($param:ident),+) => {
        /// # Safety
        /// Provide initialized readable source and exclusive writable output.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            src: *const $t, n: u64, $($param: f64,)+
            seed: u64, first: u64, dst: *mut $t, len: u64,
        ) -> i32 {
            status(|| {
                if n != len {
                    return Err(INVALID);
                }
                let mut rng = noise::RandomGenerator::seeded_at(seed, first);
                if n == 0 {
                    return rng.$op::<$t>(&[], $($param,)+ &mut []).map_err(failure);
                }
                let len = size(len)?;
                let output = range(dst, len)?;
                // SAFETY: check the source against the validated destination first.
                unsafe {
                    let x = read(src, len, &output)?;
                    let y = slice::from_raw_parts_mut(dst, len);
                    rng.$op(x, $($param,)+ y).map_err(failure)
                }
            })
        }
    };
}
include!("replay_exports.rs");
