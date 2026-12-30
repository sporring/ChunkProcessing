//! Numeric records only. No retained handles or workspace allocations.
use super::*;
use chunkprocessing::statistics::{self as ops, Moments3, Projection, Statistics};

// SAFETY: identical requirements to read for nonempty spans.
unsafe fn samples<'a, T>(p: *const T, n: u64, out: &Range<usize>) -> Result<&'a [T], i32> {
    if n == 0 {
        return Ok(&[]);
    }
    unsafe { read(p, size(n)?, out) }
}

/// # Safety
/// Caller provides two readable records and one disjoint writable record.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_stats_merge(
    a: *const Statistics,
    b: *const Statistics,
    dst: *mut Statistics,
) -> i32 {
    status(|| {
        let output = range(dst, 1)?;
        // SAFETY: read checks both spans. Only write a fully merged result.
        let mut s = unsafe { read(a, 1, &output)?[0] };
        s.merge(unsafe { read(b, 1, &output)?[0] })
            .map_err(|_| INVALID)?;
        unsafe { dst.write(s) };
        Ok(())
    })
}
macro_rules! histogram {
    ($name:ident,$ty:ty,$operation:ident) => {
        /// # Safety
        /// Caller supplies live samples and an initialized, exclusive bin span.
        #[no_mangle]
        pub unsafe extern "C" fn $name(src: *const $ty, n: u64, bins: *mut u64, len: u64) -> i32 {
            status(|| {
                let len = size(len)?;
                let output = range(bins, len)?;
                // SAFETY: samples validates the input before borrowing bins.
                let a = unsafe { samples(src, n, &output)? };
                let bins = unsafe { slice::from_raw_parts_mut(bins, len) };
                if a.is_empty() {
                    return ops::empty_span::$operation::<$ty>(bins).map_err(|_| INVALID);
                }
                let shape = Shape::new([n]).map_err(|_| INVALID)?;
                View::new(a, shape)
                    .and_then(|v| v.$operation(bins))
                    .map_err(|e| {
                        if e == chunkprocessing::ImageError::Overflow {
                            OVERFLOW
                        } else {
                            INVALID
                        }
                    })
            })
        }
    };
}

/// # Safety
/// Caller keeps counts initialized and writable and partial immutable.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_merge_counts(
    counts: *mut u64,
    len: u64,
    partial: *const u64,
    n: u64,
) -> i32 {
    status(|| {
        let len = size(len)?;
        let output = range(counts, len)?;
        // SAFETY: read rejects overlap before mutable access.
        let a = unsafe { read(partial, size(n)?, &output)? };
        ops::merge_counts_into(a, unsafe { slice::from_raw_parts_mut(counts, len) })
            .map_err(|_| INVALID)
    })
}

/// # Safety
/// Caller supplies one initialized, exclusive record and three live inputs.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_moments3_update(
    state: *mut Moments3,
    x: *const f32,
    nx: u64,
    y: *const f32,
    ny: u64,
    z: *const f32,
    nz: u64,
) -> i32 {
    status(|| {
        let output = range(state, 1)?;
        // SAFETY: all inputs checked against state before borrowing it.
        unsafe {
            let data = [
                samples(x, nx, &output)?,
                samples(y, ny, &output)?,
                samples(z, nz, &output)?,
            ];
            (*state)
                .update(chunkprocessing::Vector3(data))
                .map_err(|_| INVALID)
        }
    })
}

/// # Safety
/// Caller provides a live record and an initialized exclusive output span.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_covariance3(
    state: *const Moments3,
    rows: *mut f64,
    len: u64,
) -> i32 {
    status(|| {
        let len = size(len)?;
        let output = range(rows, len)?;
        // SAFETY: the input record cannot overlap the validated output.
        let state = unsafe { &read(state, 1, &output)?[0] };
        state
            .covariance_into(unsafe { slice::from_raw_parts_mut(rows, len) })
            .map_err(|_| INVALID)
    })
}

macro_rules! typed_reductions {
    ($t:ty, $stats:ident, $project:ident, $binned:ident) => {
        /// # Safety
        /// Caller keeps samples readable and provides one exclusive result record.
        #[no_mangle]
        pub unsafe extern "C" fn $stats(src: *const $t, n: u64, dst: *mut Statistics) -> i32 {
            status(|| {
                let output = range(dst, 1)?;
                // SAFETY: samples checks disjointness. Write initializes caller storage.
                let a = unsafe { samples(src, n, &output)? };
                unsafe { dst.write(Statistics::of(a)) };
                Ok(())
            })
        }

        /// # Safety
        /// Caller supplies live input and an initialized, exclusive accumulator.
        #[no_mangle]
        pub unsafe extern "C" fn $project(
            src: *const $t,
            n: u64,
            op: i32,
            sum: *mut f32,
            len: u64,
        ) -> i32 {
            status(|| {
                use Projection::*;
                let op = match op {
                    0 => Identity,
                    1 => Abs,
                    2 => Square,
                    3 => SqrtAbs,
                    4 => LogAbs,
                    _ => return Err(INVALID),
                };
                let len = size(len)?;
                let output = range(sum, len)?;
                // SAFETY: read rejects overlap before mutable access.
                let a = unsafe { read(src, size(n)?, &output)? };
                ops::accumulate_projection(a, op, unsafe { slice::from_raw_parts_mut(sum, len) })
                    .map_err(|_| INVALID)
            })
        }

        /// # Safety
        /// Caller keeps samples and edges readable and counts initialized and exclusive.
        #[no_mangle]
        pub unsafe extern "C" fn $binned(
            src: *const $t,
            n: u64,
            edges: *const f64,
            ne: u64,
            counts: *mut u64,
            len: u64,
        ) -> i32 {
            status(|| {
                let len = size(len)?;
                let output = range(counts, len)?;
                // SAFETY: check both inputs against counts before taking a mutable borrow.
                let x = unsafe { samples(src, n, &output)? };
                let e = unsafe { read(edges, size(ne)?, &output)? };
                let bins = unsafe { slice::from_raw_parts_mut(counts, len) };
                if x.is_empty() {
                    return ops::empty_span::accumulate_binned_into(e, bins).map_err(|_| INVALID);
                }
                let shape = Shape::new([n]).map_err(|_| INVALID)?;
                View::new(x, shape)
                    .and_then(|v| v.accumulate_binned_into(e, bins))
                    .map_err(|err| match err {
                        chunkprocessing::ImageError::Overflow => OVERFLOW,
                        _ => INVALID,
                    })
            })
        }
    };
}
include!("reduction_exports.rs");

/// Compute a scalar from dense, uniform or explicit histogram coordinates.
///
/// # Safety
/// Caller keeps both input spans immutable and the disjoint output live
/// until return. Only explicit histograms supply a nonempty key span.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_histogram_estimate(
    kind: u32,
    origin: i64,
    first: f64,
    step: f64,
    keys: *const f64,
    nkeys: u64,
    counts: *const u64,
    len: u64,
    estimator: u32,
    q: f64,
    dst: *mut f64,
) -> i32 {
    status(|| {
        let output = range(dst, 1)?;
        // SAFETY: read checks alignment, span size and separation from dst.
        let counts = unsafe { read(counts, size(len)?, &output)? };
        let hist = match kind {
            0 if nkeys == 0 => ops::HistogramView::integer(origin, counts),
            1 if nkeys == 0 => ops::HistogramView::uniform(first, step, counts),
            2 if nkeys == len => {
                // SAFETY: same input guarantees as counts.
                let keys = unsafe { read(keys, size(nkeys)?, &output)? };
                ops::HistogramView::explicit(keys, counts)
            }
            _ => return Err(INVALID),
        };
        let estimate = hist
            .and_then(|h| match estimator {
                0 => h.otsu_threshold(),
                1 => h.moments_threshold(),
                2 => h.quantile(q),
                _ => Err(chunkprocessing::ImageError::Kernel),
            })
            .map_err(|e| match e {
                chunkprocessing::ImageError::Overflow => OVERFLOW,
                _ => INVALID,
            })?;
        // SAFETY: the single output was checked before borrowing the inputs.
        unsafe { dst.write(estimate) };
        Ok(())
    })
}
