//! Dense volumes use the same validated views as the plane and slab calls.
use super::*;
use chunkprocessing::{
    convolve_into, correlate_wide_into, maximum_into,
    median::median_output_into,
    minimum_into,
    resampling::{resize_into, Interpolation},
    Boundary, Gaussian, GaussianOptions, View,
};

// The median ABI reserves 0 for zero and 1 for reflection. Array
// filter descriptors instead start with reflection.
pub(super) fn median_boundary(value: u64) -> Result<Boundary, i32> {
    match value {
        0 => Ok(Boundary::Zero),
        1..=5 => array_mode((value - 1) as u8),
        _ => Err(INVALID),
    }
}

type Span<T> = (*mut T, u64);
type Source<T> = (*const T, u64);

fn elements(shape: [u64; 3]) -> Result<usize, i32> {
    Shape::new(shape)
        .and_then(|s| s.elements())
        .map_err(|_| INVALID)
}

// SAFETY: caller keeps storage live and initialized, with exclusive writable
// spans and immutable input. No borrow survives the synchronous closure.
unsafe fn volumes<T: Copy, U>(
    dims: [u64; 3],
    (src, len): Source<T>,
    output: [u64; 3],
    (dst, dst_len): Span<U>,
    (work, work_len): Span<T>,
    apply: impl FnOnce(View<T, 3>, ViewMut<U, 3>, &mut [T]) -> Result<(), chunkprocessing::ImageError>,
) -> Result<(), i32> {
    // SAFETY: same ownership contract, with checked slice borrows below.
    unsafe {
        arrays(
            dims,
            (src, len),
            output,
            (dst, dst_len),
            (work, work_len),
            |input, out, scratch| {
                apply(
                    View::new(input, Shape::new(dims)?)?,
                    ViewMut::new(out, Shape::new(output)?)?,
                    scratch,
                )
            },
        )
    }
}

unsafe fn arrays<T, U, W>(
    dims: [u64; 3],
    (src, len): Source<T>,
    output: [u64; 3],
    (dst, dst_len): Span<U>,
    (work, work_len): Span<W>,
    apply: impl FnOnce(&[T], &mut [U], &mut [W]) -> Result<(), chunkprocessing::ImageError>,
) -> Result<(), i32> {
    let (n, m, s) = (size(len)?, size(dst_len)?, size(work_len)?);
    if n != elements(dims)? || m != elements(output)? {
        return Err(INVALID);
    }
    let target = range(dst, m)?;
    // SAFETY: read checks input against the output before any writes.
    let input = unsafe { read(src, n, &target)? };
    let scratch = if s == 0 && work.is_null() {
        &mut [][..]
    } else {
        disjoint(&[range(work, s)?, target, range(src, n)?])?;
        // SAFETY: checked size, alignment and disjointness.
        unsafe { slice::from_raw_parts_mut(work, s) }
    };
    // SAFETY: checked against input and scratch.
    let out = unsafe { slice::from_raw_parts_mut(dst, m) };
    apply(input, out, scratch).map_err(|_| INVALID)
}

macro_rules! threshold {
    ($name:ident,$t:ty) => {
        /// # Safety
        /// The caller must provide initialized, live input and writable output for
        /// their stated lengths, with no concurrent writers or other output users.
        /// Empty arrays may use null. Overlap is rejected before use.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            src: *const $t,
            len: u64,
            level: $t,
            inclusive: u8,
            dst: *mut u8,
            dst_len: u64,
        ) -> i32 {
            status(|| {
                let comparison = match inclusive {
                    0 => Comparison::Greater,
                    1 => Comparison::GreaterOrEqual,
                    _ => return Err(INVALID),
                };
                if len != dst_len {
                    return Err(INVALID);
                }
                if len == 0 {
                    return Ok(());
                }
                let n = size(len)?;
                let output = range(dst, n)?;
                // SAFETY: caller keeps storage alive. read checks disjointness first.
                let input = unsafe { read(src, n, &output)? };
                let mask = unsafe { slice::from_raw_parts_mut(dst, n) };
                let shape = Shape::new([len]).map_err(|_| INVALID)?;
                chunkprocessing::threshold_into(
                    View::new(input, shape).map_err(|_| INVALID)?,
                    level,
                    comparison,
                    ViewMut::new(mask, shape).map_err(|_| INVALID)?,
                )
                .map_err(|_| INVALID)
            })
        }
    };
}
macro_rules! extrema {
    ($name:ident,$filter:ident,$t:ty) => {
        /// # Safety
        /// Provide a live immutable source and exclusive output for the full call.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            dst: *mut $t,
            m: u64,
        ) -> i32 {
            // SAFETY: caller holds storage. volumes validates layout and aliasing.
            status(|| unsafe {
                volumes(
                    [d, h, w],
                    (src, n),
                    [d, h, w],
                    (dst, m),
                    (std::ptr::null_mut(), 0),
                    |input, out, _| $filter(input, [true; 3], out),
                )
            })
        }
    };
}
macro_rules! mixed_extrema {
    ($name:ident,$t:ty,$u:ty) => {
        /// # Safety
        /// Immutable source and exclusive destination for this call.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            minimum: u8,
            dst: *mut $u,
            m: u64,
        ) -> i32 {
            use chunkprocessing::extrema_output_into;
            status(|| unsafe {
                if minimum > 1 {
                    return Err(INVALID);
                }
                volumes(
                    [d, h, w],
                    (src, n),
                    [d, h, w],
                    (dst, m),
                    (std::ptr::null_mut(), 0),
                    |src, dst, _| {
                        if minimum != 0 {
                            extrema_output_into::<3, true, _, _>(src, [true; 3], dst)
                        } else {
                            extrema_output_into::<3, false, _, _>(src, [true; 3], dst)
                        }
                    },
                )
            })
        }
    };
}

macro_rules! correlate {
    ($name:ident,$t:ty,$k:ty,$apply:ident) => {
        /// # Safety
        /// Provide live immutable source and weights, with exclusive output.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            kd: u64,
            kh: u64,
            kw: u64,
            weights: *const $k,
            count: u64,
            dst: *mut $t,
            m: u64,
        ) -> i32 {
            status(|| {
                let k = [kd, kh, kw];
                if elements(k)? != size(count)? {
                    return Err(INVALID);
                }
                // SAFETY: read checks weights against the entire writable range.
                let taps = unsafe { read(weights, size(count)?, &range(dst, size(m)?)?)? };
                let kernel =
                    View::new(taps, Shape::new(k).map_err(|_| INVALID)?).map_err(|_| INVALID)?;
                // SAFETY: remaining ranges validated in volumes.
                unsafe {
                    volumes(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (std::ptr::null_mut(), 0),
                        |input, out, _| $apply(input, kernel, out),
                    )
                }
            })
        }
    };
}

macro_rules! resize {
    ($name:ident,$t:ty,$allow_linear:expr) => {
        /// # Safety
        /// Provide a live immutable source and disjoint writable output.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            od: u64,
            oh: u64,
            ow: u64,
            linear: u8,
            dst: *mut $t,
            m: u64,
        ) -> i32 {
            status(|| {
                let mode = match linear {
                    0 => Interpolation::Nearest,
                    1 if $allow_linear => Interpolation::Linear,
                    _ => return Err(INVALID),
                };
                let output = [od, oh, ow];
                // SAFETY: caller owns buffers. volumes checks each length independently.
                unsafe {
                    volumes(
                        [d, h, w],
                        (src, n),
                        output,
                        (dst, m),
                        (std::ptr::null_mut(), 0),
                        |input, out, _| resize_into(input, mode, out),
                    )
                }
            })
        }
    };
}

macro_rules! median {
    ($name:ident,$t:ty) => {
        median!($name, $t, $t);
    };
    ($name:ident,$t:ty,$u:ty) => {
        /// # Safety
        /// Keep the source immutable, destination and scratch exclusive and live.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            radius: u32,
            boundary: u8,
            dst: *mut $u,
            m: u64,
            work: *mut $t,
            s: u64,
        ) -> i32 {
            status(|| {
                let boundary = median_boundary(boundary.into())?;
                // SAFETY: volumes checks alignment, disjointness and lengths.
                unsafe {
                    volumes(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (work, s),
                        |input, out, scratch| {
                            median_output_into(input, radius as usize, boundary, scratch, out)
                        },
                    )
                }
            })
        }
    };
}
// SAFETY: the three parameter values must be readable through the call.
pub(super) unsafe fn triple<T: Copy, U, W>(
    values: *const T,
    (dst, m): Span<U>,
    (work, s): Span<W>,
) -> Result<[T; 3], i32> {
    let params = range(values, 3)?;
    disjoint(&[range(dst, size(m)?)?, params.clone()])?;
    if s != 0 {
        disjoint(&[range(work, size(s)?)?, params])?;
    }
    // SAFETY: checked alignment and range, copied before any mutable borrows.
    Ok(unsafe { values.cast::<[T; 3]>().read() })
}

macro_rules! gaussian {
    ($name:ident,$t:ty) => {
        /// # Safety
        /// Source and parameter triples must be readable. Provide live exclusive
        /// destination and scratch. Null radii select defaults.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            sigma: *const f64,
            radius: *const u64,
            dst: *mut $t,
            m: u64,
            work: *mut $t,
            s: u64,
        ) -> i32 {
            status(|| {
                // SAFETY: validate both triples against writable storage.
                let sigma = unsafe { triple(sigma, (dst, m), (work, s))? };
                let radius = if radius.is_null() {
                    None
                } else {
                    // SAFETY: live optional radius triple.
                    let [z, y, x] = unsafe { triple(radius, (dst, m), (work, s))? };
                    Some([size(z)?, size(y)?, size(x)?])
                };
                // SAFETY: volumes checks all image ranges before execution.
                unsafe {
                    volumes(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (work, s),
                        |input, out, scratch| {
                            Gaussian::with_options(sigma, radius, GaussianOptions::ZYX_REFLECT)?
                                .apply(input, scratch, out)
                        },
                    )
                }
            })
        }
    };
}

/// A NumPy bool view may contain arbitrary nonzero bytes. Never borrow those
/// bytes as Rust bool. Canonicalize on the existing output store.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct Mask(pub u8);

impl From<Mask> for f64 {
    fn from(m: Mask) -> Self {
        f64::from(m.0 != 0)
    }
}

impl chunkprocessing::Scalar for Mask {
    const LOW: Self = Self(0);
    const HIGH: Self = Self(1);
    fn min_sample(self, b: Self) -> Self {
        Self(u8::from(self.0 != 0 && b.0 != 0))
    }
    fn max_sample(self, b: Self) -> Self {
        Self(u8::from(self.0 != 0 || b.0 != 0))
    }
    fn selected(self) -> Self {
        Self(u8::from(self.0 != 0))
    }
    // Linear interpolation is rejected before entering resize_into.
    fn nearest(v: f64) -> Self {
        Self(u8::from(v != 0.))
    }
    fn truncate(v: f64) -> Self {
        Self::nearest(v)
    }
}

impl chunkprocessing::median::MedianSample for Mask {
    fn select_middle(buf: &mut [Self]) -> Self {
        Self(u8::from(
            buf.iter().filter(|v| v.0 != 0).count() >= buf.len().div_ceil(2),
        ))
    }
    fn copy_identity(src: &[Self], dst: &mut [Self]) {
        for (s, d) in src.iter().zip(dst) {
            *d = Self(u8::from(s.0 != 0));
        }
    }
}

include!("array_filters.rs");
include!("resampling.rs");
include!("scalar_exports.rs");
