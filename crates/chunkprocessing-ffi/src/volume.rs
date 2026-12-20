//! Dense volumes use the same validated views as the plane and slab calls.
use super::*;
use chunkprocessing::{
    convolve_into,
    filters::median_with_boundary_into,
    geometry::{resize_into, Interpolation},
    minimum_into, Boundary, Gaussian, GaussianMode, ImageView,
};

type Span<T> = (*mut T, u64);
type Source<T> = (*const T, u64);

fn elements(shape: [u64; 3]) -> Result<usize, i32> {
    Shape::new(shape)
        .and_then(|s| s.elements())
        .map_err(|_| INVALID)
}

// SAFETY: caller keeps storage live and initialized, with exclusive writable
// spans and immutable input. No borrow survives the synchronous closure.
unsafe fn volumes<T: Copy>(
    dims: [u64; 3],
    (src, len): Source<T>,
    output: [u64; 3],
    (dst, dst_len): Span<T>,
    (work, work_len): Span<T>,
    apply: impl FnOnce(
        Window<T, 3>,
        ImageViewMut<T, 3>,
        &mut [T],
    ) -> Result<(), chunkprocessing::ImageError>,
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
    apply(
        Window::whole(input, dims).map_err(|_| INVALID)?,
        ImageViewMut::new(out, output).map_err(|_| INVALID)?,
        scratch,
    )
    .map_err(|_| INVALID)
}

macro_rules! extrema {
    ($name:ident,$filter:ident) => {
        /// # Safety
        /// Provide a live immutable source and exclusive output for the full call.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const u16,
            n: u64,
            dst: *mut u16,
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
extrema!(cp_v1_minimum_volume_u16, minimum_into);
extrema!(cp_v1_maximum_volume_u16, maximum_into);

/// # Safety
/// Provide live immutable source and weights, with exclusive output.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_correlate_volume_f32(
    d: u64,
    h: u64,
    w: u64,
    src: *const f32,
    n: u64,
    kd: u64,
    kh: u64,
    kw: u64,
    weights: *const f32,
    count: u64,
    dst: *mut f32,
    m: u64,
) -> i32 {
    status(|| {
        let k = [kd, kh, kw];
        if elements(k)? != size(count)? {
            return Err(INVALID);
        }
        // SAFETY: read checks weights against the entire writable range.
        let taps = unsafe { read(weights, size(count)?, &range(dst, size(m)?)?)? };
        let kernel = ImageView::new(taps, k).map_err(|_| INVALID)?;
        // SAFETY: remaining ranges validated in volumes.
        unsafe {
            volumes(
                [d, h, w],
                (src, n),
                [d, h, w],
                (dst, m),
                (std::ptr::null_mut(), 0),
                |input, out, _| convolve_into(input, kernel, out),
            )
        }
    })
}

/// # Safety
/// Provide a live immutable source and disjoint writable output.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_resize_volume_f32(
    d: u64,
    h: u64,
    w: u64,
    src: *const f32,
    n: u64,
    od: u64,
    oh: u64,
    ow: u64,
    linear: u8,
    dst: *mut f32,
    m: u64,
) -> i32 {
    status(|| {
        let mode = match linear {
            0 => Interpolation::Nearest,
            1 => Interpolation::Linear,
            _ => return Err(INVALID),
        };
        let output = [od, oh, ow];
        let shape = Shape::new(output).map_err(|_| INVALID)?;
        // SAFETY: caller owns buffers. volumes checks each length independently.
        unsafe {
            volumes(
                [d, h, w],
                (src, n),
                output,
                (dst, m),
                (std::ptr::null_mut(), 0),
                |input, out, _| resize_into(input, shape, mode, out),
            )
        }
    })
}

macro_rules! median {
    ($name:ident,$t:ty) => {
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
            reflect: u8,
            dst: *mut $t,
            m: u64,
            work: *mut $t,
            s: u64,
        ) -> i32 {
            status(|| {
                if radius > 31 {
                    return Err(INVALID);
                }
                let boundary = match reflect {
                    0 => Boundary::Zero,
                    1 => Boundary::Reflect,
                    _ => return Err(INVALID),
                };
                // SAFETY: volumes checks alignment, disjointness and lengths.
                unsafe {
                    volumes(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (work, s),
                        |input, out, scratch| {
                            median_with_boundary_into(
                                input,
                                radius as usize,
                                boundary,
                                out,
                                scratch,
                            )
                        },
                    )
                }
            })
        }
    };
}
median!(cp_v1_median_volume_u8, u8);
median!(cp_v1_median_volume_u16, u16);
median!(cp_v1_median_volume_i32, i32);
median!(cp_v1_median_volume_f32, f32);

// SAFETY: the three parameter values must be readable through the call.
unsafe fn triple<T: Copy, U>(
    values: *const T,
    (dst, m): Span<U>,
    (work, s): Span<U>,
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
    ($name:ident,$t:ty,$apply:ident) => {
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
                            Gaussian::new(sigma, radius, GaussianMode::ZyxReflect)?
                                .$apply(input, out, scratch)
                        },
                    )
                }
            })
        }
    };
}
gaussian!(cp_v1_gaussian_volume_u16, u16, apply_u16);
gaussian!(cp_v1_gaussian_volume_f32, f32, apply_f32);
