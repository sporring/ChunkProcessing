use chunkprocessing::resampling::{euler_2d_into, resample_2d_into, resize_pair_into, Euler2D};

fn interpolation(mode: i32) -> Result<Interpolation, i32> {
    match mode {
        0 => Ok(Interpolation::Nearest),
        1 => Ok(Interpolation::Linear),
        _ => Err(INVALID),
    }
}

// SAFETY: all spans are initialized, stable and live for the call.
// Read-only inputs may coincide, including the final repeated Z plane.
unsafe fn sample_planes<T: Copy, const N: usize>(
    input: [u64; 2],
    output: [u64; 2],
    sources: [Source<T>; N],
    (dst, m): Span<T>,
    apply: impl FnOnce(
        Shape<2>,
        Shape<2>,
        [&[T]; N],
        &mut [T],
    ) -> Result<(), chunkprocessing::ImageError>,
) -> Result<(), i32> {
    let s = Shape::new(input).map_err(|_| INVALID)?;
    let t = Shape::new(output).map_err(|_| INVALID)?;
    let n = s.elements().map_err(|_| INVALID)?;
    if t.elements().map_err(|_| INVALID)? != size(m)? {
        return Err(INVALID);
    }
    let target = range(dst, size(m)?)?;
    let mut refs = [&[][..]; N];
    for (r, (p, len)) in refs.iter_mut().zip(sources) {
        if size(len)? != n {
            return Err(INVALID);
        }
        // SAFETY: source verified against the entire writable range.
        *r = unsafe { read(p, n, &target)? };
    }
    // SAFETY: output size, alignment and aliases checked above.
    apply(s, t, refs, unsafe {
        slice::from_raw_parts_mut(dst, size(m)?)
    })
    .map_err(|_| INVALID)
}

macro_rules! resample2d {
    ($name:ident,$t:ty) => {
        /// # Safety
        /// Provide initialized live input and exclusive output for the full call.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            h: u64,
            w: u64,
            oh: u64,
            ow: u64,
            sx: f64,
            sy: f64,
            mode: i32,
            src: *const $t,
            n: u64,
            dst: *mut $t,
            m: u64,
        ) -> i32 {
            // SAFETY: sample_planes validates both spans before application.
            status(|| unsafe {
                let mode = interpolation(mode)?;
                sample_planes([h, w], [oh, ow], [(src, n)], (dst, m), |s, t, [a], out| {
                    resample_2d_into(View::new(a, s.extents())?, [sx, sy], mode, ViewMut::new(out, t.extents())?)
                })
            })
        }
    };
}
macro_rules! resize_pair {
    ($name:ident,$t:ty) => {
        /// # Safety
        /// Keep both input spans readable and output exclusive for the full call.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            h: u64,
            w: u64,
            oh: u64,
            ow: u64,
            sx: f64,
            sy: f64,
            z: f64,
            mode: i32,
            a: *const $t,
            n: u64,
            b: *const $t,
            k: u64,
            dst: *mut $t,
            m: u64,
        ) -> i32 {
            // SAFETY: sample_planes checks both inputs against the output.
            status(|| unsafe {
                let mode = interpolation(mode)?;
                sample_planes(
                    [h, w],
                    [oh, ow],
                    [(a, n), (b, k)],
                    (dst, m),
                    |s, t, p, out| resize_pair_into([View::new(p[0],s.extents())?,View::new(p[1],s.extents())?], [sx, sy], z, mode, ViewMut::new(out, t.extents())?),
                )
            })
        }
    };
}
macro_rules! euler2d {
    ($name:ident,$t:ty) => {
        /// # Safety
        /// Provide initialized live input and exclusive output for the full call.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            h: u64,
            w: u64,
            cx: f64,
            cy: f64,
            radians: f64,
            dx: f64,
            dy: f64,
            inverse: u8,
            mode: i32,
            src: *const $t,
            n: u64,
            dst: *mut $t,
            m: u64,
        ) -> i32 {
            // SAFETY: sample_planes validates both spans before application.
            status(|| unsafe {
                if inverse > 1 {
                    return Err(INVALID);
                }
                let transform = Euler2D {
                    center: [cx, cy],
                    radians,
                    translation: [dx, dy],
                    inverse: inverse != 0,
                };
                let mode = interpolation(mode)?;
                sample_planes([h, w], [h, w], [(src, n)], (dst, m), |s, _, [a], out| {
                    euler_2d_into(View::new(a, s.extents())?, transform, mode, ViewMut::new(out, s.extents())?)
                })
            })
        }
    };
}
