use chunkprocessing::array_filters as local;

impl local::GreySample for Mask {
    const TOPHAT: bool = false;
    fn difference(self, _: Self) -> Self {
        unreachable!("Boolean top hats are rejected during planning")
    }
}

fn array_mode(value: u8) -> Result<local::Mode, i32> {
    use local::Mode::*;
    [Reflect, Mirror, Nearest, Wrap, Constant]
        .get(value as usize)
        .copied()
        .ok_or(INVALID)
}

macro_rules! neighborhood {
    ($name:ident,$t:ty,$rectangle:expr) => {
        /// # Safety
        /// Keep source and offset triples live and immutable, destination
        /// and scratch live and exclusively writable for the whole call.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            op: u8,
            offsets: *const i32,
            count: u64,
            mode: u8,
            cval: f64,
            dst: *mut $t,
            m: u64,
            work: *mut $t,
            s: u64,
        ) -> i32 {
            status(|| {
                use local::Operation::*;
                let operation = [
                    Median,
                    Minimum,
                    Maximum,
                    Dilation,
                    Opening,
                    Closing,
                    WhiteTophat,
                    BlackTophat,
                ]
                .get(op as usize)
                .copied()
                .ok_or(INVALID)?;
                let fill = <$t as local::GreySample>::constant(cval).ok_or(INVALID)?;
                let dims = [size(d)?, size(h)?, size(w)?];
                let mode = array_mode(mode)?;
                let count = size(count)?;
                if !count.is_multiple_of(3) {
                    return Err(INVALID);
                }
                if s != 0 {
                    separate(&range(work, size(s)?)?, &range(offsets, count)?)?;
                }
                // SAFETY: triples are immutable, checked against both writable spans.
                let offsets = unsafe {
                    read(
                        offsets.cast::<[i32; 3]>(),
                        count / 3,
                        &range(dst, size(m)?)?,
                    )?
                };
                if $rectangle {
                    if offsets.len() != 2 || offsets.iter().flatten().any(|&v| v < 0) {
                        return Err(INVALID);
                    }
                    let filter = local::Rectangle {
                        operation,
                        mode,
                        cval: fill,
                        size: offsets[0].map(|v| v as usize),
                        anchor: offsets[1].map(|v| v as usize),
                    };
                    // SAFETY: immutable descriptors checked above. arrays checks image spans.
                    return unsafe {
                        arrays(
                            [d, h, w],
                            (src, n),
                            [d, h, w],
                            (dst, m),
                            (work, s),
                            |a, b, tmp| filter.apply_into(dims, a, b, tmp),
                        )
                    };
                }
                let filter = local::Neighborhood {
                    operation,
                    offsets,
                    mode,
                    cval: fill,
                };
                // SAFETY: arrays validates dimensions and remaining span disjointness.
                unsafe {
                    arrays(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (work, s),
                        |a, b, tmp| filter.apply_into(dims, a, b, tmp),
                    )
                }
            })
        }
    };
}

macro_rules! gaussian_mode {
    ($name:ident,$t:ty) => {
        /// # Safety
        /// As for gaussian, including immutable sigma and optional radius triples.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            sigma: *const f64,
            radius: *const u64,
            mode: u8,
            cval: f64,
            dst: *mut $t,
            m: u64,
            work: *mut $t,
            s: u64,
        ) -> i32 {
            status(|| {
                let mode = array_mode(mode)?;
                let dims = [size(d)?, size(h)?, size(w)?];
                // SAFETY: triple checks both writable ranges before reading.
                let sigma = unsafe { triple(sigma, (dst, m), (work, s))? };
                let radius = if radius.is_null() {
                    None
                } else {
                    let [z, y, x] = unsafe { triple(radius, (dst, m), (work, s))? };
                    Some([size(z)?, size(y)?, size(x)?])
                };
                // SAFETY: arrays checks all active image and workspace borrows.
                unsafe {
                    arrays(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (work, s),
                        |a, b, tmp| {
                            let plan = Gaussian::new(sigma, radius, GaussianMode::ZyxReflect)?;
                            local::gaussian_into(dims, a, b, tmp, &plan, mode, cval)
                        },
                    )
                }
            })
        }
    };
}

macro_rules! sobel {
    ($name:ident,$t:ty,$result:ty,$func:ident) => {
        /// # Safety
        /// Provide a live immutable source and exclusive destination.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            rank: u8,
            dst: *mut $result,
            m: u64,
        ) -> i32 {
            status(|| {
                let dims = [size(d)?, size(h)?, size(w)?];
                // SAFETY: arrays checks lengths, alignment and overlap.
                unsafe {
                    arrays(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (std::ptr::null_mut(), 0),
                        |a, b, _| local::$func(dims, rank as usize, a, b),
                    )
                }
            })
        }
    };
}

macro_rules! analysis {
    ($name:ident,$t:ty) => {
        /// # Safety
        /// Provide a live, immutable source and table of writable component
        /// pointers. Keep all components and workspace exclusive until return.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            kind: u8,
            method: u8,
            sigma: f64,
            rho: f64,
            components: *const *mut $t,
            count: u64,
            m: u64,
            work: *mut $t,
            s: u64,
        ) -> i32 {
            status(|| {
                use local::{Kind::*, Method::*};
                let (kind, expected) = [(Gradient, 3), (Hessian, 6), (Smallest, 6), (Full, 12)]
                    .get(kind as usize)
                    .copied()
                    .ok_or(INVALID)?;
                let method = [Centered, Gaussian, Centered4]
                    .get(method as usize)
                    .copied()
                    .ok_or(INVALID)?;
                let len = elements([d, h, w])?;
                let dims = [size(d)?, size(h)?, size(w)?];
                if size(count)? != expected || size(m)? != len || n != m {
                    return Err(INVALID);
                }
                let scratch = range(work, size(s)?)?;
                let table = range(components, expected)?;
                let input = range(src, len)?;
                // SAFETY: caller provides a readable pointer table. read checks
                // alignment and scratch separation. No mutable borrows yet.
                let pointers = unsafe { read(components, expected, &scratch)? };
                separate(&input, &scratch)?;
                for (i, &p) in pointers.iter().enumerate() {
                    let dest = range(p, len)?;
                    separate(&dest, &input)?;
                    separate(&dest, &table)?;
                    separate(&dest, &scratch)?;
                    for &q in &pointers[..i] {
                        separate(&dest, &range(q, len)?)?;
                    }
                }
                let plan = local::Analysis::new(kind, method, sigma, rho).map_err(|_| INVALID)?;
                // SAFETY: disjoint live spans checked above. Only the leading
                // expected entries are passed to the kernel.
                let mut out: [&mut [$t]; 12] = std::array::from_fn(|_| &mut [][..]);
                for (v, &p) in out.iter_mut().zip(pointers) {
                    *v = unsafe { slice::from_raw_parts_mut(p, len) };
                }
                let source = unsafe { slice::from_raw_parts(src, len) };
                let tmp = unsafe { slice::from_raw_parts_mut(work, size(s)?) };
                plan.apply_into(dims, source, &mut out[..expected], tmp)
                    .map_err(|_| INVALID)
            })
        }
    };
}
