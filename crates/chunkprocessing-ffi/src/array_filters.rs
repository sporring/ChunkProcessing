use chunkprocessing::{convolution, derivatives, morphology};
use convolution::gaussian_propagate_with_workspace_into;
use derivatives::GaussianPartial;

pub(super) fn array_mode<T: Default + Copy>(value: u8, fill: T) -> Result<Boundary<T>, i32> {
    use Boundary::*;
    [Reflect, Mirror, Nearest, Periodic, Constant(fill), Constant(T::default())]
        .get(value as usize)
        .copied()
        .ok_or(INVALID)
}

pub(super) fn array_operation(op: u8) -> Result<morphology::Operation, i32> {
    use morphology::Operation::*;
    [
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
    .ok_or(INVALID)
}

macro_rules! neighborhood {
    ($name:ident,$t:ty,$rectangle:expr) => {
        neighborhood!($name, $t, $rectangle, $t, apply_with_workspace);
    };
    ($name:ident,$t:ty,$rectangle:expr,$u:ty,$apply:ident) => {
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
            dst: *mut $u,
            m: u64,
            work: *mut $t,
            s: u64,
        ) -> i32 {
            status(|| {
                let operation = array_operation(op)?;
                let fill = <$t as morphology::GreySample>::constant(cval).ok_or(INVALID)?;
                let dims = Shape::new([d,h,w]).map_err(|_|INVALID)?;
                let mode = array_mode(mode, fill)?;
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
                    if !matches!(offsets.len(), 2 | 4) || offsets.iter().flatten().any(|&v| v < 0) {
                        return Err(INVALID);
                    }
                    let filter = morphology::Rectangle {
                        boundary: mode,
                        size: offsets[0].map(|v| v as usize),
                        anchor: offsets[1].map(|v| v as usize),
                    };
                    let mut passes = [2, 1, 0].map(|a| (a, mode));
                    let ordered = offsets.len() == 4;
                    if ordered {
                        for (i, p) in passes.iter_mut().enumerate() {
                            *p = (
                                offsets[2][i] as usize,
                                array_mode(u8::try_from(offsets[3][i]).map_err(|_| INVALID)?, fill)?,
                            );
                        }
                    }
                    // SAFETY: immutable descriptors checked above. arrays checks image spans.
                    return unsafe {
                        arrays(
                            [d, h, w],
                            (src, n),
                            [d, h, w],
                            (dst, m),
                            (work, s),
                            |a, b, tmp| {
                                let a = View::new(a, dims)?;
                                let b = ViewMut::new(b, dims)?;
                                if ordered {
                                    filter.apply_ordered_with_workspace(a, operation, passes, tmp, b)
                                } else {
                                    filter.$apply(a, operation, tmp, b)
                                }
                            },
                        )
                    };
                }
                let filter = morphology::Neighborhood {
                    offsets,
                    boundary: mode,
                };
                // SAFETY: arrays validates dimensions and remaining span disjointness.
                unsafe {
                    arrays(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (work, s),
                        |a, b, tmp| {
                            filter.$apply(
                                View::new(a, dims)?,
                                operation,
                                tmp,
                                ViewMut::new(b, dims)?,
                            )
                        },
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
                let mode = array_mode(mode,cval)?;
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
                            let shape = Shape::new([d,h,w])?;
                            let plan = Gaussian::with_options(
                                sigma,
                                radius,
                                GaussianNumerics::FOUR_SIGMA_F64,
                            )?;
                            plan.boundary(mode).convolve_with_workspace(
                                View::new(a, shape)?,
                                tmp,
                                ViewMut::new(b, shape)?,
                            )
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
                // SAFETY: arrays checks lengths, alignment and overlap.
                unsafe {
                    arrays(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (std::ptr::null_mut::<$t>(), 0),
                        |a, b, _| {
                            let shape = Shape::new([d,h,w])?;
                            derivatives::$func(
                                View::new(a, shape)?,
                                rank as usize,
                                ViewMut::new(b, shape)?,
                            )
                        },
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
                use derivatives::{Kind::*, Method::*};
                // Reject 2 and 3 so mismatched builds cannot silently reverse eigenpairs.
                let (kind, expected) = match kind {
                    0 => (Gradient, 3),
                    1 => (Hessian, 6),
                    4 => (Largest, 6),
                    5 => (Middle, 6),
                    6 => (Smallest, 6),
                    7 => (Full, 12),
                    _ => return Err(INVALID),
                };
                let method = [Centered, Gaussian, Centered4]
                    .get(method as usize)
                    .copied()
                    .ok_or(INVALID)?;
                let len = elements([d, h, w])?;
                let dims = Shape::new([d,h,w]).map_err(|_|INVALID)?;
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
                let plan = derivatives::Operator::new(kind, method, sigma, rho).map_err(|_| INVALID)?.boundary(Boundary::Nearest);
                // SAFETY: disjoint live spans checked above. Only the leading
                // expected entries are passed to the kernel.
                let mut out: [&mut [$t]; 12] = std::array::from_fn(|_| &mut [][..]);
                for (v, &p) in out.iter_mut().zip(pointers) {
                    *v = unsafe { slice::from_raw_parts_mut(p, len) };
                }
                let source = unsafe { slice::from_raw_parts(src, len) };
                let tmp = unsafe { slice::from_raw_parts_mut(work, size(s)?) };
                plan.apply_with_workspace(
                    View::new(source, dims).map_err(|_| INVALID)?,
                    tmp,
                    &mut out[..expected],
                )
                .map_err(|_| INVALID)
            })
        }
    };
}

macro_rules! ordered_gaussian {
    ($name:ident,$t:ty,$u:ty) => {
        /// # Safety
        /// Immutable input and parameter triples, exclusive destination and line.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            sigma: *const f64,
            radius: *const u64,
            axes: *const u8,
            modes: *const u8,
            fill: f64,
            dst: *mut $u,
            m: u64,
            work: *mut $u,
            len: u64,
        ) -> i32 {
            status(|| {
                if n != m || elements([d, h, w])? != size(n)? {
                    return Err(INVALID);
                }
                disjoint(&[
                    range(src, size(n)?)?,
                    range(dst, size(m)?)?,
                    range(work, size(len)?)?,
                ])?;
                // SAFETY: triple checks all parameter ranges against writable storage.
                let (sigmas, radii, axes, modes) = unsafe {
                    let radii = if radius.is_null() {
                        None
                    } else {
                        let [a, b, c] = triple(radius, (dst, m), (work, len))?;
                        Some([size(a)?, size(b)?, size(c)?])
                    };
                    (
                        triple(sigma, (dst, m), (work, len))?,
                        radii,
                        triple(axes, (dst, m), (work, len))?,
                        triple(modes, (dst, m), (work, len))?,
                    )
                };
                let plan = Gaussian::with_options(sigmas, radii, GaussianNumerics::FOUR_SIGMA_F64)
                    .map_err(|_| INVALID)?;
                if std::any::TypeId::of::<$t>() != std::any::TypeId::of::<$u>()
                    && plan.is_identity()
                {
                    return Err(INVALID);
                }
                let axes = axes.map(|axis| axis as usize);
                let mut boundaries = [Boundary::Reflect; 3];
                for i in 0..3 {
                    *boundaries.get_mut(axes[i]).ok_or(INVALID)? = array_mode(modes[i], fill)?;
                }
                let plan = plan.boundaries(boundaries);
                let shape = Shape::new([d,h,w]).map_err(|_|INVALID)?;
                // SAFETY: spans are live by contract and disjoint by the checks above.
                unsafe {
                    convolution::gaussian_lines_with_workspace_into(
                        View::new(slice::from_raw_parts(src, size(n)?), shape)
                            .map_err(|_| INVALID)?,
                        &plan,
                        axes,
                        slice::from_raw_parts_mut(work, size(len)?),
                        ViewMut::new(slice::from_raw_parts_mut(dst, size(m)?), shape)
                            .map_err(|_| INVALID)?,
                    )
                    .map_err(|_| INVALID)
                }
            })
        }
    };
}
ordered_gaussian!(cp_v1_gaussian_lines_u8_u8, u8, u8);
ordered_gaussian!(cp_v1_gaussian_lines_u8_f32, u8, f32);
ordered_gaussian!(cp_v1_gaussian_lines_u8_f64, u8, f64);
ordered_gaussian!(cp_v1_gaussian_lines_i8_i8, i8, i8);
ordered_gaussian!(cp_v1_gaussian_lines_u16_u16, u16, u16);
ordered_gaussian!(cp_v1_gaussian_lines_u16_f32, u16, f32);
ordered_gaussian!(cp_v1_gaussian_lines_u16_f64, u16, f64);
ordered_gaussian!(cp_v1_gaussian_lines_i16_i16, i16, i16);
ordered_gaussian!(cp_v1_gaussian_lines_u32_u32, u32, u32);
ordered_gaussian!(cp_v1_gaussian_lines_i32_i32, i32, i32);
ordered_gaussian!(cp_v1_gaussian_lines_f32_f32, f32, f32);
ordered_gaussian!(cp_v1_gaussian_lines_f64_f64, f64, f64);

pub(super) fn first_partial(
    sigma: [f64; 3], radius: Option<[usize; 3]>, axis: usize, boundary: Boundary,
) -> Result<GaussianPartial, chunkprocessing::ImageError> {
    let mut orders = [0; 3];
    *orders.get_mut(axis).ok_or(chunkprocessing::ImageError::Axis)? = 1;
    let filter = GaussianPartial::new(sigma, orders)?.boundary(boundary);
    Ok(radius.map_or(filter, |r| filter.with_radius(r)))
}

macro_rules! partial_gaussian {
    ($name:ident,$t:ty) => {
        /// # Safety
        /// Immutable input and parameter triples, exclusive destination and work.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            sigma: *const f64,
            radius: *const u64,
            axis: u8,
            mode: u8,
            dst: *mut $t,
            m: u64,
            work: *mut $t,
            len: u64,
        ) -> i32 {
            status(|| {
                let mode = array_mode(mode,0.)?;
                let axis = usize::from(axis);
                if axis >= 3 {
                    return Err(INVALID);
                }
                // SAFETY: triple checks both writable spans. arrays validates
                // image and scratch lengths and disjointness before borrowing.
                unsafe {
                    let sigmas = triple(sigma, (dst, m), (work, len))?;
                    let radii = if radius.is_null() {
                        None
                    } else {
                        let [a, b, c] = triple(radius, (dst, m), (work, len))?;
                        Some([size(a)?, size(b)?, size(c)?])
                    };
                    arrays(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (work, len),
                        |a, b, tmp| {
                            let shape = Shape::new([d,h,w])?;
                            let filter = first_partial(sigmas, radii, axis, mode)?;
                            filter.convolve_with_workspace(
                                View::new(a, shape)?, tmp, ViewMut::new(b, shape)?,
                            )
                        },
                    )
                }
            })
        }
    };
}
partial_gaussian!(cp_v1_gaussian_partial_f32, f32);
partial_gaussian!(cp_v1_gaussian_partial_f64, f64);

// SAFETY: descriptors are live for three entries. Check every writable span
// before copying parameters into stack storage.
unsafe fn derivative_params<U, W>(
    [orders, axes, modes]: [*const u8; 3],
    sigma: *const f64,
    radius: *const u64,
    cval: f64,
    (dst, m): Span<U>,
    (work, s): Span<W>,
) -> Result<derivatives::GaussianPartial, i32> {
    unsafe {
        let sigma = triple(sigma, (dst, m), (work, s))?;
        let radius = if radius.is_null() {
            None
        } else {
            let [a, b, c] = triple(radius, (dst, m), (work, s))?;
            Some([size(a)?, size(b)?, size(c)?])
        };
        let orders = triple(orders, (dst, m), (work, s))?;
        let axes = triple(axes, (dst, m), (work, s))?;
        let modes = triple(modes, (dst, m), (work, s))?;
        let axes = axes.map(usize::from);
        let mut params = derivatives::GaussianPartial::new(sigma, orders)
            .and_then(|p| p.axis_order(axes))
            .map_err(|_| INVALID)?;
        if let Some(radius) = radius {
            params = params.with_radius(radius);
        }
        // The ABI pairs each rule with its axis in execution order.
        // axis_order checked the permutation before we index by it.
        let mut boundaries = [Boundary::default(); 3];
        for (axis, mode) in axes.into_iter().zip(modes) {
            boundaries[axis] = array_mode(mode, cval)?;
        }
        Ok(params.boundaries(boundaries))
    }
}

/// # Safety
/// Keep parameter triples live and supply an exclusive writable byte count.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_derivative_workspace_bytes(
    d: u64,
    h: u64,
    w: u64,
    sigma: *const f64,
    radius: *const u64,
    orders: *const u8,
    axes: *const u8,
    modes: *const u8,
    bytes: *mut u64,
) -> i32 {
    status(|| unsafe {
        range(bytes, 1)?;
        let params = derivative_params(
            [orders, axes, modes],
            sigma,
            radius,
            0.,
            (bytes, 1),
            (std::ptr::null_mut::<u64>(), 0),
        )?;
        let n = params.required_integer_workspace(Shape::new([d,h,w]).map_err(|_|INVALID)?)
            .map_err(|_| INVALID)?.checked_mul(size_of::<f64>()).ok_or(INVALID)?;
        bytes.write(n as u64);
        Ok(())
    })
}

macro_rules! derivative {
    ($name:ident,$t:ty) => {
        derivative!($name, $t, $t);
    };
    ($name:ident,$t:ty,$u:ty) => {
        derivative!($name, $t, $u, $u, GaussianPartial::convolve_with_workspace);
    };
    ($name:ident,$t:ty,$u:ty,$w:ty,$apply:expr) => {
        /// # Safety
        /// Immutable input and parameter triples, exclusive output and line.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            sigma: *const f64,
            radius: *const u64,
            orders: *const u8,
            axes: *const u8,
            modes: *const u8,
            cval: f64,
            dst: *mut $u,
            m: u64,
            work: *mut $w,
            s: u64,
        ) -> i32 {
            status(|| {
                // SAFETY: triple checks both writable spans. arrays validates
                // image and scratch lengths and disjointness before borrowing.
                unsafe {
                    let params = derivative_params(
                        [orders, axes, modes],
                        sigma,
                        radius,
                        cval,
                        (dst, m),
                        (work, s),
                    )?;
                    arrays(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (work, s),
                        |a, b, tmp| {
                            let shape = Shape::new([d,h,w])?;
                            ($apply)(
                                &params,
                                View::new(a, shape)?,
                                tmp,
                                ViewMut::new(b, shape)?,
                            )
                        },
                    )
                }
            })
        }
    };
}

macro_rules! structured {
    ($name:ident,$t:ty) => {
        structured!($name, $t, f64, $t, structured_with_workspace);
    };
    (wide $name:ident, $t:ty) => {
        structured!($name, $t, i64, i64, structured_wide_with_workspace);
    };
    ($name:ident,$t:ty,$height:ty,$cache:ty,$apply:ident) => {
        /// # Safety
        /// Immutable input, offset triples and heights. Exclusive output and work.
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
            heights: *const $height,
            len: u64,
            mode: u8,
            cval: f64,
            dst: *mut $t,
            m: u64,
            work: *mut $cache,
            s: u64,
        ) -> i32 {
            status(|| {
                let dims = Shape::new([d,h,w]).map_err(|_|INVALID)?;
                let operation = array_operation(op)?;
                let fill = <$t as morphology::GreySample>::constant(cval).ok_or(INVALID)?;
                let mode = array_mode(mode, fill)?;
                let len = size(len)?;
                if len.checked_mul(3) != Some(size(count)?) {
                    return Err(INVALID);
                }
                if s != 0 {
                    let tmp = range(work, size(s)?)?;
                    separate(&tmp, &range(offsets, size(count)?)?)?;
                    separate(&tmp, &range(heights, len)?)?;
                }
                let target = range(dst, size(m)?)?;
                // SAFETY: both immutable tables checked against output and scratch.
                unsafe {
                    let offsets = read(offsets.cast::<[i32; 3]>(), len, &target)?;
                    let heights = read(heights, len, &target)?;
                    let filter = morphology::Neighborhood {
                        offsets,
                        boundary: mode,
                    };
                    arrays(
                        [d, h, w],
                        (src, n),
                        [d, h, w],
                        (dst, m),
                        (work, s),
                        |a, b, tmp| {
                            filter.$apply(
                                View::new(a, dims)?,
                                operation,
                                heights,
                                tmp,
                                ViewMut::new(b, dims)?,
                            )
                        },
                    )
                }
            })
        }
    };
}
structured!(cp_v1_structured_volume_u8, u8);
structured!(cp_v1_structured_volume_i8, i8);
structured!(cp_v1_structured_volume_u16, u16);
structured!(cp_v1_structured_volume_i16, i16);
structured!(cp_v1_structured_volume_u32, u32);
structured!(cp_v1_structured_volume_i32, i32);
structured!(cp_v1_structured_volume_f32, f32);
derivative!(cp_v1_derivative_volume_f32, f32);
structured!(cp_v1_structured_volume_f64, f64);
derivative!(cp_v1_derivative_volume_f64, f64);
structured!(wide cp_v1_structured_wide_volume_u8, u8);
structured!(wide cp_v1_structured_wide_volume_i8, i8);
structured!(wide cp_v1_structured_wide_volume_u16, u16);
structured!(wide cp_v1_structured_wide_volume_i16, i16);
structured!(wide cp_v1_structured_wide_volume_u32, u32);
structured!(wide cp_v1_structured_wide_volume_i32, i32);

derivative!(
    cp_v1_derivative_volume_u8,
    u8,
    u8,
    f64,
    GaussianPartial::convolve_integer_with_workspace
);
derivative!(
    cp_v1_derivative_volume_i8,
    i8,
    i8,
    f64,
    GaussianPartial::convolve_integer_with_workspace
);
derivative!(
    cp_v1_derivative_volume_u16,
    u16,
    u16,
    f64,
    GaussianPartial::convolve_integer_with_workspace
);
derivative!(
    cp_v1_derivative_volume_i16,
    i16,
    i16,
    f64,
    GaussianPartial::convolve_integer_with_workspace
);
derivative!(
    cp_v1_derivative_volume_u32,
    u32,
    u32,
    f64,
    GaussianPartial::convolve_integer_with_workspace
);
derivative!(
    cp_v1_derivative_volume_i32,
    i32,
    i32,
    f64,
    GaussianPartial::convolve_integer_with_workspace
);
use morphology::Propagate;
derivative!(
    cp_v1_gaussian_propagate_f32,
    f32,
    f32,
    f32,
    |p, src, tmp, dst| gaussian_propagate_with_workspace_into(src, p, tmp, dst)
);
extrema!(
    cp_v1_maximum_volume_f32_propagate,
    maximum_into,
    Propagate<f32>
);
extrema!(
    cp_v1_minimum_volume_f32_propagate,
    minimum_into,
    Propagate<f32>
);
median!(cp_v1_median_volume_f32_propagate, Propagate<f32>);
neighborhood!(
    cp_v1_neighborhood_volume_f32_propagate,
    Propagate<f32>,
    false
);
neighborhood!(cp_v1_rectangle_volume_f32_propagate, Propagate<f32>, true);
derivative!(
    cp_v1_gaussian_propagate_f64,
    f64,
    f64,
    f64,
    |p, src, tmp, dst| gaussian_propagate_with_workspace_into(src, p, tmp, dst)
);
extrema!(
    cp_v1_maximum_volume_f64_propagate,
    maximum_into,
    Propagate<f64>
);
extrema!(
    cp_v1_minimum_volume_f64_propagate,
    minimum_into,
    Propagate<f64>
);
median!(cp_v1_median_volume_f64_propagate, Propagate<f64>);
neighborhood!(
    cp_v1_neighborhood_volume_f64_propagate,
    Propagate<f64>,
    false
);
neighborhood!(cp_v1_rectangle_volume_f64_propagate, Propagate<f64>, true);
