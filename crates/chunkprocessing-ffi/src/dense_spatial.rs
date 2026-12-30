use super::*;
use chunkprocessing::{
    morphology,
    resampling::{self, Exterior, Interpolation, Mapping, Options},
    OrderedSample,
};

fn domain(d: u64, h: u64, w: u64, n: u64) -> Result<Shape<3>, i32> {
    let s = Shape::new([d, h, w]).map_err(|_| INVALID)?;
    if s.elements().map_err(|_| INVALID)? != size(n)? {
        return Err(INVALID);
    }
    Ok(s)
}

// SAFETY: caller provides live disjoint ranges for the entire call.
unsafe fn labels<T: OrderedSample, L: morphology::Label>(
    shape: Shape<3>,
    src: &[T],
    k: u8,
    dst: *mut L,
    work: *mut L,
    len: usize,
    count: *mut u64,
) -> Result<(), i32> {
    disjoint(&[
        range(src.as_ptr(), src.len())?,
        range(dst, src.len())?,
        range(work, len)?,
        range(count, 1)?,
    ])?;
    let view = View::new(src, shape).map_err(|_| INVALID)?;
    // SAFETY: exclusive spans checked above, including the scalar result.
    unsafe {
        let n = chunkprocessing::morphology::label_with_workspace_into(
            view,
            k,
            slice::from_raw_parts_mut(work, len),
            ViewMut::new(slice::from_raw_parts_mut(dst, src.len()), shape).map_err(|_| INVALID)?,
        )
        .map_err(|_| INVALID)?;
        count.write(n as u64);
    }
    Ok(())
}

macro_rules! segmentation {
    ($label:ident,$edt:ident,$t:ty) => {
        /// # Safety
        /// Provide live immutable samples and exclusive label, parent and count
        /// storage. Label and parent widths are 32 or 64 bits as indicated.
        #[no_mangle]
        pub unsafe extern "C" fn $label(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            k: u8,
            bits: u8,
            dst: *mut std::ffi::c_void,
            m: u64,
            work: *mut std::ffi::c_void,
            len: u64,
            count: *mut u64,
        ) -> i32 {
            status(|| {
                let shape = domain(d, h, w, n)?;
                if m != n || bits != if n < (1 << 31) - 2 { 32 } else { 64 } {
                    return Err(INVALID);
                }
                range(src, size(n)?)?;
                // SAFETY: source span validated. labels checks every writable range before borrowing.
                unsafe {
                    let a = slice::from_raw_parts(src, size(n)?);
                    match bits {
                        32 => labels::<_, u32>(
                            shape,
                            a,
                            k,
                            dst.cast(),
                            work.cast(),
                            size(len)?,
                            count,
                        ),
                        64 if usize::BITS == 64 => labels::<_, usize>(
                            shape,
                            a,
                            k,
                            dst.cast(),
                            work.cast(),
                            size(len)?,
                            count,
                        ),
                        _ => Err(INVALID),
                    }
                }
            })
        }
        /// # Safety
        /// Provide live immutable samples and exclusive distance and line buffers.
        #[no_mangle]
        pub unsafe extern "C" fn $edt(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            dst: *mut f64,
            m: u64,
            work: *mut f64,
            len: u64,
        ) -> i32 {
            status(|| {
                let shape = domain(d, h, w, n)?;
                if n != m {
                    return Err(INVALID);
                }
                disjoint(&[
                    range(src, size(n)?)?,
                    range(dst, size(m)?)?,
                    range(work, size(len)?)?,
                ])?;
                // SAFETY: ranges checked above. A trailing incomplete triple is unused.
                unsafe {
                    morphology::edt_with_workspace_into(
                        View::new(slice::from_raw_parts(src, size(n)?), shape)
                            .map_err(|_| INVALID)?,
                        slice::from_raw_parts_mut(work.cast(), size(len)? / 3),
                        ViewMut::new(slice::from_raw_parts_mut(dst, size(m)?), shape)
                            .map_err(|_| INVALID)?,
                    )
                    .map_err(|_| INVALID)
                }
            })
        }
    };
}

macro_rules! boxes {
    ($name:ident,$t:ty,$dim:literal) => {
        /// # Safety
        /// Supply live labels, two exclusive Intp tables of coordinates and one byte per row.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: u64,
            h: u64,
            w: u64,
            src: *const $t,
            n: u64,
            rows: u64,
            lo: *mut [usize; $dim],
            hi: *mut [usize; $dim],
            present: *mut u8,
        ) -> i32 {
            status(|| {
                // The YX ABI carries (height, width, 1). Only image axes
                // belong to the Rust view and its coordinate tables.
                if $dim == 2 && w != 1 {
                    return Err(INVALID);
                }
                let dims = domain(d, h, w, n)?.extents();
                let shape = Shape::new(std::array::from_fn(|i| dims[i])).map_err(|_| INVALID)?;
                let rows = size(rows)?;
                let input = range(src, size(n)?)?;
                if rows == 0 {
                    return Ok(());
                }
                disjoint(&[
                    input,
                    range(lo, rows)?,
                    range(hi, rows)?,
                    range(present, rows)?,
                ])?;
                // SAFETY: checked count, alignment and pairwise disjointness.
                unsafe {
                    morphology::bounding_boxes_into(
                        View::new(slice::from_raw_parts(src, size(n)?), shape)
                            .map_err(|_| INVALID)?,
                        slice::from_raw_parts_mut(lo, rows),
                        slice::from_raw_parts_mut(hi, rows),
                        slice::from_raw_parts_mut(present, rows),
                    )
                    .map_err(|_| INVALID)
                }
            })
        }
    };
}

fn sample_exterior(mode: u8) -> Result<Exterior, i32> {
    Ok(match mode {
        0 => Exterior::Constant,
        1 => Exterior::Nearest,
        2 => Exterior::GridConstant,
        _ => return Err(INVALID),
    })
}

// SAFETY: caller provides immutable coordinate/transform storage for the call.
unsafe fn sample_mapping<'a>(
    operation: u8,
    [a, b, c]: [*const f64; 3],
    len: usize,
    target: &Range<usize>,
) -> Result<Mapping<'a>, i32> {
    // SAFETY: read checks alignment and overlap with the exclusive target.
    unsafe {
        Ok(match operation {
            0 | 1 => Mapping::Zoom {
                grid: operation == 1,
            },
            2 => Mapping::Affine(read(a.cast::<[[f64; 4]; 3]>(), 1, target)?[0]),
            3 => Mapping::Points(
                if a.is_null() {
                    None
                } else {
                    Some(read(a, len, target)?)
                },
                read(b, len, target)?,
                read(c, len, target)?,
            ),
            _ => return Err(INVALID),
        })
    }
}

// Python describes a shear by signed endpoint displacements in ZYX order.
// Convert the descriptor once per call, before entering the affine sampler.
fn shear_mapping(shifts: [[f64; 3]; 3], shape: Shape<3>) -> Result<Mapping<'static>, i32> {
    let dims = shape.extents();
    let mut slopes = [[0.; 3]; 3];
    let mut offset = [0.; 3];
    for (i, row) in shifts.into_iter().enumerate() {
        for (j, shift) in row.into_iter().enumerate() {
            if shift.fract() != 0. || shift.abs() > (1u64 << 52) as f64 || (i == j && shift != 0.) {
                return Err(INVALID);
            }
            if dims[j] > 1 {
                slopes[2 - i][2 - j] = 2. * shift / (dims[j] - 1) as f64;
            }
            offset[2 - i] -= shift;
        }
    }
    let mut map = chunkprocessing::Affine3::shear(slopes).map_err(|_| INVALID)?;
    map.translation = offset;
    Ok(map.into())
}

// Strided calls pass the reachable storage length rather than logical count.
// The core validates offsets against that span before the first destination store.
// Dense inputs carry their extents. Interleaved channels need the explicit
// strides and shape because the innermost step may exceed one element.
macro_rules! sample_source {
    ($input:expr, $shape:expr) => {
        View::new($input, $shape).map_err(|_| INVALID)?
    };
    ($input:expr, $shape:expr, $steps:ident) => {
        $input
    };
}

macro_rules! input_shape {
    ($d:expr,$h:expr,$w:expr,$n:expr) => {
        domain($d, $h, $w, $n)
    };
    ($d:expr,$h:expr,$w:expr,$n:expr,$strides:ident) => {
        Shape::new([$d, $h, $w]).map_err(|_| INVALID)
    };
}
fn pitches<T>(steps: [u64; 3]) -> Result<[usize; 3], i32> {
    if steps
        .iter()
        .any(|&v| v == 0 || v > (isize::MAX as usize / size_of::<T>()) as u64)
    {
        return Err(INVALID);
    }
    Ok([size(steps[0])?, size(steps[1])?, size(steps[2])?])
}

macro_rules! sample {
    ($name:ident,$t:ty,$mask:expr) => {
        sample!($name, $t, $mask, resample_into);
    };
    ($name:ident,$t:ty,$mask:expr,$apply:ident $(,$steps:ident)?) => {
        /// # Safety
        /// Provide live immutable input and mapping arrays, exclusive output.
        /// Affine takes 12 doubles at a, shear takes nine. Points use m doubles per axis.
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
            dst: *mut $t,
            m: u64,
            operation: u8,
            order: u8,
            mode: u8,
            fill: f64,
            a: *const f64,
            b: *const f64,
            c: *const f64,
            $($steps: *const u64,)?
        ) -> i32 {
            status(|| {
                let shape = input_shape!(d, h, w, n $(, $steps)?)?;
                let output = domain(od, oh, ow, m)?;
                let target = range(dst, size(m)?)?;
                let interpolation = match order {
                    0 => Interpolation::Nearest,
                    1 if !$mask => Interpolation::Linear,
                    _ => return Err(INVALID),
                };
                let exterior = sample_exterior(mode)?;
                // SAFETY: read checks every immutable span against the destination.
                unsafe {
                    let input = read(src, size(n)?, &target)?;
                    let mapping = if operation == 4 {
                        if shape != output || exterior != Exterior::Nearest {
                            return Err(INVALID);
                        }
                        shear_mapping(read(a.cast::<[[f64; 3]; 3]>(), 1, &target)?[0], shape)?
                    } else {
                        sample_mapping(operation, [a, b, c], size(m)?, &target)?
                    };
                    resampling::$apply(
                        sample_source!(input, shape $(, $steps)?),
                        $(shape, pitches::<$t>(volume::triple(
                            $steps, (dst, m), (std::ptr::null_mut::<u64>(), 0),
                        )?)?,)?
                        mapping,
                        Options {
                            interpolation,
                            exterior,
                            fill,
                        },
                        ViewMut::new(slice::from_raw_parts_mut(dst, size(m)?), output)
                            .map_err(|_| INVALID)?,
                    )
                    .map_err(|_| INVALID)
                }
            })
        }
    };
}

boxes!(cp_v1_boxes_i32, i32, 3);
boxes!(cp_v1_boxes_yx_i32, i32, 2);
boxes!(cp_v1_boxes_intp, isize, 3);
boxes!(cp_v1_boxes_yx_intp, isize, 2);
macro_rules! float_bounds {
    ($name:ident,$t:ty) => {
        /// # Safety
        /// Provide n live immutable samples and four exclusive doubles.
        #[no_mangle]
        pub unsafe extern "C" fn $name(src: *const $t, n: u64, result: *mut f64) -> i32 {
            status(|| {
                // SAFETY: check the entire result against the input before writing.
                let a = unsafe { read(src, size(n)?, &range(result, 4)?)? };
                let (lo, hi, bad, neg) = resampling::float_bounds(a).map_err(|_| INVALID)?;
                unsafe {
                    result
                        .cast::<[f64; 4]>()
                        .write([lo, hi, bad as u8 as f64, neg as u8 as f64]);
                }
                Ok(())
            })
        }
    };
}
float_bounds!(cp_v1_float_bounds_f32, f32);
float_bounds!(cp_v1_float_bounds_f64, f64);

macro_rules! spline {
    ($name:ident,$t:ty) => {spline!($name,$t,resample_with_workspace_into);};
    ($name:ident,$t:ty,$apply:ident $(,$steps:ident)?) => {
        /// # Safety
        /// Provide immutable samples and mapping arrays, exclusive output and coefficients.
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
            dst: *mut $t,
            m: u64,
            operation: u8,
            order: u8,
            mode: u8,
            fill: f64,
            a: *const f64,
            b: *const f64,
            c: *const f64,
            rank: u8,
            work: *mut f64,
            len: u64,
            $($steps: *const u64,)?
        ) -> i32 {
            status(|| {
                let shape = input_shape!(d, h, w, n $(, $steps)?)?;
                let output = domain(od, oh, ow, m)?;
                let plan = resampling::Spline {
                    rank: rank.into(),
                    order,
                    exterior: sample_exterior(mode)?,
                    fill,
                };
                let (n, m, len) = (size(n)?, size(m)?, size(len)?);
                let target = range(dst, m)?;
                let scratch = range(work, len)?;
                separate(&target, &scratch)?;
                separate(&range(src, n)?, &scratch)?;
                // SAFETY: validate immutable mapping spans against both exclusive ranges
                // before creating any mutable borrow, even for caller-supplied scratch.
                unsafe {
                    let input = read(src, n, &target)?;
                    sample_mapping(operation, [a, b, c], m, &scratch)?;
                    let map = sample_mapping(operation, [a, b, c], m, &target)?;
                    plan.$apply(
                        sample_source!(input, shape $(, $steps)?),
                        $(shape, pitches::<$t>(volume::triple(
                            $steps, (dst, m as u64), (work, len as u64),
                        )?)?,)?
                        map,
                        slice::from_raw_parts_mut(work, len),
                        ViewMut::new(slice::from_raw_parts_mut(dst, m), output)
                            .map_err(|_| INVALID)?,
                    )
                    .map_err(|_| INVALID)
                }
            })
        }
    };
}

// Each row lists the available entry points for a pixel type. All point
// samplers use the same validated mapping for dense and strided storage.
macro_rules! spatial {
    ($t:ty, $dense:ident, $strided:ident, $label:ident, $edt:ident $(, $spline:ident, $spline_steps:ident)?) => {
        segmentation!($label, $edt, $t);
        sample!($dense, $t, false);
        sample!($strided, $t, false, resample_strided_into, steps);
        $(
            spline!($spline, $t);
            spline!($spline_steps, $t, resample_strided_with_workspace_into, steps);
        )?
    };
}
spatial!(
    u8,
    cp_v1_sample_u8,
    cp_v1_sample_strided_u8,
    cp_v1_label_u8,
    cp_v1_edt_u8,
    cp_v1_spline_u8,
    cp_v1_spline_strided_u8
);
spatial!(
    i8,
    cp_v1_sample_i8,
    cp_v1_sample_strided_i8,
    cp_v1_label_i8,
    cp_v1_edt_i8,
    cp_v1_spline_i8,
    cp_v1_spline_strided_i8
);
spatial!(
    u16,
    cp_v1_sample_u16,
    cp_v1_sample_strided_u16,
    cp_v1_label_u16,
    cp_v1_edt_u16,
    cp_v1_spline_u16,
    cp_v1_spline_strided_u16
);
spatial!(
    i16,
    cp_v1_sample_i16,
    cp_v1_sample_strided_i16,
    cp_v1_label_i16,
    cp_v1_edt_i16,
    cp_v1_spline_i16,
    cp_v1_spline_strided_i16
);
spatial!(
    u32,
    cp_v1_sample_u32,
    cp_v1_sample_strided_u32,
    cp_v1_label_u32,
    cp_v1_edt_u32,
    cp_v1_spline_u32,
    cp_v1_spline_strided_u32
);
spatial!(
    i32,
    cp_v1_sample_i32,
    cp_v1_sample_strided_i32,
    cp_v1_label_i32,
    cp_v1_edt_i32,
    cp_v1_spline_i32,
    cp_v1_spline_strided_i32
);
spatial!(
    f32,
    cp_v1_sample_f32,
    cp_v1_sample_strided_f32,
    cp_v1_label_f32,
    cp_v1_edt_f32,
    cp_v1_spline_f32,
    cp_v1_spline_strided_f32
);
spatial!(
    f64,
    cp_v1_sample_f64,
    cp_v1_sample_strided_f64,
    cp_v1_label_f64,
    cp_v1_edt_f64,
    cp_v1_spline_f64,
    cp_v1_spline_strided_f64
);
spatial!(
    u64,
    cp_v1_sample_u64,
    cp_v1_sample_strided_u64,
    cp_v1_label_u64,
    cp_v1_edt_u64
);
spatial!(
    i64,
    cp_v1_sample_i64,
    cp_v1_sample_strided_i64,
    cp_v1_label_i64,
    cp_v1_edt_i64
);
sample!(cp_v1_sample_mask, volume::Mask, true);
sample!(
    cp_v1_sample_strided_mask,
    volume::Mask,
    true,
    resample_strided_into,
    steps
);
