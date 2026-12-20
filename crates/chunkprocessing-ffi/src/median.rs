//! One clipped, borrowed Z interval and two caller-owned writable spans.
use super::*;
use chunkprocessing::filters::{
    median_into, median_scratch_len, median_scratch_len_for, MedianSample,
};

const MAX_RADIUS: u32 = 31;
const MAX_INPUTS: usize = 2 * MAX_RADIUS as usize + 1;

fn requirements(depth: u64, z: u64, radius: u32) -> Result<[u64; 3], i32> {
    if radius > MAX_RADIUS || z >= depth {
        return Err(INVALID);
    }
    let n = median_scratch_len(radius as usize).map_err(|_| INVALID)?;
    let first = z.saturating_sub(radius as u64);
    let end = (z + 1).saturating_add(radius as u64).min(depth);
    Ok([first, end - first, n as u64])
}

/// # Safety
/// Caller provides an exclusive writable triple of u64 values.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_median_requirements(
    depth: u64,
    z: u64,
    radius: u32,
    triple: *mut u64,
) -> i32 {
    status(|| {
        range(triple, 3)?;
        let result = requirements(depth, z, radius)?;
        // SAFETY: checked range. Caller supplies exclusive storage.
        unsafe { triple.cast::<[u64; 3]>().write(result) };
        Ok(())
    })
}

fn exact_requirements(shape: Shape<3>, z: u64, radius: u32) -> Result<[u64; 3], i32> {
    let [first, count, _] = requirements(shape.extents()[0], z, radius)?;
    let n = median_scratch_len_for(shape, radius as usize).map_err(|_| INVALID)?;
    Ok([first, count, n as u64])
}

/// # Safety
/// Caller provides an exclusive writable triple of u64 values.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_median_requirements_for(
    depth: u64,
    height: u64,
    width: u64,
    z: u64,
    radius: u32,
    triple: *mut u64,
) -> i32 {
    status(|| {
        range(triple, 3)?;
        let domain = Shape::new([depth, height, width]).map_err(|_| INVALID)?;
        let info = exact_requirements(domain, z, radius)?;
        // SAFETY: checked range. Caller supplies exclusive storage.
        unsafe { triple.cast::<[u64; 3]>().write(info) };
        Ok(())
    })
}

// SAFETY: the caller provides initialized storage for all active ranges.
unsafe fn apply<T: MedianSample>(
    shape: [u64; 3],
    z: u64,
    (planes, count): (*const Plane<T>, u64),
    radius: u32,
    (dst, len): (*mut T, u64),
    (scratch, scratch_len): (*mut T, u64),
) -> Result<(), i32> {
    let [_, height, width] = shape;
    let domain = Shape::new(shape).map_err(|_| INVALID)?;
    let [first, needed, n] = exact_requirements(domain, z, radius)?;
    if count != needed || scratch_len < n || height.checked_mul(width) != Some(len) {
        return Err(INVALID);
    }
    let pixels = size(len)?;
    let work = size(scratch_len)?;
    let outputs = [range(dst, pixels)?, range(scratch, work)?];
    disjoint(&outputs)?;
    // SAFETY: validate both output ranges against the table and every
    // immutable input before taking any mutable reference.
    let table = unsafe { read(planes, size(count)?, &outputs[0])? };
    disjoint(&[range(planes, table.len())?, outputs[1].clone()])?;
    let extent = [1, height, width];
    let view = |i: usize| {
        let p = &table[i];
        if p.z != first + i as u64 || p.len != len {
            return Err(INVALID);
        }
        disjoint(&[range(p.data, pixels)?, outputs[1].clone()])?;
        // SAFETY: caller holds this descriptor's storage until return.
        let samples = unsafe { read(p.data, pixels, &outputs[0])? };
        ImageView::new(samples, extent)
            .and_then(|v| v.at([p.z, 0, 0]))
            .map_err(|_| INVALID)
    };
    let mut views = [view(0)?; MAX_INPUTS];
    for (i, v) in views[..table.len()].iter_mut().enumerate().skip(1) {
        *v = view(i)?;
    }
    let src = Window::slabs(domain, 0, &views[..table.len()]).map_err(|_| INVALID)?;
    // SAFETY: both spans are live, initialized, checked and exclusive.
    let out = unsafe { slice::from_raw_parts_mut(dst, pixels) };
    let buf = unsafe { slice::from_raw_parts_mut(scratch, work) };
    let target = ImageViewMut::new(out, extent)
        .and_then(|v| v.at([z, 0, 0]))
        .map_err(|_| INVALID)?;
    median_into(src, radius as usize, target, buf).map_err(|_| INVALID)
}

macro_rules! median_export {
    ($name:ident,$ty:ty) => {
        /// # Safety
        /// Keep descriptors and samples immutable and live. Supply initialized,
        /// writable destination and scratch with exclusive access through return.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            depth: u64,
            height: u64,
            width: u64,
            z: u64,
            planes: *const Plane<$ty>,
            count: u64,
            radius: u32,
            dst: *mut $ty,
            len: u64,
            scratch: *mut $ty,
            scratch_len: u64,
        ) -> i32 {
            // SAFETY: apply validates lengths, coordinates, alignment and aliases.
            status(|| unsafe {
                apply(
                    [depth, height, width],
                    z,
                    (planes, count),
                    radius,
                    (dst, len),
                    (scratch, scratch_len),
                )
            })
        }
    };
}
median_export!(cp_v1_median_u8, u8);
median_export!(cp_v1_median_u16, u16);
median_export!(cp_v1_median_i32, i32);
median_export!(cp_v1_median_f32, f32);
