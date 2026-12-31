//! Plane-local scans and caller-coordinated label joins.
use super::*;
use chunkprocessing::{
    morphology::{self, LabelScan},
    ImageError,
};

fn failure(error: ImageError) -> i32 {
    if error == ImageError::Overflow {
        OVERFLOW
    } else {
        INVALID
    }
}

/// # Safety
/// Caller provides one writable count.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_slab_parent_len(d: u64, h: u64, w: u64, count: *mut u64) -> i32 {
    status(|| {
        range(count, 1)?;
        let shape = Shape::new([d, h, w]).map_err(failure)?;
        let n = morphology::slab_parent_len::<u64>(shape).map_err(failure)?;
        // SAFETY: count is a checked, caller-owned writable scalar.
        unsafe { count.write(n as u64) };
        Ok(())
    })
}

macro_rules! exports {
    ($t:ty,$scan:ident,$merge:ident,$compact:ident,$remap:ident) => {
        /// # Safety
        /// Keep active buffers live and initialized. The previous pointer
        /// is ignored for zero length. Output, parents and count are exclusive.
        #[no_mangle]
        pub unsafe extern "C" fn $scan(
            h: u64,
            w: u64,
            mask: *const u8,
            n: u64,
            previous: *const $t,
            m: u64,
            used: u64,
            parents: *mut $t,
            len: u64,
            labels: *mut $t,
            out_len: u64,
            count: *mut u64,
        ) -> i32 {
            status(|| {
                let shape = Shape::new([h, w]).map_err(failure)?;
                let (n, m, len, out_len) = (size(n)?, size(m)?, size(len)?, size(out_len)?);
                let writes = [
                    range(parents, len)?,
                    range(labels, out_len)?,
                    range(count, 1)?,
                ];
                disjoint(&writes)?;
                let input = range(mask, n)?;
                for dst in &writes {
                    separate(&input, dst)?;
                }
                let prev = if m == 0 {
                    &[][..]
                } else {
                    let bytes = range(previous, m)?;
                    for dst in &writes {
                        separate(&bytes, dst)?;
                    }
                    // SAFETY: live read-only span disjoint from all writes.
                    unsafe { slice::from_raw_parts(previous, m) }
                };
                // SAFETY: validated ranges above cover every exclusive borrow.
                let scan = unsafe {
                    morphology::label_plane_into(
                        slice::from_raw_parts(mask, n),
                        prev,
                        shape,
                        size(used)?,
                        slice::from_raw_parts_mut(parents, len),
                        slice::from_raw_parts_mut(labels, out_len),
                    )
                }
                .map_err(failure)?;
                let (LabelScan::Complete(n) | LabelScan::Insufficient(n)) = scan;
                // SAFETY: the count scalar is validated and disjoint.
                unsafe { count.write(n as u64) };
                Ok(())
            })
        }

        /// # Safety
        /// Faces must stay readable and the active parent prefix initialized
        /// and exclusively writable for this synchronous call.
        #[no_mangle]
        pub unsafe extern "C" fn $merge(
            left: *const $t,
            n: u64,
            a: u64,
            right: *const $t,
            m: u64,
            b: u64,
            parents: *mut $t,
            len: u64,
        ) -> i32 {
            status(|| {
                let len = size(len)?;
                let output = range(parents, len)?;
                // SAFETY: read checks both faces against the parent range.
                unsafe {
                    morphology::merge_label_faces(
                        read(left, size(n)?, &output)?,
                        size(a)?,
                        read(right, size(m)?, &output)?,
                        size(b)?,
                        slice::from_raw_parts_mut(parents, len),
                    )
                }
                .map_err(failure)
            })
        }

        /// # Safety
        /// Provide an initialized parent table and a separate writable count.
        #[no_mangle]
        pub unsafe extern "C" fn $compact(parents: *mut $t, len: u64, count: *mut u64) -> i32 {
            status(|| {
                let len = size(len)?;
                separate(&range(parents, len)?, &range(count, 1)?)?;
                // SAFETY: checked, disjoint exclusive storage.
                unsafe {
                    let n = morphology::compact_labels(slice::from_raw_parts_mut(parents, len))
                        .map_err(failure)?;
                    count.write(n as u64);
                }
                Ok(())
            })
        }

        /// # Safety
        /// Caller holds exclusive initialized labels and an immutable lookup.
        #[no_mangle]
        pub unsafe extern "C" fn $remap(
            labels: *mut $t,
            n: u64,
            map: *const $t,
            len: u64,
            offset: u64,
        ) -> i32 {
            status(|| {
                let n = size(n)?;
                // SAFETY: read verifies alignment and disjointness before mutation.
                unsafe {
                    let table = read(map, size(len)?, &range(labels, n)?)?;
                    morphology::remap_labels(
                        slice::from_raw_parts_mut(labels, n),
                        table,
                        size(offset)?,
                    )
                }
                .map_err(failure)
            })
        }
    };
}

exports!(
    u32,
    cp_v1_label_plane_u32,
    cp_v1_merge_label_faces_u32,
    cp_v1_compact_labels_u32,
    cp_v1_remap_labels_u32
);
exports!(
    u64,
    cp_v1_label_plane_u64,
    cp_v1_merge_label_faces_u64,
    cp_v1_compact_labels_u64,
    cp_v1_remap_labels_u64
);
