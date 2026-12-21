//! Pointer and lifetime preconditions are in include/zarr.h.
use super::{Access, Result, ZarrArray};
use std::{
    cell::RefCell,
    ffi::{c_char, CStr, CString},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
};

#[repr(C)]
struct Info {
    shape: [u64; 5],
    chunks: [u64; 5],
    fill: [u8; 16],
    rank: u32,
    item_bytes: u32,
    direct: u32,
    chunk_bytes: usize,
    dtype: *const u8,
    dtype_len: usize,
    json: *const u8,
    json_len: usize,
}

thread_local! {static ERROR:RefCell<CString>=RefCell::default();}

fn guard<T>(failure: T, run: impl FnOnce() -> Result<T>) -> T {
    let msg = match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(value)) => return value,
        Ok(Err(e)) => e.to_string(),
        Err(_) => "Zarr operation panicked".into(),
    };
    ERROR.with(|e| *e.borrow_mut() = CString::new(msg.replace('\0', "?")).unwrap_or_default());
    failure
}

#[no_mangle]
extern "C" fn cp_zarr_v1_error() -> *const c_char {
    ERROR.with(|e| e.borrow().as_ptr())
}

#[no_mangle]
unsafe extern "C" fn cp_zarr_v1_open(
    path: *const c_char,
    mode: u32,
    limit: usize,
    info: *mut Info,
) -> *mut ZarrArray {
    guard(ptr::null_mut(), || {
        if path.is_null() || info.is_null() {
            return Err("null open argument".into());
        }
        let access = match mode {
            0 => Access::ReadOnly,
            1 => Access::Close,
            2 => Access::SyncAll,
            _ => return Err("invalid access".into()),
        };
        // SAFETY: host supplies a terminated UTF-8 path and writable Info.
        let path = unsafe { CStr::from_ptr(path) }.to_str()?;
        let a = Box::new(ZarrArray::open(path, access, limit)?);
        let mut result = Info {
            shape: [0; 5],
            chunks: [0; 5],
            fill: [0; 16],
            rank: a.shape().len() as u32,
            item_bytes: a.fill().len() as u32,
            direct: a.direct() as u32,
            chunk_bytes: a.chunk_bytes(),
            dtype: a.dtype().as_ptr(),
            dtype_len: a.dtype().len(),
            json: a.metadata().as_ptr(),
            json_len: a.metadata().len(),
        };
        result.shape[..a.shape().len()].copy_from_slice(a.shape());
        result.chunks[..a.chunks().len()].copy_from_slice(a.chunks());
        result.fill[..a.fill().len()].copy_from_slice(a.fill());
        unsafe { info.write(result) };
        Ok(Box::into_raw(a))
    })
}

// SAFETY: host holds the handle and both pins through the synchronous call.
// The active span and index must be disjoint for reads into the span.
unsafe fn checked<'a>(
    handle: *const ZarrArray,
    key: *const u64,
    rank: usize,
    data: *const u8,
    bytes: usize,
) -> Result<(&'a ZarrArray, &'a [u64])> {
    let a = unsafe { handle.as_ref() }.ok_or("closed array")?;
    if key.is_null()
        || !key.is_aligned()
        || rank != a.shape().len()
        || data.is_null()
        || bytes != a.chunk_bytes()
    {
        return Err("invalid chunk buffer or index rank".into());
    }
    Ok((a, unsafe { slice::from_raw_parts(key, rank) }))
}

#[no_mangle]
unsafe extern "C" fn cp_zarr_v1_read(
    handle: *const ZarrArray,
    key: *const u64,
    rank: usize,
    data: *mut u8,
    bytes: usize,
) -> i32 {
    guard(-1, || {
        let (a, key) = unsafe { checked(handle, key, rank, data, bytes) }?;
        a.read_chunk_into(key, unsafe { slice::from_raw_parts_mut(data, bytes) })?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn cp_zarr_v1_write(
    handle: *const ZarrArray,
    key: *const u64,
    rank: usize,
    data: *const u8,
    bytes: usize,
) -> i32 {
    guard(-1, || {
        let (a, key) = unsafe { checked(handle, key, rank, data, bytes) }?;
        a.write_chunk(key, unsafe { slice::from_raw_parts(data, bytes) })?;
        Ok(0)
    })
}

#[no_mangle]
unsafe extern "C" fn cp_zarr_v1_read_volume(
    handle: *const ZarrArray,
    data: *mut u8,
    bytes: usize,
) -> i32 {
    guard(-1, || {
        let a = unsafe { handle.as_ref() }.ok_or("closed array")?;
        if data.is_null() || bytes > isize::MAX as usize {
            return Err("invalid volume destination".into());
        }
        // SAFETY: the caller pins an exclusive writable span for this call.
        a.read_into(unsafe { slice::from_raw_parts_mut(data, bytes) })?;
        Ok(0)
    })
}

#[no_mangle]
unsafe extern "C" fn cp_zarr_v1_write_volume(
    handle: *const ZarrArray,
    data: *const u8,
    bytes: usize,
    skip_fill: u32,
) -> i32 {
    guard(-1, || {
        let a = unsafe { handle.as_ref() }.ok_or("closed array")?;
        if data.is_null() || bytes > isize::MAX as usize || skip_fill > 1 {
            return Err("invalid volume source or fill policy".into());
        }
        // SAFETY: the caller pins a readable span for this call.
        a.write(
            unsafe { slice::from_raw_parts(data, bytes) },
            skip_fill == 1,
        )?;
        Ok(0)
    })
}

#[no_mangle]
unsafe extern "C" fn cp_zarr_v1_close(handle: *mut ZarrArray) {
    if !handle.is_null() {
        guard((), || {
            // SAFETY: unique release of a handle returned by open.
            drop(unsafe { Box::from_raw(handle) });
            Ok(())
        })
    }
}
