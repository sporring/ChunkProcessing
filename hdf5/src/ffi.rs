//! Private ABI. Pointer lifetime and disjointness are specified in include/hdf5.h.
use super::*;
use std::{
    cell::RefCell,
    ffi::{c_char, CStr, CString},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
    sync::Mutex,
};

enum Handle {
    Read(Reader),
    Write(Mutex<Option<Writer>>),
}

// shape/chunks on open/create, start/count on transfer.
#[repr(C)]
#[derive(Default, Copy, Clone)]
struct Dims {
    first: [u64; 5],
    second: [u64; 5],
    rank: u32,
    dtype: u32,
}
impl Dims {
    fn parts(&self) -> Result<(&[u64], &[u64])> {
        if !(1..=5).contains(&self.rank) {
            return Err("invalid HDF5 rank".into());
        }
        let n = self.rank as usize;
        Ok((&self.first[..n], &self.second[..n]))
    }
}

thread_local! {static ERROR:RefCell<CString>=RefCell::default();}
fn guard<T>(failure: T, run: impl FnOnce() -> Result<T>) -> T {
    let msg = match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(value)) => return value,
        Ok(Err(e)) => e.to_string(),
        Err(_) => "HDF5 operation panicked".into(),
    };
    ERROR.with(|e| *e.borrow_mut() = CString::new(msg.replace('\0', "?")).unwrap_or_default());
    failure
}

#[no_mangle]
extern "C" fn cp_hdf5_v1_error() -> *const c_char {
    ERROR.with(|e| e.borrow().as_ptr())
}

unsafe fn string<'a>(s: *const c_char) -> Result<&'a str> {
    if s.is_null() {
        return Err("missing file or dataset path".into());
    }
    // SAFETY: caller provides a terminated path through the call.
    Ok(unsafe { CStr::from_ptr(s) }.to_str()?)
}

#[no_mangle]
unsafe extern "C" fn cp_hdf5_v1_open(
    path: *const c_char,
    name: *const c_char,
    limit: usize,
    out: *mut Dims,
) -> *mut Handle {
    guard(ptr::null_mut(), || {
        if out.is_null() {
            return Err("missing metadata destination".into());
        }
        let r = Reader::open(unsafe { string(path)? }, unsafe { string(name)? }, limit)?;
        let info = r.info();
        let mut d = Dims {
            rank: info.shape.len() as u32,
            dtype: info.dtype as u32,
            ..Default::default()
        };
        d.first[..info.shape.len()].copy_from_slice(&info.shape);
        d.second[..info.chunks.len()].copy_from_slice(&info.chunks);
        // SAFETY: caller owns writable metadata storage.
        unsafe { out.write(d) };
        Ok(Box::into_raw(Box::new(Handle::Read(r))))
    })
}

fn create<T: Pixel>((path, name, d, opts): (&str, &str, Dims, Options)) -> Result<Writer> {
    let (shape, chunks) = d.parts()?;
    let chunks = if chunks.iter().all(|&x| x == 0) {
        &[]
    } else {
        chunks
    };
    Writer::create::<T>(path, name, shape, chunks, opts)
}

#[no_mangle]
unsafe extern "C" fn cp_hdf5_v1_create(
    path: *const c_char,
    name: *const c_char,
    limit: usize,
    info: *const Dims,
    deflate: u32,
    shuffle: u32,
    sync: u32,
) -> *mut Handle {
    guard(ptr::null_mut(), || {
        if shuffle > 1 || sync > 1 {
            return Err("invalid flags".into());
        }
        let opts = Options {
            deflate,
            shuffle: shuffle != 0,
            sync: sync != 0,
            max_chunk_bytes: limit,
        };
        let d = *unsafe { info.as_ref() }.ok_or("missing dataset layout")?;
        let args = (unsafe { string(path)? }, unsafe { string(name)? }, d, opts);
        let w = dispatch!(d.dtype, create, args)?;
        Ok(Box::into_raw(Box::new(Handle::Write(Mutex::new(Some(w))))))
    })
}

// Only the private ABI entry points below may construct this value. The
// active pin lasts through dispatch and is exclusive for reads into the host.
enum Buffer {
    Dst(*mut u8),
    Src(*const u8),
}
fn transfer<T: Pixel>((h, d, buf, bytes): (&Handle, Dims, Buffer, usize)) -> Result<i32> {
    let (start, count) = d.parts()?;
    if bytes == 0 || bytes > isize::MAX as usize || bytes % std::mem::size_of::<T>() != 0 {
        return Err("invalid active HDF5 byte length".into());
    }
    let len = bytes / std::mem::size_of::<T>();
    match (h, buf) {
        (Handle::Read(r), Buffer::Dst(p)) if !p.is_null() && p.cast::<T>().is_aligned() => {
            // SAFETY: pixel types are full-width numbers, all bit patterns valid.
            r.read_into(start, count, unsafe {
                slice::from_raw_parts_mut(p.cast::<T>(), len)
            })?;
        }
        (Handle::Write(w), Buffer::Src(p)) if !p.is_null() && p.cast::<T>().is_aligned() => {
            let mut slot = w.lock().map_err(|_| "failed writer")?;
            slot.as_mut()
                .ok_or("finished writer")?
                .write(start, count, unsafe {
                    slice::from_raw_parts(p.cast::<T>(), len)
                })?;
        }
        _ => return Err("invalid HDF5 buffer, alignment or access".into()),
    }
    Ok(0)
}

unsafe fn run(h: *const Handle, d: *const Dims, buf: Buffer, bytes: usize) -> i32 {
    guard(-1, || {
        let h = unsafe { h.as_ref() }.ok_or("closed dataset")?;
        let d = *unsafe { d.as_ref() }.ok_or("missing region")?;
        dispatch!(d.dtype, transfer, (h, d, buf, bytes))
    })
}

#[no_mangle]
unsafe extern "C" fn cp_hdf5_v1_read(
    h: *const Handle,
    d: *const Dims,
    p: *mut u8,
    bytes: usize,
) -> i32 {
    unsafe { run(h, d, Buffer::Dst(p), bytes) }
}
#[no_mangle]
unsafe extern "C" fn cp_hdf5_v1_write(
    h: *const Handle,
    d: *const Dims,
    p: *const u8,
    bytes: usize,
) -> i32 {
    unsafe { run(h, d, Buffer::Src(p), bytes) }
}

#[no_mangle]
unsafe extern "C" fn cp_hdf5_v1_finish(h: *const Handle) -> i32 {
    guard(-1, || {
        let Some(Handle::Write(w)) = (unsafe { h.as_ref() }) else {
            return Err("expected writer".into());
        };
        w.lock()
            .map_err(|_| "failed writer")?
            .take()
            .ok_or("finished writer")?
            .finish()?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn cp_hdf5_v1_close(h: *mut Handle) {
    if !h.is_null() {
        guard((), || {
            // SAFETY: one release per successful open or create.
            drop(unsafe { Box::from_raw(h) });
            Ok(())
        })
    }
}
