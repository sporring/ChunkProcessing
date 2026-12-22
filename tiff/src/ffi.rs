//! Private ABI. Callers own valid disjoint arguments, exclusively borrow
//! handles and consume each exactly once. No reference escapes a call.
use super::*;
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {static MESSAGE:RefCell<CString>=RefCell::default();}
fn call(f: impl FnOnce() -> Result<()>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        result => {
            let Error(code, text) = match result {
                Ok(Err(e)) => e,
                _ => Error(8, "panic in TIFF kernel".into()),
            };
            MESSAGE.with(|m| *m.borrow_mut() = CString::new(text).unwrap_or_default());
            code
        }
    }
}
#[no_mangle]
extern "C" fn cp_tiff_v1_error() -> *const c_char {
    MESSAGE.with(|m| m.borrow().as_ptr())
}
fn check<T>(p: *const T) -> Result<()> {
    if p.is_null() || !p.is_aligned() {
        Err(invalid("null or misaligned argument"))
    } else {
        Ok(())
    }
}
fn range(p: *const u8, n: usize) -> Result<()> {
    if n > isize::MAX as usize || (p as usize).checked_add(n).is_none() {
        return Err(limit());
    }
    check(p)
}
unsafe fn path<'a>(p: *const c_char) -> Result<&'a Path> {
    check(p)?;
    Ok(Path::new(
        CStr::from_ptr(p)
            .to_str()
            .map_err(|_| invalid("expected UTF-8 path"))?,
    ))
}
fn index(i: u64) -> Result<usize> {
    usize::try_from(i).map_err(|_| invalid("page index overflow"))
}

#[no_mangle]
unsafe extern "C" fn cp_tiff_v1_open(
    p: *const c_char,
    page_bytes: u64,
    block_bytes: u64,
    tiles: u32,
    out: *mut *mut Reader,
    count: *mut u64,
) -> i32 {
    call(|| {
        check(out)?;
        check(count)?;
        let reader = Reader::open(
            path(p)?,
            Limits {
                page_bytes,
                block_bytes,
                allow_tiles: tiles != 0,
            },
        )?;
        count.write(reader.page_count() as u64);
        out.write(Box::into_raw(Box::new(reader)));
        Ok(())
    })
}
#[no_mangle]
unsafe extern "C" fn cp_tiff_v1_info(r: *const Reader, i: u64, out: *mut PageInfo) -> i32 {
    call(|| {
        check(r)?;
        check(out)?;
        out.write((*r).page_info(index(i)?)?);
        Ok(())
    })
}
#[no_mangle]
unsafe extern "C" fn cp_tiff_v1_description(
    r: *const Reader,
    i: u64,
    out: *mut u8,
    n: usize,
) -> i32 {
    call(|| {
        check(r)?;
        let s = (*r).description(index(i)?)?.unwrap_or_default();
        if s.len() != n {
            return Err(invalid("wrong description length"));
        }
        if n != 0 {
            range(out, n)?;
            std::ptr::copy_nonoverlapping(s.as_ptr(), out, n);
        }
        Ok(())
    })
}
#[no_mangle]
unsafe extern "C" fn cp_tiff_v1_read(
    r: *const Reader,
    i: u64,
    l: Layout,
    out: *mut u8,
    n: usize,
) -> i32 {
    call(|| {
        check(r)?;
        range(out, n)?;
        (*r).read_page_into(index(i)?, l, std::slice::from_raw_parts_mut(out, n))
    })
}
#[no_mangle]
unsafe extern "C" fn cp_tiff_v1_close(r: *mut Reader) -> i32 {
    call(|| {
        check(r)?;
        drop(Box::from_raw(r));
        Ok(())
    })
}
#[no_mangle]
unsafe extern "C" fn cp_tiff_v1_create(
    p: *const c_char,
    opts: Options,
    out: *mut *mut Writer,
) -> i32 {
    call(|| {
        check(out)?;
        out.write(Box::into_raw(Box::new(Writer::create(path(p)?, opts)?)));
        Ok(())
    })
}
#[no_mangle]
unsafe extern "C" fn cp_tiff_v1_create_direct(
    p: *const c_char,
    opts: Options,
    out: *mut *mut Writer,
) -> i32 {
    call(|| {
        check(out)?;
        out.write(Box::into_raw(Box::new(Writer::create_direct(
            path(p)?,
            opts,
        )?)));
        Ok(())
    })
}
#[no_mangle]
unsafe extern "C" fn cp_tiff_v1_write(
    w: *mut Writer,
    l: Layout,
    src: *const u8,
    n: usize,
    text: *const u8,
    len: usize,
) -> i32 {
    call(|| {
        check(w)?;
        let result = (|| {
            range(src, n)?;
            let desc = if len == 0 {
                ""
            } else {
                range(text, len)?;
                std::str::from_utf8(std::slice::from_raw_parts(text, len))
                    .map_err(|_| invalid("invalid description"))?
            };
            (*w).write_page(l, std::slice::from_raw_parts(src, n), desc)
        })();
        if result.is_err() {
            (*w).poison();
        }
        result
    })
}
#[no_mangle]
unsafe extern "C" fn cp_tiff_v1_finish(w: *mut Writer, out: *mut Finished) -> i32 {
    call(|| {
        check(w)?;
        let writer = Box::from_raw(w);
        check(out)?;
        out.write(writer.finish()?);
        Ok(())
    })
}
#[no_mangle]
unsafe extern "C" fn cp_tiff_v1_abort(w: *mut Writer) -> i32 {
    call(|| {
        check(w)?;
        Box::from_raw(w).abort()
    })
}
