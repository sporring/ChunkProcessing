//! Opaque FFT handles. The binding keeps the handle alive for each call.
//! No input, output or workspace address is retained by a plan.
use super::{disjoint, range, separate, size, status, Shape, INVALID};
use chunkprocessing::fft::{Complex32 as C, Plan};
use std::{
    ffi::c_void,
    mem::{align_of, offset_of, size_of},
    slice,
};

// Both bindings lend native-endian interleaved Float32 pairs directly.
// Guard every pointer cast below against a change in the complex ABI.
const _: () = {
    assert!(size_of::<C>() == 8);
    assert!(align_of::<C>() == align_of::<f32>());
    assert!(offset_of!(C, re) == 0);
    assert!(offset_of!(C, im) == 4);
};

const REAL: u8 = 0;
const COMPLEX: u8 = 1;
const Z: u8 = 2;

struct Handle {
    plan: Plan,
    kind: u8,
    depth: usize,
    spatial: usize,
    spectral: usize,
    scratch: [usize; 3],
}

// SAFETY: private callers supply exclusive writable handle and three counts.
#[no_mangle]
unsafe extern "C" fn cp_v1_fft_plan(
    kind: u8,
    d: u64,
    h: u64,
    w: u64,
    out: *mut *mut c_void,
    info: *mut u64,
) -> i32 {
    status(|| {
        disjoint(&[range(out, 1)?, range(info, 3)?])?;
        let shape = Shape::new([d, h, w]).map_err(|_| INVALID)?;
        let [d, h, w] = [size(d)?, size(h)?, size(w)?];
        let plan = match kind {
            REAL => Plan::real(shape),
            COMPLEX => Plan::complex(shape),
            Z if h == 1 && w == 1 => Plan::complex_1d(d),
            _ => return Err(INVALID),
        }
        .map_err(|_| INVALID)?;
        // The plan checked the complex volume byte count and individual axes.
        let spatial = d * h * w * if kind == REAL { 1 } else { 2 };
        let spectral = 2 * d * h * if kind == REAL { w / 2 + 1 } else { w };
        let f = 2 * plan.forward_work_len();
        let b = 2 * plan.inverse_work_len();
        let scratch = if kind == REAL {
            [f + w, b + spectral, b]
        } else {
            [f, b, b]
        };
        let handle = Box::new(Handle {
            plan,
            kind,
            depth: d,
            spatial,
            spectral,
            scratch,
        });
        // SAFETY: both checked outputs are exclusive and live.
        unsafe {
            info.cast::<[u64; 3]>().write(scratch.map(|n| n as u64));
            out.write(Box::into_raw(handle).cast());
        }
        Ok(())
    })
}

#[no_mangle]
unsafe extern "C" fn cp_v1_fft_free(handle: *mut c_void) -> i32 {
    status(|| {
        if !handle.is_null() {
            // SAFETY: the owner releases the original Box exactly once after all calls.
            unsafe {
                drop(Box::from_raw(handle.cast::<Handle>()));
            }
        }
        Ok(())
    })
}

// Caller supplies a live handle and disjoint buffers for the synchronous call.
// Only op 2 may mutate src. Ops 3 through 6 use dst as both input and output.
#[no_mangle]
unsafe extern "C" fn cp_v1_fft_execute(
    handle: *const c_void,
    op: u8,
    src: *mut f32,
    n: u64,
    dst: *mut f32,
    m: u64,
    work: *mut f32,
    len: u64,
) -> i32 {
    status(|| {
        let (n, m, len) = (size(n)?, size(m)?, size(len)?);
        let plan_range = range(handle.cast::<Handle>(), 1)?;
        let target = range(dst, m)?;
        let scratch = range(work, len)?;
        if op <= 2 {
            disjoint(&[range(src, n)?, target, scratch, plan_range])?;
        } else {
            if n != 0 || !src.is_null() {
                return Err(INVALID);
            }
            disjoint(&[target, scratch, plan_range])?;
        }
        // SAFETY: the matched wrapper holds the opaque handle through execution.
        let p = unsafe { &*handle.cast::<Handle>() };
        let inverse = matches!(op, 1 | 2 | 4 | 6);
        let valid = match op {
            0 if p.kind != Z => n == p.spatial && m == p.spectral,
            1 | 2 if p.kind != Z && (op == 1 || p.kind == REAL) => {
                n == p.spectral && m == p.spatial
            }
            3 | 4 if p.kind == Z => m % (2 * p.depth) == 0,
            5 | 6 if p.kind == COMPLEX => m == p.spatial,
            _ => false,
        };
        let idx = if op == 2 { 2 } else { inverse as usize };
        if !valid || len < p.scratch[idx] {
            return Err(INVALID);
        }
        let count = if inverse {
            p.plan.inverse_work_len()
        } else {
            p.plan.forward_work_len()
        };
        // SAFETY: lengths in floats were checked before forming references.
        // Complex32 is a C-layout pair of floats with float alignment. The
        // scratch prefix is exclusive and all tail uses start after it.
        unsafe {
            let tmp = slice::from_raw_parts_mut(work.cast::<C>(), count);
            let tail = work.add(2 * count);
            match (p.kind, op) {
                (REAL, 0) => p.plan.forward_real_into(
                    slice::from_raw_parts(src, n),
                    slice::from_raw_parts_mut(tail, p.scratch[0] - 2 * count),
                    tmp,
                    slice::from_raw_parts_mut(dst.cast(), m / 2),
                ),
                (REAL, 1) => p.plan.inverse_real_into(
                    slice::from_raw_parts(src.cast(), n / 2),
                    slice::from_raw_parts_mut(tail.cast(), n / 2),
                    tmp,
                    slice::from_raw_parts_mut(dst, m),
                ),
                (REAL, 2) => p.plan.inverse_real_destructive_into(
                    slice::from_raw_parts_mut(src.cast(), n / 2),
                    tmp,
                    slice::from_raw_parts_mut(dst, m),
                ),
                (COMPLEX, 0 | 1) => {
                    let input = slice::from_raw_parts(src.cast(), n / 2);
                    let output = slice::from_raw_parts_mut(dst.cast(), m / 2);
                    if inverse {
                        p.plan.inverse_into(input, tmp, output)
                    } else {
                        p.plan.forward_into(input, tmp, output)
                    }
                }
                _ => {
                    let data = slice::from_raw_parts_mut(dst.cast(), m / 2);
                    if inverse {
                        p.plan.inverse_in_place(data, tmp)
                    } else {
                        p.plan.forward_in_place(data, tmp)
                    }
                }
            }
            .map_err(|_| INVALID)
        }
    })
}

#[repr(C)]
struct Slab {
    data: *mut f32,
    len: u64,
    z: u64,
}

#[repr(transparent)]
struct Checked(Slab);

impl AsMut<[C]> for Checked {
    fn as_mut(&mut self) -> &mut [C] {
        // SAFETY: only constructed after validation of all exclusive active spans.
        unsafe { slice::from_raw_parts_mut(self.0.data.cast(), self.0.len as usize / 2) }
    }
}

#[no_mangle]
unsafe extern "C" fn cp_v1_fft_z_slabs(
    handle: *const c_void,
    inverse: u8,
    table: *mut Slab,
    count: u64,
    columns: u64,
    work: *mut f32,
    len: u64,
) -> i32 {
    status(|| {
        let (count, columns, len) = (size(count)?, size(columns)?, size(len)?);
        let reserved = [
            range(handle.cast::<Handle>(), 1)?,
            range(table, count)?,
            range(work, len)?,
        ];
        disjoint(&reserved)?;
        // SAFETY: caller supplies a live plan and initialized descriptor table.
        let p = unsafe { &*handle.cast::<Handle>() };
        if p.kind != Z
            || inverse > 1
            || columns == 0
            || len < p.scratch[inverse as usize]
            || count > p.depth
        {
            return Err(INVALID);
        }
        let stride = columns.checked_mul(2).ok_or(INVALID)?;
        let slabs = unsafe { slice::from_raw_parts(table, count) };
        let mut depth = 0usize;
        for (i, s) in slabs.iter().enumerate() {
            let n = size(s.len)?;
            let r = range(s.data, n)?;
            if s.z != depth as u64 || n % stride != 0 {
                return Err(INVALID);
            }
            depth = depth.checked_add(n / stride).ok_or(INVALID)?;
            for other in &reserved {
                separate(&r, other)?;
            }
            for other in &slabs[..i] {
                separate(&r, &range(other.data, size(other.len)?)?)?;
            }
        }
        if depth != p.depth {
            return Err(INVALID);
        }
        // SAFETY: descriptors, active samples and scratch are disjoint, aligned
        // and live. The table is exclusively borrowed for this call.
        unsafe {
            let blocks = slice::from_raw_parts_mut(table.cast::<Checked>(), count);
            let tmp = slice::from_raw_parts_mut(work.cast(), len / 2);
            if inverse != 0 {
                p.plan.inverse_1d_in_place(blocks, columns, tmp)
            } else {
                p.plan.forward_1d_in_place(blocks, columns, tmp)
            }
            .map_err(|_| INVALID)
        }
    })
}
