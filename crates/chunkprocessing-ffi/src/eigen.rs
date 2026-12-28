//! Pointer tables for fixed numbers of separate, equal-length components.
use super::{disjoint, range, separate, size, status, INVALID};
use chunkprocessing::{structure_tensor, ImageError, SymmetricMatrix3};
use std::slice;

// SAFETY: caller supplies readable pointer tables, six initialized inputs
// and N exclusive initialized output allocations, each of n float elements.
unsafe fn batch<const N: usize>(
    inputs: *const *const f32,
    outputs: *const *mut f32,
    n: u64,
    run: impl FnOnce(SymmetricMatrix3<&[f32]>, [&mut [f32]; N]) -> Result<(), ImageError>,
) -> Result<(), i32> {
    let n = size(n)?;
    if n == 0 {
        return run(
            SymmetricMatrix3::from_upper_triangle([&[]; 6]),
            std::array::from_fn(|_| &mut [][..]),
        )
        .map_err(|_| INVALID);
    }
    let tables = [range(inputs, 6)?, range(outputs, N)?];
    // SAFETY: copy the small pointer tables after address and alignment checks.
    let src = unsafe { inputs.cast::<[*const f32; 6]>().read() };
    let dst = unsafe { outputs.cast::<[*mut f32; N]>().read() };
    let mut ranges = std::array::from_fn::<_, N, _>(|_| 0..0);
    for (r, p) in ranges.iter_mut().zip(dst) {
        *r = range(p, n)?;
        for table in &tables {
            separate(r, table)?;
        }
    }
    disjoint(&ranges)?;
    for p in src {
        let r = range(p, n)?;
        for d in &ranges {
            separate(&r, d)?;
        }
    }
    // SAFETY: checked all writable ranges against inputs, tables and each
    // other. The binding holds storage alive until this call returns.
    let a = src.map(|p| unsafe { slice::from_raw_parts(p, n) });
    let b = dst.map(|p| unsafe { slice::from_raw_parts_mut(p, n) });
    run(SymmetricMatrix3::from_upper_triangle(a), b).map_err(|_| INVALID)
}

#[no_mangle]
unsafe extern "C" fn cp_v1_symmetric_eigenvalues3_f32(
    a: *const *const f32,
    b: *const *mut f32,
    n: u64,
) -> i32 {
    status(|| unsafe { batch(a, b, n, structure_tensor::symmetric_eigenvalues3_into) })
}

#[no_mangle]
unsafe extern "C" fn cp_v1_symmetric_eigenvector3_f32(
    a: *const *const f32,
    b: *const *mut f32,
    n: u64,
    index: i32,
) -> i32 {
    status(|| unsafe {
        batch(a, b, n, |x, y| {
            structure_tensor::symmetric_eigenvector3_into(x, index as usize, y)
        })
    })
}

#[no_mangle]
unsafe extern "C" fn cp_v1_symmetric_eigensystem3_f32(
    a: *const *const f32,
    b: *const *mut f32,
    n: u64,
) -> i32 {
    status(|| unsafe { batch(a, b, n, structure_tensor::symmetric_eigensystem3_into) })
}

#[cfg(test)]
#[path = "../tests/unit/eigen.rs"]
mod tests;
