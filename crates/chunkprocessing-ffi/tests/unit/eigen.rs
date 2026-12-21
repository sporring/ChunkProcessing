use super::*;
use crate::{OK, OVERLAP};
use std::ptr;

#[test]
fn preflight_tables_and_empty_index() {
    let a = [1f32, 2.];
    let input = [a.as_ptr(); 6];
    let mut output = [[17f32; 2]; 3];
    let mut table = output.each_mut().map(|x| x.as_mut_ptr());
    let run = |t| unsafe { cp_v1_symmetric_eigenvalues3_f32(input.as_ptr(), t, 2) };
    assert_eq!(run(ptr::null()), INVALID);
    table[2] = table[0].wrapping_add(1);
    assert_eq!(run(table.as_ptr()), OVERLAP);
    table[2] = input.as_ptr().cast_mut().cast::<f32>();
    assert_eq!(run(table.as_ptr()), OVERLAP);
    table[2] = ptr::null_mut();
    assert_eq!(run(table.as_ptr()), INVALID);
    assert_eq!(output, [[17.; 2]; 3]);
    for (i, want) in [(-1, INVALID), (0, OK), (3, INVALID)] {
        assert_eq!(
            unsafe { cp_v1_symmetric_eigenvector3_f32(ptr::null(), ptr::null(), 0, i) },
            want
        );
    }
}
