use crate::*;

#[test]
fn volume_buffers_must_be_disjoint_and_exact() {
    let a = [1u16; 8];
    let mut dst = [77u16; 9];
    let mut work = [55u16; 27];
    let p = dst.as_mut_ptr();
    // SAFETY: valid arrays with intentionally overlapping and short spans.
    unsafe {
        assert_eq!(
            cp_v1_minimum_volume_u16(2, 2, 2, a.as_ptr(), 8, p, 7),
            INVALID
        );
        assert_eq!(
            cp_v1_median_volume_u16(2, 2, 2, a.as_ptr(), 8, 1, 1, p, 8, work.as_mut_ptr(), 26),
            INVALID
        );
        assert_eq!(
            cp_v1_median_volume_u16(2, 2, 2, a.as_ptr(), 8, 1, 0, p, 8, p.add(1), 8),
            OVERLAP
        );
        let sigma = [1.; 3];
        assert_eq!(
            cp_v1_gaussian_volume_u16(
                2,
                2,
                2,
                a.as_ptr(),
                8,
                sigma.as_ptr(),
                std::ptr::null(),
                p,
                8,
                a.as_ptr().cast_mut(),
                8
            ),
            OVERLAP
        );
        assert_eq!(
            cp_v1_gaussian_volume_u16(
                2,
                2,
                2,
                a.as_ptr(),
                8,
                sigma.as_ptr(),
                std::ptr::null(),
                p,
                8,
                std::ptr::null_mut(),
                0
            ),
            INVALID
        );
    }
    assert_eq!(dst, [77; 9]);
    assert_eq!(work, [55; 27]);
}

#[test]
fn array_filters_validate_descriptors_before_writing() {
    let source = [3i32; 6];
    let offsets = [0i32; 3];
    let mut dst = [77i32; 6];
    let mut work = [42i32; 6];
    let ptr = dst.as_mut_ptr();
    let tmp = work.as_mut_ptr();
    let call = |op, desc, n, mode| unsafe {
        cp_v1_neighborhood_volume_i32(
            1,
            2,
            3,
            source.as_ptr(),
            6,
            op,
            desc,
            n,
            mode,
            0.,
            ptr,
            6,
            tmp,
            6,
        )
    };
    assert_eq!(call(0, ptr, 3, 0), OVERLAP);
    assert_eq!(call(0, tmp, 3, 0), OVERLAP);
    assert_eq!(call(0, offsets.as_ptr(), 2, 0), INVALID);
    assert_eq!(call(0, offsets.as_ptr(), 0, 0), INVALID);
    assert_eq!(call(0, offsets.as_ptr(), 3, 6), INVALID);
    assert_eq!(call(8, offsets.as_ptr(), 3, 0), INVALID);
    assert_eq!(dst, [77; 6]);
    assert_eq!(work, [42; 6]);
    // Dense boundary code 5 is Zero as of revision 3.
    assert_eq!(call(0, offsets.as_ptr(), 3, 5), 0);
    assert_eq!(dst, source);
    let mut output = [0f64; 6];
    let p = output.as_mut_ptr();
    unsafe {
        assert_eq!(
            cp_v1_sobel_volume_f64(2, 1, 3, [1.; 6].as_ptr(), 6, 2, p, 6),
            INVALID
        );
        assert_eq!(
            cp_v1_gaussian_mode_volume_f64(
                1,
                2,
                3,
                [1.; 6].as_ptr(),
                6,
                p,
                std::ptr::null(),
                2,
                0.,
                p,
                6,
                std::ptr::null_mut(),
                0
            ),
            OVERLAP
        );
    }
    assert_eq!(output, [0.; 6]);
}

#[test]
fn analysis_checks_all_components_and_descriptor_aliasing() {
    let src = [1f32; 4];
    let mut dst = [[77f32; 4]; 3];
    let mut work = [19f32; 20];
    let mut table = dst.each_mut().map(|line| line.as_mut_ptr());
    let tmp = work.as_mut_ptr();
    let run = |p, count, s| unsafe {
        cp_v1_analysis_volume_f32(1, 2, 2, src.as_ptr(), 4, 0, 0, 1., 0., p, count, 4, tmp, s)
    };
    assert_eq!(run(table.as_ptr(), 2, 20), INVALID);
    assert_eq!(run(table.as_ptr(), 3, 19), INVALID);
    let last = table[2];
    for p in [
        src.as_ptr().cast_mut(),
        table[0],
        tmp,
        table.as_mut_ptr().cast(),
    ] {
        table[2] = p;
        assert_eq!(run(table.as_ptr(), 3, 20), OVERLAP);
    }
    table[2] = last;
    assert_eq!(dst, [[77.; 4]; 3]);
    assert_eq!(work, [19.; 20]);
    assert_eq!(run(table.as_ptr(), 3, 20), OK);
    assert_eq!(dst, [[0.; 4]; 3]);
}

#[test]
fn rectangle_and_promoted_sobel_validate_the_writable_byte_range() {
    let src = [1u16; 4];
    let mut dst = [77u16; 4];
    let mut work = [0u16; 12];
    let shape = [1, 4, 5, 0, 1, 5];
    unsafe {
        assert_eq!(
            cp_v1_rectangle_volume_u16(
                1,
                2,
                2,
                src.as_ptr(),
                4,
                2,
                shape.as_ptr(),
                6,
                0,
                0.,
                dst.as_mut_ptr(),
                4,
                work.as_mut_ptr(),
                12
            ),
            INVALID
        );
        let mut data = [1f64; 4];
        let ptr = data.as_mut_ptr();
        assert_eq!(
            cp_v1_sobel_volume_i32(1, 2, 2, ptr.add(2).cast(), 4, 2, ptr, 4),
            OVERLAP
        );
        assert_eq!(data, [1.; 4]);
    }
    assert_eq!(dst, [77; 4]);
}

#[test]
fn sampling_checks_the_reachable_span_and_parameter_table() {
    let a = [1u16, 99, 2, 99, 3, 99, 4];
    let mut out = [77u16; 4];
    let p = out.as_mut_ptr();
    let run = |len, steps| unsafe {
        let null = std::ptr::null();
        cp_v1_sample_strided_u16(
            1,
            2,
            2,
            a.as_ptr(),
            len,
            1,
            2,
            2,
            p,
            4,
            0,
            0,
            0,
            0.,
            null,
            null,
            null,
            steps,
        )
    };
    let steps = [1, 4, 2];
    assert_eq!(run(6, steps.as_ptr()), INVALID);
    assert_eq!(run(7, [1, 0, 2].as_ptr()), INVALID);
    assert_eq!(run(7, [1, u64::MAX, 2].as_ptr()), INVALID);
    assert_eq!(run(7, std::ptr::null()), INVALID);
    assert_eq!(out, [77; 4]);
    assert_eq!(run(7, steps.as_ptr()), OK);
    assert_eq!(out, [1, 2, 3, 4]);
}

#[test]
fn reject_obsolete_ascending_tensor_codes_before_writes() {
    let src = [1f32; 4];
    let mut dst = [[77f32; 4]; 12];
    let mut work = [19f32; 32];
    let table = dst.each_mut().map(|line| line.as_mut_ptr());
    for (code, count) in [(2, 6), (3, 12)] {
        let status = unsafe {
            cp_v1_analysis_volume_f32(
                1,
                2,
                2,
                src.as_ptr(),
                4,
                code,
                0,
                1.,
                1.,
                table.as_ptr(),
                count,
                4,
                work.as_mut_ptr(),
                32,
            )
        };
        assert_eq!(status, INVALID);
        assert_eq!(dst, [[77.; 4]; 12]);
        assert_eq!(work, [19.; 32]);
    }
}
