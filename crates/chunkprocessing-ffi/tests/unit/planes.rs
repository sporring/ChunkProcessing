use crate::*;

#[test]
fn validates_plane_table_and_aliases() {
    let mut pixel = [3.0f32];
    let mut weights = [1.0f32];
    let mut plane = Plane {
        data: pixel.as_ptr(),
        len: 1,
        z: 0,
    };
    let mut out = [77.0f32];
    let call = |table, dst| unsafe {
        cp_v1_convolve(1, 1, 1, 0, table, 1, 1, 1, 1, weights.as_ptr(), 1, dst, 1)
    };
    assert_eq!(call(&plane, pixel.as_mut_ptr()), OVERLAP);
    assert_eq!(call(&plane, weights.as_ptr().cast_mut()), OVERLAP);
    let table = std::ptr::addr_of_mut!(plane);
    assert_eq!(call(table, table.cast()), OVERLAP);
    plane.z = 1;
    assert_eq!(call(&plane, out.as_mut_ptr()), INVALID);
    plane.z = 0;
    plane.len = 0;
    assert_eq!(call(&plane, out.as_mut_ptr()), INVALID);
    assert_eq!(out, [77.0]);
    assert_eq!(pixel, [3.0]);
    plane.len = 1;
    // The ABI count is the active kernel length, even for an oversized pool.
    let pooled = [1.0, 2.0];
    assert_eq!(
        unsafe {
            cp_v1_convolve(
                1,
                1,
                1,
                0,
                &plane,
                1,
                1,
                1,
                1,
                pooled.as_ptr(),
                2,
                out.as_mut_ptr(),
                1,
            )
        },
        INVALID
    );
    assert_eq!(out, [77.0]);
    weights[0] = 2.;
    assert_eq!(
        unsafe {
            cp_v1_convolve(
                1,
                1,
                1,
                0,
                &plane,
                1,
                1,
                1,
                1,
                weights.as_ptr(),
                1,
                out.as_mut_ptr(),
                1,
            )
        },
        OK
    );
    assert_eq!(out, [6.]);
}

#[test]
fn typed_planes_reject_overlap_and_short_buffers() {
    let a = [1u16, 7, 10];
    let mut p = Plane {
        data: a.as_ptr(),
        len: 3,
        z: 0,
    };
    let taps = [0., 1. / 7., -0.5];
    let mut out = [77; 3];
    let call = |table, dst| unsafe {
        cp_v1_convolve_u16(1, 1, 3, 0, table, 1, 1, 1, 3, taps.as_ptr(), 3, dst, 3)
    };
    assert_eq!(call(&p, a.as_ptr().cast_mut()), OVERLAP);
    assert_eq!(call(&p, taps.as_ptr().cast::<u16>().cast_mut()), OVERLAP);
    p.len = 2;
    assert_eq!(call(&p, out.as_mut_ptr()), INVALID);
    assert_eq!(out, [77; 3]);
    p.len = 3;
    assert_eq!(call(&p, out.as_mut_ptr()), OK);
    assert_eq!(out, [0, 1, 0]);
}

#[test]
fn accepts_deep_kernels_and_rejects_coordinate_overflow_before_writing() {
    let a = [4u16];
    let mut dst = [99u16];
    let mut p = Plane {
        data: a.as_ptr(),
        len: 1,
        z: 0,
    };
    unsafe {
        assert_eq!(
            cp_v1_convolve_u16(
                1,
                1,
                1,
                0,
                &p,
                1,
                13,
                1,
                1,
                [1.; 13].as_ptr(),
                13,
                dst.as_mut_ptr(),
                1
            ),
            OK
        );
        assert_eq!(dst, [4]);
        dst[0] = 99;
        assert_eq!(
            cp_v1_convolve_u16(
                1,
                1,
                1,
                0,
                &p,
                1,
                u64::MAX,
                3,
                3,
                [1.; 13].as_ptr(),
                13,
                dst.as_mut_ptr(),
                1
            ),
            INVALID
        );
        p.z = u64::MAX;
        assert_eq!(
            cp_v1_maximum_slabs_u16(u64::MAX, 1, 1, u64::MAX - 1, &p, 1, dst.as_mut_ptr(), 1),
            INVALID
        );
        assert_eq!(
            cp_v1_maximum_slabs_u16(1, 1, 1, 0, std::ptr::null(), 0, dst.as_mut_ptr(), 1),
            INVALID
        );
    }
    assert_eq!(dst, [99]);
}

#[test]
fn axis_checks_ranges_before_writing() {
    let mut range = [99; 2];
    let mut dst = [77f32; 2];
    let mut planes = [Plane {
        data: std::ptr::null(),
        len: 2,
        z: 0,
    }];
    let a = [5f32, 7.];
    planes[0].data = a.as_ptr();
    let t = [1.; 13];
    unsafe {
        assert_eq!(cp_v1_axis_range(15, 1, 2, 13, range.as_mut_ptr()), OK);
        assert_eq!(range, [0, 8]);
        assert_eq!(cp_v1_axis_range(15, 1, 3, 13, range.as_mut_ptr()), INVALID);
        let run = |axis, d| {
            cp_v1_convolve_axis_f32(3, 0, 1, 0, planes.as_ptr(), 1, axis, t.as_ptr(), 13, d, 2)
        };
        assert_eq!(run(0, dst.as_mut_ptr()), INVALID);
        let call = |axis, z, d| {
            cp_v1_convolve_axis_f32(3, 1, 2, z, planes.as_ptr(), 1, axis, t.as_ptr(), 13, d, 2)
        };
        assert_eq!(call(3, 0, dst.as_mut_ptr()), INVALID);
        assert_eq!(call(2, 0, dst.as_mut_ptr()), INVALID);
        assert_eq!(call(1, 1, dst.as_mut_ptr()), INVALID);
        assert_eq!(call(0, 0, a.as_ptr().cast_mut()), OVERLAP);
        assert_eq!(dst, [77.; 2]);
        assert_eq!(call(0, 0, dst.as_mut_ptr()), OK);
        assert_eq!(dst, [12.; 2]);
    }
}
#[test]
fn median_coverage_and_alias_checks_precede_writes() {
    let mut data = [9u16; 27];
    let p = data.as_mut_ptr();
    let src = [Plane {
        data: p,
        len: 1,
        z: 0,
    }];
    let mut output = [88u16; 27];
    let mut work = [66u16; 27];
    let mut triple = [99; 3];
    // SAFETY: storage is live throughout. Invalid aliases must be rejected.
    unsafe {
        assert_eq!(
            cp_v1_median_requirements(u64::MAX, u64::MAX - 1, 31, triple.as_mut_ptr()),
            OK
        );
        assert_eq!(triple, [u64::MAX - 32, 32, 250047]);
        let mut elements = 77;
        for (height, radius, kind) in [(0, 1, 1), (2, u32::MAX, 2), (2, 1, 3)] {
            assert_eq!(
                cp_v1_median_preferred_scratch_len(3, height, 5, radius, kind, &mut elements),
                INVALID
            );
            assert_eq!(elements, 77);
        }
        assert_eq!(
            cp_v1_median_preferred_scratch_len(3, 3, 5, 2, 1, std::ptr::null_mut()),
            INVALID
        );

        assert_eq!(
            cp_v1_median_requirements(3, 3, 1, triple.as_mut_ptr()),
            INVALID
        );
        assert_eq!(
            cp_v1_median_requirements(3, 1, u32::MAX, triple.as_mut_ptr()),
            INVALID
        );
        assert_eq!(triple, [u64::MAX - 32, 32, 250047]);
        assert_eq!(cp_v1_median_requirements(3, 1, 32, triple.as_mut_ptr()), OK);
        assert_eq!(triple, [0, 3, 274625]);
        assert_eq!(
            cp_v1_median_requirements_for(1, 1, 1, 0, u32::MAX, triple.as_mut_ptr()),
            OK
        );
        assert_eq!(triple, [0, 1, 1]);
        let run =
            |depth, dst, s, n| cp_v1_median_u16(depth, 1, 1, 0, src.as_ptr(), 1, 1, dst, 1, s, n);
        let d = output.as_mut_ptr();
        let s = work.as_mut_ptr();
        assert_eq!(run(2, d, s, 27), INVALID);
        assert_eq!(run(1, d, s, 0), INVALID);
        assert_eq!(run(1, d, p, 27), OVERLAP);
        assert_eq!(run(1, p, s, 27), OVERLAP);
        assert_eq!(run(1, d, d, 27), OVERLAP);
        assert_eq!(run(1, src.as_ptr().cast_mut().cast(), s, 27), OVERLAP);
        assert_eq!(run(1, d, s.cast::<u8>().add(1).cast(), 27), INVALID);
        assert_eq!(
            cp_v1_median_u16(1, u64::MAX, 2, 0, src.as_ptr(), 1, 1, d, 1, s, 27),
            INVALID
        );
        assert_eq!(data, [9; 27]);
        assert_eq!(output, [88; 27]);
        assert_eq!(work, [66; 27]);
        assert_eq!(run(1, d, s, 1), OK);
        assert_eq!(output[0], 9);
        assert_eq!(
            cp_v1_median_requirements_for(1, 1, 5, 0, 1, triple.as_mut_ptr()),
            OK
        );
        assert_eq!(triple, [0, 1, 3]);
        assert_eq!(
            cp_v1_median_requirements_for(1, 0, 5, 0, 1, triple.as_mut_ptr()),
            INVALID
        );
        assert_eq!(triple, [0, 1, 3]);
    }
}

#[test]
fn gaussian_planning_validates_outputs_before_mutation() {
    let mut info = [99u64; 3];
    let mut taps = [99f32; 4];
    // SAFETY: all non-null ranges point into these live arrays. Deliberate
    // invalid lengths and overlap must be rejected before creating borrows.
    unsafe {
        let p = info.as_mut_ptr();
        let null = std::ptr::null_mut();
        for (sigma, flag, width) in [(0., 1, 2), (-1., 0, 0), (0., 2, 1), (1., 0, 3)] {
            assert_eq!(
                cp_v1_plan_gaussian_axis(sigma, flag, width, null, 0, p),
                INVALID
            );
        }
        assert_eq!(
            cp_v1_plan_gaussian_axis(1., 0, 0, taps.as_mut_ptr(), 2, p),
            INVALID
        );
        assert_eq!(cp_v1_plan_gaussian_axis(1., 0, 0, null, 3, p), INVALID);
        assert_eq!(cp_v1_plan_gaussian_axis(1., 0, 0, p.cast(), 3, p), OVERLAP);
        assert_eq!(
            cp_v1_plan_gaussian_axis(0., 0, 0, taps.as_mut_ptr(), 0, p),
            INVALID
        );
        assert_eq!(info, [99; 3]);
        assert_eq!(taps, [99.; 4]);
        assert_eq!(cp_v1_plan_gaussian_axis(-0., 1, 7, null, 0, p), OK);
        assert_eq!(info, [1, 0, 0]);
        assert_eq!(cp_v1_plan_gaussian_axis(1., 0, 0, null, 0, p), OK);
        assert_eq!(info, [0, 1, 3]);
        assert_eq!(
            cp_v1_plan_gaussian_axis(1., 0, 0, taps.as_mut_ptr(), 3, p),
            OK
        );
        assert_eq!(taps, [0.27406862, 0.45186275, 0.27406862, 99.]);
    }
}

#[test]
fn clipped_stencils_and_guards() {
    let input = [1f32, 3., 5., 8.];
    let src = [
        Plane {
            data: input.as_ptr(),
            len: 2,
            z: 0,
        },
        Plane {
            data: input[2..].as_ptr(),
            len: 2,
            z: 1,
        },
    ];
    let mut out = [99f32; 4];
    let mut dst = [Output {
        data: out[1..].as_mut_ptr(),
        len: 2,
        z: 0,
    }];
    // SAFETY: descriptors and buffers live across the calls. The invalid
    // output aliases the input table and must fail before mutable access.
    unsafe {
        assert_eq!(
            cp_v1_stencil_f32(2, 1, 2, 0, 0, src.as_ptr(), 1, dst.as_ptr(), 1),
            INVALID
        );
        assert_eq!(
            cp_v1_stencil_f32(2, 1, 2, 0, 8, src.as_ptr(), 2, dst.as_ptr(), 1),
            INVALID
        );
        assert_eq!(out, [99.; 4]);
        assert_eq!(
            cp_v1_stencil_f32(2, 1, 2, 0, 0, src.as_ptr(), 2, dst.as_ptr(), 1),
            OK
        );
        let mut expected = [0.; 4];
        let shape = Shape::new([2, 1, 2]).unwrap();
        chunkprocessing::derivatives::sobel_windowed_into(
            Window::whole(&input, shape).unwrap(),
            ViewMut::new(&mut expected, shape).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [99., expected[0], expected[1], 99.]);
        dst[0].data = src.as_ptr().cast_mut().cast();
        assert_eq!(
            cp_v1_stencil_f32(2, 1, 2, 0, 3, src.as_ptr(), 2, dst.as_ptr(), 1),
            OVERLAP
        );
    }
}

#[test]
fn distance_scratch_aliases_and_long_tables() {
    let input = [1u8; 67];
    let mut out = [77f32; 67];
    let mut f = [0f64; 67];
    let mut l = [0f64; 201];
    let src: Vec<_> = input
        .iter()
        .enumerate()
        .map(|(i, v)| Plane {
            data: v,
            len: 1,
            z: i as u64,
        })
        .collect();
    let dst: Vec<_> = out
        .iter_mut()
        .enumerate()
        .map(|(i, v)| Output {
            data: v,
            len: 1,
            z: i as u64,
        })
        .collect();
    let p = f.as_mut_ptr();
    let line = l.as_mut_ptr().cast::<u8>();
    // SAFETY: all storage remains live, the overlapping call is rejected.
    let run = |scratch, len| unsafe {
        cp_v1_signed_distance_slab(
            67,
            1,
            1,
            2,
            src.as_ptr(),
            67,
            dst.as_ptr(),
            67,
            p,
            67,
            scratch,
            len,
        )
    };
    assert_eq!(run(p.cast(), 536), OVERLAP);
    assert_eq!(run(line, 1607), INVALID);
    assert_eq!(out, [77.; 67]);
    assert_eq!(run(line, 1608), OK);
    assert_eq!(out[0], -1.);
    assert_eq!(out[66], -1.);
    assert!(out[1..66].iter().all(|v| v.is_nan()));
}
