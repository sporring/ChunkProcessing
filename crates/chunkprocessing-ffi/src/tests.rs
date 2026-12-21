use super::*;

#[test]
fn maximum_checks_every_plane_and_clips_at_large_depth() {
    let mut a = [3u16, 5];
    let b = [0u16, 7];
    let mut dst = [99u16; 2];
    let z = u64::MAX - 1;
    let mut planes = [
        Plane {
            data: a.as_ptr(),
            len: 2,
            z: z - 1,
        },
        Plane {
            data: b.as_ptr(),
            len: 2,
            z,
        },
    ];
    let call = |table, out| unsafe { cp_v1_maximum_u16(u64::MAX, 1, 2, z, table, 2, out, 2) };
    assert_eq!(call(planes.as_ptr(), a.as_mut_ptr()), OVERLAP);
    let table = planes.as_mut_ptr();
    assert_eq!(call(table, table.cast()), OVERLAP);
    planes[1].len = 1;
    assert_eq!(call(planes.as_ptr(), dst.as_mut_ptr()), INVALID);
    planes[1].len = 2;
    planes[1].z -= 1;
    assert_eq!(call(planes.as_ptr(), dst.as_mut_ptr()), INVALID);
    assert_eq!(dst, [99; 2]);
    planes[1].z = z;
    assert_eq!(call(planes.as_ptr(), dst.as_mut_ptr()), OK);
    assert_eq!(dst, [7; 2]);
}

#[test]
fn rejects_bad_ranges_without_writes() {
    let mut data = [1u16, 2, 3];
    let input = data.as_ptr();
    let mut mask = [77; 3];
    let out = mask.as_mut_ptr();
    // These intentionally invalid ranges must be rejected before dereferencing.
    unsafe {
        assert_eq!(cp_v1_threshold(input, 3, 2, 1, out, 2), INVALID);
        assert_eq!(cp_v1_threshold(input, 3, 2, 2, out, 3), INVALID);
        assert_eq!(
            cp_v1_threshold(input, 3, 2, 0, data.as_mut_ptr().cast(), 3),
            OVERLAP
        );
        assert_eq!(cp_v1_threshold(std::ptr::null(), 3, 2, 1, out, 3), INVALID);
        assert_eq!(
            cp_v1_threshold(input.cast::<u8>().add(1).cast(), 3, 2, 1, out, 3),
            INVALID
        );
        assert_eq!(
            cp_v1_threshold(input, u64::MAX, 2, 1, out, u64::MAX),
            INVALID
        );
        assert_eq!(
            cp_v1_threshold(std::ptr::null(), 0, 0, 0, std::ptr::null_mut(), 0),
            OK
        );
    }
    assert_eq!(mask, [77; 3]);
    assert_eq!(data, [1, 2, 3]);
}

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
    weights[0] = 2.;
    plane.len = 1;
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
fn volume_and_slab_lengths_and_aliases() {
    let a = [1u16, 4, 0, 9, 0, 2];
    let mut out = [77; 6];
    let planes = [
        Plane {
            data: a.as_ptr(),
            len: 4,
            z: 0,
        },
        Plane {
            data: a[4..].as_ptr(),
            len: 2,
            z: 2,
        },
    ];
    unsafe {
        assert_eq!(
            cp_v1_maximum_volume_u16(3, 1, 2, a.as_ptr(), 5, out.as_mut_ptr(), 6),
            INVALID
        );
        assert_eq!(
            cp_v1_maximum_volume_u16(3, 1, 2, a.as_ptr(), 6, a.as_ptr().cast_mut(), 6),
            OVERLAP
        );
        let slab = |n, dst, len| cp_v1_maximum_slabs_u16(3, 1, 2, 0, planes.as_ptr(), n, dst, len);
        assert_eq!(slab(2, out.as_mut_ptr(), 5), INVALID);
        assert_eq!(slab(1, out.as_mut_ptr(), 4), INVALID);
        assert_eq!(
            slab(2, planes.as_ptr().cast::<u16>().cast_mut(), 2),
            OVERLAP
        );
        assert_eq!(slab(2, a[4..].as_ptr().cast_mut(), 2), OVERLAP);
        assert_eq!(out, [77; 6]);
        assert_eq!(slab(2, out.as_mut_ptr(), 6), OK);
        assert_eq!(out, [9; 6]);
    }
}

#[test]
fn typed_planes_reject_overlap_and_short_buffers() {
    let a = [1u16, 7, 10];
    let mut p = Plane {
        data: a.as_ptr(),
        len: 3,
        z: 0,
    };
    let taps = [-0.5, 1. / 7., 0.];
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
fn binary_and_component_borrows() {
    let mut plan = [0; 27];
    let mut src = [1u8, 0, 0, 1];
    let mut out = [99; 2];
    let mut p = [
        Plane {
            data: src.as_ptr(),
            len: 2,
            z: 0,
        },
        Plane {
            data: src[2..].as_ptr(),
            len: 2,
            z: 1,
        },
    ];
    unsafe {
        assert_eq!(cp_v1_binary_plan(1, plan.as_mut_ptr(), 27), OK);
        assert_eq!(&plan[..7], &[3, 0, 0, 0, 0, 0, 1]);
        let apply = |ptr, n, dst| cp_v1_binary_line(1, 2, 0, 2, 1, 2, 0, ptr, n, dst, 2);
        assert_eq!(apply(p.as_ptr(), 1, out.as_mut_ptr()), INVALID);
        assert_eq!(apply(p.as_ptr(), 2, src.as_mut_ptr()), OVERLAP);
        assert_eq!(out, [99; 2]);
        assert_eq!(apply(p.as_ptr(), 2, out.as_mut_ptr()), OK);
        assert_eq!(out, [1; 2]);
        p[1].z = 0;
        assert_eq!(apply(p.as_ptr(), 2, out.as_mut_ptr()), INVALID);
        let b = out.as_mut_ptr();
        assert_eq!(cp_v1_rgb_split(src.as_ptr(), 3, b, 1, b, 1, b, 1), OVERLAP);
        let mut v = [3f32, 4., 0.];
        assert_eq!(
            cp_v1_magnitude_f32(
                v.as_ptr(),
                1,
                v.as_ptr(),
                1,
                v.as_ptr(),
                1,
                v.as_mut_ptr(),
                1
            ),
            OVERLAP
        );
    }
}

#[test]
fn logic_checks_lengths_codes_and_aliases() {
    let a: Vec<u8> = (0..65536).map(|i| (i >> 8) as u8).collect();
    let b: Vec<u8> = (0..65536).map(|i| i as u8).collect();
    let n = a.len() as u64;
    let mut dst = vec![73; a.len() + 2];
    let d = dst[1..].as_mut_ptr();
    // SAFETY: active ranges have storage. Invalid lengths and overlap must
    // be rejected by the ABI before creating any conflicting borrows.
    unsafe {
        let call = |op, m, out| cp_v1_logic_u8(op, a.as_ptr(), n, b.as_ptr(), m, out, n);
        for code in [-1, 4, 256] {
            assert_eq!(call(code, n, d), INVALID);
        }
        assert_eq!(call(0, n - 1, d), INVALID);
        assert_eq!(cp_v1_not_u8(a.as_ptr(), n, d, n - 1), INVALID);
        assert_eq!(cp_v1_not_u8(d, n, d.add(1), n), OVERLAP);
        assert_eq!(cp_v1_logic_u8(0, a.as_ptr(), n, d, n, d, n), OVERLAP);
        assert_eq!(cp_v1_not_u8(d, 0, d, 0), INVALID);
        assert!(dst.iter().all(|&x| x == 73));
        for code in 0..=4 {
            let status = if code == 4 {
                cp_v1_not_u8(a.as_ptr(), n, d, n)
            } else {
                call(code, n, d)
            };
            assert_eq!(status, OK);
            for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
                let expected = match code {
                    0 => x & y,
                    1 => x | y,
                    2 => x ^ y,
                    3 => u8::from(x != 0 && y == 0),
                    _ => u8::from(x == 0),
                };
                assert_eq!(dst[i + 1], expected);
            }
            assert_eq!((dst[0], dst[a.len() + 1]), (73, 73));
        }
    }
}

#[test]
fn planar_outputs_validate_all_ranges_before_writing() {
    let x = [3., 1.];
    let y = [4., 1.];
    let z = [0., 1.];
    let mut rows = [1., 2., 3., 4., 5., 6., 7., 8., 9.];
    let mut out = [77.; 8];
    let a = out[1..].as_mut_ptr();
    // SAFETY: each pointer has adequate backing storage. No aliased writes
    // are allowed even when the last output overlaps another range.
    unsafe {
        let b = a.add(2);
        let c = b.add(2);
        let r = rows.as_mut_ptr();
        let project = |nr, dst, len| {
            cp_v1_project3_f32(
                x.as_ptr(),
                2,
                y.as_ptr(),
                2,
                z.as_ptr(),
                2,
                r,
                nr,
                a,
                2,
                b,
                2,
                dst,
                len,
            )
        };
        assert_eq!(project(8, c, 2), INVALID);
        assert_eq!(project(9, c, 1), INVALID);
        assert_eq!(project(9, b.add(1), 2), OVERLAP);
        assert_eq!(project(9, r.add(7), 2), OVERLAP);
        assert_eq!(project(9, std::ptr::null_mut(), 2), INVALID);
        assert_eq!(project(9, c.cast::<u8>().add(1).cast(), 2), INVALID);
        let norm = |p, m| cp_v1_squared_magnitude_f32(x.as_ptr(), 2, y.as_ptr(), 2, p, m, a, 2);
        assert_eq!(norm(a, 2), OVERLAP);
        assert_eq!(norm(z.as_ptr(), 1), INVALID);
        assert_eq!(out, [77.; 8]);
        assert_eq!(norm(z.as_ptr(), 2), OK);
        assert_eq!(out, [77., 25., 3., 77., 77., 77., 77., 77.]);
        assert_eq!(project(9, c, 2), OK);
        assert_eq!(out, [77., 11., 6., 32., 15., 53., 24., 77.]);
    }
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
fn pointwise_rejects_bad_codes_and_cross_type_overlap() {
    let mut src = [1f32, 3.];
    let ptr = src.as_mut_ptr();
    let mut dst = [77f32; 2];
    unsafe {
        assert_eq!(cp_v1_compare_f32(0, ptr, 2, ptr, 2, ptr.cast(), 2), OVERLAP);
        assert_eq!(cp_v1_cast_f32_u16(ptr, 2, ptr.cast(), 2), OVERLAP);
        assert_eq!(
            cp_v1_unary_f32(6, ptr, 2, 0., 0., dst.as_mut_ptr(), 2),
            INVALID
        );
        assert_eq!(
            cp_v1_arithmetic_f32(-1, ptr, 2, ptr, 2, dst.as_mut_ptr(), 2),
            INVALID
        );
        assert_eq!(
            cp_v1_scalar_f32(0, 2, 1., ptr, 2, dst.as_mut_ptr(), 2),
            INVALID
        );
        assert_eq!(
            cp_v1_threshold_u8(std::ptr::null(), 0, 1, std::ptr::null_mut(), 0),
            OK
        );
    }
    assert_eq!(src, [1., 3.]);
    assert_eq!(dst, [77.; 2]);
}

#[test]
fn reductions_validate_empty_and_shared_state() {
    use chunkprocessing::reductions::{Moments3, Statistics};
    let mut s = Statistics::default();
    let mut m = Moments3::default();
    let mut counts = [1u64; 256];
    let mut sum = [1f32, 2.];
    unsafe {
        assert_eq!(cp_v1_stats_f32(std::ptr::null(), 0, &mut s), OK);
        assert_eq!(
            cp_v1_histogram_u8(std::ptr::null(), 0, counts.as_mut_ptr(), 256),
            OK
        );
        assert_eq!(counts, [0; 256]);
        let x = counts.as_mut_ptr();
        assert_eq!(cp_v1_merge_counts(x, 256, x, 256), OVERLAP);
        let y = sum.as_mut_ptr();
        assert_eq!(cp_v1_projection_f32(y, 2, 0, y, 2), OVERLAP);
        assert_eq!(sum, [1., 2.]);
        let p = std::ptr::addr_of_mut!(m);
        assert_eq!(cp_v1_moments3_update(p, p.cast(), 1, y, 1, y, 1), OVERLAP);
        assert_eq!(cp_v1_covariance3(p, p.cast(), 9), OVERLAP);
        assert_eq!(m, Moments3::default());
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
fn slab_stream_keeps_clipped_neighbors_across_short_groups() {
    for depth in [13usize, 131, 1301] {
        for block in [1usize, 4] {
            let mut out = vec![0u16; 35 * block];
            for z in (0..depth).step_by(block) {
                let end = (z + block).min(depth);
                let first = z.saturating_sub(1);
                let owners: Vec<_> = (first..(end + 1).min(depth))
                    .map(|k| vec![k as u16; 35])
                    .collect();
                let table: Vec<_> = owners
                    .iter()
                    .enumerate()
                    .map(|(i, a)| Plane {
                        z: (first + i) as u64,
                        len: 35,
                        data: a.as_ptr(),
                    })
                    .collect();
                assert!(owners.len() <= block + 2);
                // SAFETY: owners, descriptors and disjoint output live through the call.
                let code = unsafe {
                    cp_v1_maximum_slabs_u16(
                        depth as u64,
                        5,
                        7,
                        z as u64,
                        table.as_ptr(),
                        table.len() as u64,
                        out.as_mut_ptr(),
                        (35 * (end - z)) as u64,
                    )
                };
                assert_eq!(code, OK);
                for (i, p) in out.as_chunks::<35>().0.iter().take(end - z).enumerate() {
                    assert_eq!(*p, [(z + i + 1).min(depth - 1) as u16; 35]);
                }
            }
        }
    }
}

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
fn additive_alias_and_failure_status() {
    let mut bins = [0u64; 256];
    let input = [0u8, 1, 2];
    let p = bins.as_mut_ptr();
    // SAFETY: all test storage is live. Overlapping ranges must be rejected.
    unsafe {
        assert_eq!(cp_v1_accumulate_histogram_u8(p.cast(), 3, p, 256), OVERLAP);
        assert_eq!(
            cp_v1_accumulate_histogram_u8(input.as_ptr(), 3, p, 255),
            INVALID
        );
        assert_eq!(
            cp_v1_accumulate_histogram_u8(std::ptr::null(), 0, p, 256),
            OK
        );
        assert_eq!(bins, [0; 256]);
        bins[1] = u64::MAX;
        assert_eq!(
            cp_v1_accumulate_histogram_u8(input.as_ptr(), 3, p, 256),
            OVERFLOW
        );
        assert_eq!(&bins[..3], &[1, u64::MAX, 0]);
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
        chunkprocessing::filters::sobel_into(
            Window::whole(&input, [2, 1, 2]).unwrap(),
            ImageViewMut::new(&mut expected, [2, 1, 2]).unwrap(),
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

#[test]
fn typed_span_boundaries() {
    let mut dst = [99_u64; 6];
    let p = dst.as_mut_ptr();
    let x = [-1_i32, 0, 1];
    let edges = [0., 1.];
    let e = edges.as_ptr();
    // SAFETY: all pointers are backed by live arrays. Invalid spans must be
    // rejected numerically before dereferencing or making mutable borrows.
    unsafe {
        assert_eq!(
            cp_v1_accumulate_binned_i32(x.as_ptr(), 3, e, 2, p.add(1), 2),
            OK
        );
        assert_eq!(dst, [99, 101, 100, 99, 99, 99]);
        assert_eq!(
            cp_v1_accumulate_binned_i32(std::ptr::null(), 0, e, 2, p, 2),
            OK
        );
        assert_eq!(
            cp_v1_accumulate_binned_i32(p.cast(), 3, e, 2, p, 2),
            OVERLAP
        );
        assert_eq!(
            cp_v1_accumulate_binned_i32(x.as_ptr(), 3, p.cast(), 2, p, 2),
            OVERLAP
        );
        assert_eq!(
            cp_v1_accumulate_binned_i32(x.as_ptr(), 3, e, u64::MAX, p, 2),
            INVALID
        );
        assert_eq!(
            cp_v1_accumulate_binned_i32(x.as_ptr(), 3, e, 2, p.byte_add(1), 2),
            INVALID
        );
        assert_eq!(cp_v1_cast_i32_u8(p.cast(), 2, p.cast(), 2), OVERLAP);
        assert_eq!(cp_v1_stats_u32(p.cast(), 1, p.cast()), OVERLAP);
        assert_eq!(
            cp_v1_projection_i32(x.as_ptr(), 3, 99, p.cast(), 3),
            INVALID
        );
        assert_eq!(cp_v1_projection_i32(p.cast(), 2, 0, p.cast(), 2), OVERLAP);
        assert_eq!(
            cp_v1_stretch_i32(p.cast(), 2, 0., 1., 0., 1., p.cast(), 2),
            OVERLAP
        );
        assert_eq!(dst, [99, 101, 100, 99, 99, 99]);
        dst[0] = u64::MAX;
        let p = dst.as_mut_ptr();
        assert_eq!(
            cp_v1_accumulate_binned_i32(x.as_ptr(), 3, e, 2, p, 2),
            OVERFLOW
        );
    }
}

#[test]
fn equalization_and_noise_check_all_writes_before_borrow() {
    let c = [2u64, 2];
    let mut prefix = [0u64; 3];
    let mut rank = [0u64; 3];
    let mut dst = [77.; 3];
    let input = [0., 5., 0.];
    let edges = [0., 10.];
    let (p, r, d, x, e) = (
        prefix.as_mut_ptr(),
        rank.as_mut_ptr(),
        dst.as_mut_ptr(),
        input.as_ptr(),
        edges.as_ptr(),
    );
    // SAFETY: arrays remain live. Overlapping and misaligned arguments
    // must be rejected before creating mutable references.
    unsafe {
        assert_eq!(
            cp_v1_prepare_equalization(c.as_ptr(), 2, p, 3, p, 2),
            OVERLAP
        );
        assert_eq!(cp_v1_prepare_equalization(r, 2, p, 3, r, 2), OVERLAP);
        assert_eq!(cp_v1_prepare_equalization(c.as_ptr(), 2, p, 3, r, 2), OK);
        let run = |x, e, c, p, r, d| cp_v1_equalize_bins_f64(x, 3, e, 2, c, 2, p, 3, r, 2, d, 3);
        assert_eq!(run(x, e, c.as_ptr(), p, r, r.cast()), OVERLAP);
        assert_eq!(run(x, r.cast(), c.as_ptr(), p, r, d), OVERLAP);
        assert_eq!(run(x, e, c.as_ptr(), p, r, p.cast()), OVERLAP);
        assert_eq!(run(r.cast(), e, c.as_ptr(), p, r, d), OVERLAP);
        assert_eq!(run(x, e, c.as_ptr(), p, r, d.byte_add(1)), INVALID);
        assert_eq!(cp_v1_add_normal_f64(d, 3, 0., 1., 0, 0, d, 3), OVERLAP);
        assert_eq!(
            cp_v1_add_poisson_f64(x, 3, 20., 0, u64::MAX, d, 3),
            OVERFLOW
        );
        assert_eq!(
            cp_v1_salt_and_pepper_f64(x, 3, 0., 0., 1., 0, 0, d, 2),
            INVALID
        );
        assert_eq!(dst, [77.; 3]);
        assert_eq!(rank, [0; 3]);
        assert_eq!(run(x, e, c.as_ptr(), p, r, d), OK);
        assert_eq!(dst, [1.25, 3.75, 1.25]);
    }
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
    assert_eq!(call(0, offsets.as_ptr(), 3, 5), INVALID);
    assert_eq!(call(8, offsets.as_ptr(), 3, 0), INVALID);
    assert_eq!(dst, [77; 6]);
    assert_eq!(work, [42; 6]);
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
fn outer_product3_checks_all_nine_ranges_before_borrowing() {
    let mut storage = [17f32; 36];
    let base = storage.as_mut_ptr();
    let pointers: [*mut f32; 9] = std::array::from_fn(|i| base.wrapping_add(i * 4));
    let call = |p: [*mut f32; 9], n: [u64; 9]| unsafe {
        cp_v1_outer_product3_f32(
            p[0], n[0], p[1], n[1], p[2], n[2], p[3], n[3], p[4], n[4], p[5], n[5], p[6], n[6],
            p[7], n[7], p[8], n[8],
        )
    };
    assert_eq!(call(pointers, [0; 9]), INVALID);
    assert_eq!(call(pointers, [u64::MAX; 9]), INVALID);
    for i in 0..9 {
        let mut counts = [3; 9];
        counts[i] = 2;
        assert_eq!(call(pointers, counts), INVALID);
        for bad in [std::ptr::null_mut(), base.wrapping_byte_add(1)] {
            let mut p = pointers;
            p[i] = bad;
            assert_eq!(call(p, [3; 9]), INVALID);
        }
        for j in i.max(2) + 1..9 {
            let mut p = pointers;
            p[j] = p[i].wrapping_add(2);
            assert_eq!(call(p, [3; 9]), OVERLAP);
        }
    }
    assert_eq!(storage, [17.; 36]);
    let mut p = pointers;
    p[1] = base;
    p[2] = base.wrapping_add(1);
    assert_eq!(call(p, [3; 9]), OK);
    assert_eq!(storage[..12], [17.; 12]);
    for &component in storage[12..].as_chunks::<4>().0 {
        assert_eq!(component, [289., 289., 289., 17.]);
    }
}

#[test]
fn extended_clamp_validates_before_constant_fills() {
    let mut src = [1., 2., 3., 4.];
    let mut dst = [77.; 4];
    let p = src.as_mut_ptr();
    let q = dst.as_mut_ptr();
    // SAFETY: active ranges have live storage. Invalid layouts must fail
    // before dereferencing empty, overlapping or misaligned spans.
    unsafe {
        assert_eq!(
            cp_v1_clamp_extended_f32(std::ptr::null(), 0, 1., 0., std::ptr::null_mut(), 0),
            OK
        );
        for (lo, hi) in [(0., 1.), (1., 0.), (f32::NAN, 0.), (0., f32::INFINITY)] {
            let run = |x, n, y, m| cp_v1_clamp_extended_f32(x, n, lo, hi, y, m);
            assert_eq!(run(p, 4, p, 4), OVERLAP);
            assert_eq!(run(p, 3, p.add(1), 3), OVERLAP);
            assert_eq!(run(p.add(1), 3, p, 3), OVERLAP);
            assert_eq!(run(p, 3, q, 4), INVALID);
            assert_eq!(run(p, 0, q, 1), INVALID);
            assert_eq!(run(p, 1, q, 0), INVALID);
            assert_eq!(run(p.byte_add(1), 1, q, 1), INVALID);
            assert_eq!(run(p, 1, q.byte_add(1), 1), INVALID);
            assert_eq!(src, [1., 2., 3., 4.]);
            assert_eq!(dst, [77.; 4]);
        }
        assert_eq!(cp_v1_clamp_extended_f32(p, 2, 2., -0., q.add(1), 2), OK);
        assert_eq!(
            dst.map(f32::to_bits),
            [77f32, -0., -0., 77.].map(f32::to_bits)
        );
    }
}

#[test]
fn maxima_count_and_indices_are_exclusive_and_atomic() {
    let source = [1f32; 9];
    let p = source.as_ptr();
    let mut dst = [77i32; 4];
    let mut count = 99u64;
    let call = |h, w, n, out, cap, c| unsafe {
        keypoints::cp_v1_strict_maxima_plane_f32(h, w, p, 9, p, n, p, 9, 0., out, cap, c)
    };
    let out = dst.as_mut_ptr();
    assert_eq!(call(3, 3, 8, out, 4, &mut count), INVALID);
    assert_eq!(call(3, 3, 9, out, 0, &mut count), INVALID);
    assert_eq!(call(3, 3, 9, p.cast_mut().cast(), 1, &mut count), OVERLAP);
    assert_eq!(
        call(3, 3, 9, (&raw mut count).cast(), 1, &mut count),
        OVERLAP
    );
    assert_eq!(call(3, 3, 9, out, 4, std::ptr::null_mut()), INVALID);
    let aligned = [0u64; 5];
    let alias = aligned.as_ptr().cast_mut();
    assert_eq!(
        unsafe {
            cp_v1_strict_maxima_plane_f32(3, 3, p, 9, alias.cast(), 9, p, 9, 0., out, 4, alias)
        },
        OVERLAP
    );
    assert_eq!(call(65536, 65536, 9, out, 4, &mut count), INVALID);
    assert_eq!(count, 99);
    assert_eq!(call(3, 3, 9, out, 4, &mut count), OK);
    assert_eq!(count, 0);
    assert_eq!(dst, [77; 4]);
}

#[test]
fn response_validates_every_span_before_writing() {
    let mut dst = [77f32; 6];
    let input = [1f32; 4];
    let p = input.as_ptr();
    let out = dst.as_mut_ptr();
    let call = |src: [*const f32; 6], n, mode, d| unsafe {
        cp_v1_tensor_response3_f32(
            src[0], 4, src[1], 4, src[2], 4, src[3], 4, src[4], 4, src[5], n, mode, 0., d, 4,
        )
    };
    for i in 0..6 {
        let mut src = [p; 6];
        src[i] = out.wrapping_add(2);
        assert_eq!(call(src, 4, 0, out), OVERLAP);
        src[i] = p.wrapping_byte_add(1);
        assert_eq!(call(src, 4, 1, out), INVALID);
    }
    assert_eq!(call([p; 6], 3, 0, out), INVALID);
    assert_eq!(call([p; 6], 4, -1, out), INVALID);
    assert_eq!(dst, [77.; 6]);
    assert_eq!(call([p; 6], 4, 0, out.wrapping_add(1)), OK);
    assert_eq!(dst, [77., 0., 0., 0., 0., 77.]);
}

#[test]
fn scale_extrema_reject_bad_descriptors_and_overlap_atomically() {
    let source = [1f32; 9];
    let mut planes: [Plane; 9] = std::array::from_fn(|i| Plane {
        data: source.as_ptr(),
        len: 9,
        z: 8 + (i % 3) as u64,
    });
    let mut indices = [-1i32; 3];
    let mut count = 77u64;
    let call = |p, n, mask, dst, cap, count| unsafe {
        cp_v1_strict_scale_extrema_plane_f32(3, 3, p, n, mask, 0., dst, cap, count)
    };
    let dst = indices.as_mut_ptr();
    for (n, mask) in [(6, 0), (6, 3), (8, 3), (9, 2), (9, 4)] {
        assert_eq!(call(planes.as_ptr(), n, mask, dst, 3, &mut count), INVALID);
    }
    assert_eq!(call(planes.as_ptr(), 9, 3, dst, 0, &mut count), INVALID);
    assert_eq!(
        call(
            planes.as_ptr(),
            9,
            3,
            (&raw mut count).cast(),
            1,
            &mut count
        ),
        OVERLAP
    );
    assert_eq!(
        call(
            planes.as_ptr(),
            9,
            3,
            planes.as_ptr().cast_mut().cast(),
            1,
            &mut count
        ),
        OVERLAP
    );
    planes[8].len = 8;
    assert_eq!(call(planes.as_ptr(), 9, 3, dst, 3, &mut count), INVALID);
    planes[8].len = 9;
    assert_eq!(
        call(
            planes.as_ptr(),
            9,
            3,
            source.as_ptr().cast_mut().cast(),
            1,
            &mut count
        ),
        OVERLAP
    );
    assert_eq!(count, 77);
    assert_eq!(indices, [-1; 3]);
    assert_eq!(call(planes.as_ptr(), 9, 3, dst, 3, &mut count), OK);
    assert_eq!(count, 0);
    assert_eq!(indices, [-1; 3]);
}
