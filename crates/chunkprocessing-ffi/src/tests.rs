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
fn rejects_excess_depth_and_coordinate_overflow_before_writing() {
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
