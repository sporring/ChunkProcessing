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
