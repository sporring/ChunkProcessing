use crate::*;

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
