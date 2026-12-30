use crate::*;
use chunkprocessing::{Point3, Triangle};

#[test]
fn mesh_buffers_validate_before_writes() {
    assert_eq!(size_of::<Triangle<f64>>(), 72);
    let origins = [
        Point3 {
            x: 0.,
            y: 0.,
            z: -1.,
        },
        Point3::default(),
    ];
    let data = [1u16];
    let mut dst = [Triangle::<f64>::default(); 13];
    let mut progress = [99u64; 2];
    let output = dst.as_mut_ptr();
    let state = progress.as_mut_ptr();
    let src = data.as_ptr().cast();
    // SAFETY: all nonempty ranges are backed by live arrays. The invalid
    // calls check that aliasing is rejected before creating mutable slices.
    unsafe {
        let run = |kind, p, n, out, cap, info| {
            cp_v1_marching_tetrahedra_plane(
                kind,
                1,
                1,
                std::ptr::null(),
                0,
                p,
                n,
                origins.as_ptr(),
                0.5,
                0,
                out,
                cap,
                info,
            )
        };
        assert_eq!(run(9, src, 1, output, 12, state), INVALID);
        assert_eq!(run(3, src, 1, output, 11, state), INVALID);
        assert_eq!(run(3, src, 0, output, 12, state), INVALID);
        assert_eq!(run(3, src, 1, output, 12, output.cast()), OVERLAP);
        assert_eq!(run(3, output.cast(), 1, output, 12, state), OVERLAP);
        assert_eq!(run(3, state.cast(), 1, output, 12, state), OVERLAP);
        assert_eq!(run(3, src, 1, output, 12, std::ptr::null_mut()), INVALID);
        assert_eq!(dst, [Triangle::default(); 13]);
        assert_eq!(progress, [99; 2]);
        assert_eq!(run(3, src, 1, output, 12, state), OK);
        assert!(progress[0] > 0 && progress[0] <= 12);
        assert_eq!(dst[12], Triangle::default());
        let mut area = 99.;
        assert_eq!(
            cp_v1_surface_area(output, 1, 1., 1., 1., output.cast()),
            OVERLAP
        );
        assert_eq!(
            cp_v1_surface_area(output, 1, 1., -1., 1., &mut area),
            INVALID
        );
        assert_eq!(area, 99.);
        assert_eq!(
            cp_v1_surface_area(std::ptr::null(), 0, 1., 1., 1., &mut area),
            OK
        );
        assert_eq!(area, 0.);
    }
}

#[test]
fn open_and_cap_batches_validate_layout_and_aliases() {
    let origin = Point3::default();
    let data = [-1f64, 3., -1., 3.];
    let mut out = [Triangle::default(); 13];
    let mut info = [0u64; 2];
    let dst = out.as_mut_ptr();
    let progress = info.as_mut_ptr();
    let src = data.as_ptr().cast();
    // SAFETY: active ranges are backed by live arrays. Aliased outputs must be rejected.
    unsafe {
        let run = |mode, n, ptr, state| {
            cp_v1_surface_plane(
                8, 2, 2, ptr, n, src, 4, &origin, 0., mode, 0, dst, 12, state,
            )
        };
        assert_eq!(run(7, 4, src, progress), INVALID);
        assert_eq!(run(0, 0, src, progress), INVALID);
        assert_eq!(run(0, 4, dst.cast(), progress), OVERLAP);
        assert_eq!(run(1, 4, src, dst.cast()), OVERLAP);
        assert_eq!(out, [Triangle::default(); 13]);
        assert_eq!(run(0, 4, src, progress), OK);
        assert_eq!(info, [8, u64::MAX]);
        assert_eq!(run(2, 4, src, progress), OK);
        assert_eq!(info, [2, u64::MAX]);
        assert_eq!(out[12], Triangle::default());
    }
}

#[test]
fn drawing_rejects_bad_ranges_before_writing() {
    let points = [
        Point3 {
            x: 0.,
            y: 0.,
            z: 0.,
        },
        Point3 {
            x: 1.,
            y: 1.,
            z: 1.,
        },
    ];
    let color = 1_u16;
    let mut dst = [9_u16; 8];
    let ptr = dst.as_mut_ptr().cast();
    let data = points.as_ptr().cast();
    let draw = |n, bytes, value, len| unsafe {
        cp_v1_draw(3, 1, data, n, 2, 2, 2, 0, 0, 0, bytes, value, ptr, len)
    };
    let ink = std::ptr::from_ref(&color).cast();
    assert_eq!(draw(2, 2, ink, 7), INVALID);
    assert_eq!(draw(u64::MAX, 2, ink, 8), INVALID);
    assert_eq!(draw(2, 3, ink, 8), INVALID);
    assert_eq!(draw(2, 2, ptr, 8), OVERLAP);
    assert_eq!(
        unsafe { cp_v1_z_order(1, data.cast_mut(), 2, 0, data.cast_mut().cast()) },
        OVERLAP
    );
    assert_eq!(dst, [9; 8]);
    assert_eq!(draw(2, 2, ink, 8), OK);
    assert_eq!(dst, [1, 9, 9, 9, 9, 9, 9, 1]);
}

#[test]
fn measure_validation_precedes_scalar_writes() {
    let mut result = 19.;
    let mask = [1_u8, 0, 2];
    let input = mask.as_ptr().cast();
    let mut segment = [1., 2., 3., 4.];
    let ptr = segment.as_mut_ptr();
    unsafe {
        assert_eq!(cp_v1_length(2, ptr.cast(), 1, 1., 1., 1., ptr), OVERLAP);
        assert_eq!(
            cp_v1_length(1, ptr.cast(), 1, 1., 1., 1., &mut result),
            INVALID
        );
        assert_eq!(
            cp_v1_binary_volume(0, input, 3, 1, 1, 2, 1., 1., 1., &mut result),
            INVALID
        );
        assert_eq!(
            cp_v1_binary_volume(0, input, 3, 1, 1, 3, 1., 0., 1., &mut result),
            INVALID
        );
        assert_eq!(result, 19.);
        assert_eq!(
            cp_v1_binary_volume(0, input, 3, 1, 1, 3, 1., 2., 3., &mut result),
            OK
        );
        assert_eq!(result, 12.);
    }
}
