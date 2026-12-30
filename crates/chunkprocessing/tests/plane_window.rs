use chunkprocessing::Vector3;
use chunkprocessing::{derivatives::*, median::median_plane_into, *};

#[test]
fn validate_without_multiplying_the_volume_or_copying_pixels() {
    let a = [1u8, 2];
    let b = [3u8, 4];
    let planes: [&[u8]; 2] = [&a, &b];
    let depth = usize::MAX;
    let src = PlaneWindow::new(
        Shape::new([depth as u64, 1, 2]).unwrap(),
        depth - 2,
        &planes,
    )
    .unwrap();
    assert_eq!(src.shape().extents(), [depth as u64, 1, 2]);
    assert_eq!(src.range(), depth - 2..depth);
    assert_eq!(src.plane(depth - 2).unwrap().as_ptr(), a.as_ptr());
    assert_eq!(src.plane(depth - 1).unwrap().as_ptr(), b.as_ptr());
    assert!(src.plane(depth - 3).is_none());
    assert!(src.plane(depth).is_none());
    let mut dst = [99; 2];
    convolve_axis_plane_into(src, depth - 1, Axis::Z, &[1., 2., 3.], &mut dst).unwrap();
    assert_eq!(dst, [9, 14]);
    for (dims, first, table, err) in [
        ([0, 1, 2], 0, &planes[..], ImageError::Extent),
        ([2, 0, 2], 0, &planes[..], ImageError::Extent),
        ([2, 1, 0], 0, &planes[..], ImageError::Extent),
        ([2, depth, 2], 0, &planes[..], ImageError::Overflow),
        ([depth, 1, 2], depth - 1, &planes[..], ImageError::Overflow),
        ([2, 1, 2], 1, &planes[..], ImageError::Bounds),
        ([2, 1, 2], 0, &planes[..0], ImageError::Window),
        ([2, 1, 1], 0, &planes[..], ImageError::Buffer),
        ([2, 1, 2], 0, &[&a[..], &b[..1]][..], ImageError::Buffer),
    ] {
        assert_eq!(
            Shape::new(dims.map(|n| n as u64))
                .and_then(|shape| PlaneWindow::new(shape, first, table))
                .unwrap_err(),
            err
        );
    }
}

#[test]
fn reuse_a_nonzero_origin_across_kernels_and_output_planes() {
    // At global z=4 the clipped support is 3..6, at z=5 it is 4..7.
    let owners = [90., 1., 7., 3., 5., 80.].map(|x| vec![x as f32]);
    let src = PlaneWindow::from_owners(Shape::new([10, 1, 1]).unwrap(), 2, &owners).unwrap();
    assert_eq!(src.plane(4).unwrap().as_ptr(), owners[2].as_ptr());
    for (z, sum, median, gradient, second) in [(4, 20., 3., 1., -10.), (5, 32., 5., -1., 6.)] {
        let mut out = [99.];
        convolve_plane_into(
            src,
            z,
            View::new(&[1., 2., 3.], Shape::new([3, 1, 1]).unwrap()).unwrap(),
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [sum]);
        convolve_axis_plane_into(src, z, Axis::Z, &[1., 2., 3.], &mut out).unwrap();
        assert_eq!(out, [sum]);
        convolve_axis_plane_into(src, z, Axis::X, &[1.], &mut out).unwrap();
        assert_eq!(out, [owners[z - 2][0]]);
        median_plane_into(
            src,
            z,
            1,
            &mut [0.; 3],
            ViewMut::new(&mut out, Shape::new([1, 1]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [median]);
        let mut g = [[99.]; 3];
        gradient_plane_into(src, z, Vector3(g.each_mut().map(|p| &mut p[..]))).unwrap();
        assert_eq!(g[2], [gradient]);
        let mut h = [[99.]; 6];
        hessian_plane_into(
            src,
            z,
            SymmetricMatrix3::from_array(h.each_mut().map(|p| &mut p[..])),
        )
        .unwrap();
        assert_eq!(h[5], [second]);
        laplacian_plane_with_boundary_into(src, z, Boundary::Nearest, [&mut out]).unwrap();
        assert_eq!(out, [second]);
    }
}

#[test]
fn asymmetric_line_reuses_extra_planes_and_clips_at_the_physical_end() {
    let line = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    let src =
        BinaryPlaneWindow::bytes(Shape::new([8, 1, 1]).unwrap(), 4, &[&[1], &[0], &[0], &[1]])
            .unwrap();
    for (z, expected) in [(5, 0), (6, 1), (7, 1)] {
        let mut dst = [99];
        line.apply(
            src,
            BinaryOp::Dilate,
            z,
            BinaryViewMut::bytes(&mut dst, Shape::new([1, 1]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(dst, [expected]);
    }
    let shifted =
        BinaryPlaneWindow::bytes(Shape::new([8, 1, 1]).unwrap(), 5, &[&[1], &[0]]).unwrap();
    let mut dst = [99];
    assert_eq!(
        line.apply(
            shifted,
            BinaryOp::Erode,
            5,
            BinaryViewMut::bytes(&mut dst, Shape::new([1, 1]).unwrap()).unwrap()
        ),
        Err(ImageError::Coverage)
    );
    assert_eq!(dst, [99]);
}

#[test]
fn shifted_input_with_the_right_count_is_rejected_before_writes() {
    for first in [1, 3] {
        let src = PlaneWindow::new(
            Shape::new([7, 1, 1]).unwrap(),
            first,
            &[&[3f32], &[2.], &[1.]],
        )
        .unwrap();
        let mut dst = [99.];
        let mut work = [98.; 3];
        assert_eq!(
            convolve_plane_into(
                src,
                3,
                View::new(&[1.; 3], Shape::new([3, 1, 1]).unwrap()).unwrap(),
                &mut dst
            ),
            Err(ImageError::Coverage)
        );
        assert_eq!(
            convolve_axis_plane_into(src, 3, Axis::Z, &[1.; 3], &mut dst),
            Err(ImageError::Coverage)
        );
        assert_eq!(
            median_plane_into(
                src,
                3,
                1,
                &mut work,
                ViewMut::new(&mut dst, Shape::new([1, 1]).unwrap()).unwrap()
            ),
            Err(ImageError::Coverage)
        );
        assert_eq!(
            laplacian_plane_into(src, 3, [&mut dst]),
            Err(ImageError::Coverage)
        );
        assert_eq!(dst, [99.]);
        assert_eq!(work, [98.; 3]);
    }
}

#[test]
fn repeated_calls_only_visit_the_requested_support() {
    use std::cell::Cell;
    struct Owner {
        pixel: [u8; 1],
        visits: Cell<usize>,
    }
    impl AsRef<[u8]> for Owner {
        fn as_ref(&self) -> &[u8] {
            self.visits.set(self.visits.get() + 1);
            &self.pixel
        }
    }
    let owners = [0, 0, 1, 0, 0, 1, 0].map(|v| Owner {
        pixel: [v],
        visits: Cell::new(0),
    });
    let src =
        BinaryPlaneWindow::from_byte_owners(Shape::new([100, 1, 1]).unwrap(), 40, &owners).unwrap();
    let visits = || owners.each_ref().map(|p| p.visits.get());
    assert_eq!(visits(), [1; 7]);
    let line = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    let mut dst = [99];
    line.apply(
        src,
        BinaryOp::Dilate,
        42,
        BinaryViewMut::bytes(&mut dst, Shape::new([1, 1]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [1]);
    line.apply(
        src,
        BinaryOp::Dilate,
        43,
        BinaryViewMut::bytes(&mut dst, Shape::new([1, 1]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [0]);
    assert_eq!(visits(), [1, 1, 2, 3, 2, 1, 1]);
}

#[test]
fn derivative_edges_resolve_each_owner_once_per_call() {
    struct Owner(std::cell::Cell<usize>);
    impl AsRef<[f32]> for Owner {
        fn as_ref(&self) -> &[f32] {
            self.0.set(self.0.get() + 1);
            &[1.; 15]
        }
    }
    let owners = [0; 5].map(|n| Owner(n.into()));
    let src = PlaneWindow::from_owners(Shape::new([9, 3, 5]).unwrap(), 3, &owners).unwrap();
    let mut dst = [99.; 15];
    laplacian_plane_into(src, 5, [&mut dst]).unwrap();
    assert_eq!(dst[0], -2.);
    assert_eq!(dst[7], 0.);
    assert_eq!(owners.each_ref().map(|p| p.0.get()), [1, 2, 2, 2, 1]);
}

#[test]
fn median_plane_validates_yx_before_using_scratch() {
    let src = PlaneWindow::new(Shape::new([1, 2, 3]).unwrap(), 0, &[&[7u8; 6]]).unwrap();
    let mut out = [99; 7];
    let mut scratch = [99; 10];
    assert_eq!(
        median_plane_into(
            src,
            0,
            1,
            &mut scratch,
            ViewMut::new(&mut out, Shape::new([3, 2]).unwrap()).unwrap()
        ),
        Err(ImageError::Layout)
    );
    assert_eq!(
        median_plane_into(
            src,
            0,
            1,
            &mut scratch,
            ViewMut::strided(&mut out, Shape::new([2, 3]).unwrap(), [4, 1]).unwrap()
        ),
        Err(ImageError::Layout)
    );
    assert_eq!(scratch, [99; 10]);
    assert_eq!(out, [99; 7]);
    median_plane_into(
        src,
        0,
        1,
        &mut scratch,
        ViewMut::new(&mut out, Shape::new([2, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(out, [0, 7, 0, 0, 7, 0, 99]);
    assert_eq!(scratch[9], 99);
}
