use chunkprocessing::{
    gaussian_windowed_into,
    morphology::{Neighborhood, Operation, Rectangle},
    types::Boundary,
    Ball, BinaryOp, BinaryPlaneWindow, BinaryViewMut, Gaussian, GaussianNumerics, ImageError,
    Shape, View, ViewMut, Window,
};

#[test]
fn reusable_footprints_preserve_orientation() {
    // At x use {x,x+1} for ranks and {x,x-1} for dilation.
    let dims = Shape::new([1, 1, 4]).unwrap();
    let src = View::new(&[2u16, 7, 1, 5], dims).unwrap();
    let rect = Rectangle {
        size: [1, 1, 2],
        anchor: [0; 3],
        boundary: Boundary::Nearest,
    };
    let sparse = Neighborhood {
        offsets: &[[0; 3], [0, 0, 1]],
        boundary: Boundary::Nearest,
    };
    macro_rules! check {
        ($name:ident, $op:ident, $expected:expr) => {{
            let op = Operation::$op;
            for n in [
                rect.required_workspace(op, src.shape()).unwrap(),
                sparse.required_workspace(op, src.shape()).unwrap(),
            ] {
                assert!(n <= 24);
            }
            let mut work = [0; 24];
            let mut out = [99; 5];
            rect.$name(src, ViewMut::new(&mut out, dims).unwrap())
                .unwrap();
            assert_eq!(out[..4], $expected);
            out[..4].fill(99);
            sparse
                .$name(src, ViewMut::new(&mut out, dims).unwrap())
                .unwrap();
            assert_eq!(out[..4], $expected);
            out[..4].fill(99);
            rect.apply_with_workspace(src, op, &mut work, ViewMut::new(&mut out, dims).unwrap())
                .unwrap();
            assert_eq!(out[..4], $expected);
            assert_eq!(out[4], 99);
        }};
    }
    check!(minimum, Minimum, [2, 1, 1, 5]);
    check!(erode, Minimum, [2, 1, 1, 5]);
    check!(maximum, Maximum, [7, 7, 5, 5]);
    check!(dilate, Dilation, [2, 7, 7, 5]);
    check!(open, Opening, [2, 2, 1, 5]);
    check!(close, Closing, [2, 7, 5, 5]);
    check!(white_tophat, WhiteTophat, [0, 5, 0, 0]);
    check!(black_tophat, BlackTophat, [0, 0, 4, 0]);
    let mut out = [99; 4];
    sparse
        .median(src, ViewMut::new(&mut out, dims).unwrap())
        .unwrap();
    assert_eq!(out, [7, 7, 5, 5]);
    let mut mixed = [0f32; 4];
    rect.rank_with_workspace(
        src,
        Operation::Minimum,
        &mut [0; 24],
        ViewMut::new(&mut mixed, dims).unwrap(),
    )
    .unwrap();
    assert_eq!(mixed, [2., 1., 1., 5.]);
}

#[test]
fn image_layout_is_validated_before_writes() {
    let rect = Rectangle {
        size: [1, 1, 2],
        anchor: [0; 3],
        boundary: Boundary::Nearest,
    };
    let src = View::new(&[1u16; 4], Shape::new([1, 2, 2]).unwrap()).unwrap();
    let mut out = [9; 5];
    assert_eq!(
        rect.apply_with_workspace(
            src,
            Operation::Minimum,
            &mut [0; 12],
            ViewMut::new(&mut out, Shape::new([1, 1, 4]).unwrap()).unwrap()
        ),
        Err(ImageError::Layout)
    );
    assert_eq!(
        rect.apply_with_workspace(
            src,
            Operation::Minimum,
            &mut [0; 12],
            ViewMut::strided(&mut out, Shape::new([1, 2, 2]).unwrap(), [6, 3, 1]).unwrap()
        ),
        Err(ImageError::Layout)
    );
    assert_eq!(
        rect.apply_with_workspace(
            src,
            Operation::Minimum,
            &mut [0; 11],
            ViewMut::new(&mut out, Shape::new([1, 2, 2]).unwrap()).unwrap()
        ),
        Err(ImageError::Workspace)
    );
    assert_eq!(
        rect.apply_with_workspace(
            src,
            Operation::Median,
            &mut [0; 12],
            ViewMut::new(&mut out, Shape::new([1, 2, 2]).unwrap()).unwrap()
        ),
        Err(ImageError::Kernel)
    );
    assert_eq!(out, [9; 5]);
}

#[test]
fn binary_line_named_and_dynamic_calls() {
    let line = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .next()
        .unwrap();
    let bytes =
        BinaryPlaneWindow::bytes(Shape::new([1, 1, 4]).unwrap(), 0, &[&[0u8, 1, 1, 0]]).unwrap();
    let plane = Shape::new([1, 4]).unwrap();
    let words = BinaryPlaneWindow::packed(Shape::new([1, 1, 4]).unwrap(), 0, &[&[6u64]]).unwrap();
    let mut a = [9; 4];
    let mut b = [9; 1];
    line.dilate(bytes, 0, BinaryViewMut::bytes(&mut a, plane).unwrap())
        .unwrap();
    line.dilate(words, 0, BinaryViewMut::packed(&mut b, plane).unwrap())
        .unwrap();
    assert_eq!(a, [1, 1, 1, 0]);
    assert_eq!(b, [7]);
    line.erode(bytes, 0, BinaryViewMut::bytes(&mut a, plane).unwrap())
        .unwrap();
    line.erode(words, 0, BinaryViewMut::packed(&mut b, plane).unwrap())
        .unwrap();
    assert_eq!(a, [0, 0, 1, 0]);
    assert_eq!(b, [4]);
    line.apply(
        bytes,
        BinaryOp::Dilate,
        0,
        BinaryViewMut::bytes(&mut a, plane).unwrap(),
    )
    .unwrap();
    line.apply(
        words,
        BinaryOp::Dilate,
        0,
        BinaryViewMut::packed(&mut b, plane).unwrap(),
    )
    .unwrap();
    assert_eq!(a, [1, 1, 1, 0]);
    assert_eq!(b, [7]);
}

#[test]
fn one_call_and_reusable_gaussian() {
    let dims = Shape::new([2, 2, 3]).unwrap();
    let src = Window::whole(&[4f32; 12], dims).unwrap();
    for (mode, edge) in [
        (GaussianNumerics::COMPACT_F32, Boundary::default()),
        (GaussianNumerics::FOUR_SIGMA_F64, Boundary::Reflect),
    ] {
        let mut a = [0.; 12];
        let mut b = [0.; 12];
        let sigma = [1.; 3];
        let radius = Some([1; 3]);
        gaussian_windowed_into(
            src,
            sigma,
            radius,
            mode,
            edge,
            ViewMut::new(&mut a, dims).unwrap(),
        )
        .unwrap();
        let g = Gaussian::with_options(sigma, radius, mode)
            .unwrap()
            .boundary(edge);
        let mut work = vec![0.; g.required_workspace(src.shape()).unwrap()];
        g.convolve_windowed(src, &mut work, ViewMut::new(&mut b, dims).unwrap())
            .unwrap();
        assert_eq!(a, b);
        let edge = (1. + (-0.5f32).exp()) / (1. + 2. * (-0.5f32).exp());
        let want = if mode == GaussianNumerics::COMPACT_F32 {
            4. * edge.powi(3)
        } else {
            4.
        };
        assert!((a[0] - want).abs() < 1e-5);
    }
}

#[test]
fn one_call_rejects_partial_xy_before_sizing_scratch() {
    // The logical plane cannot fit locally. Only a single voxel is borrowed.
    let domain = chunkprocessing::Shape::new([1, u64::MAX, 2]).unwrap();
    let src = Window::singleton(
        domain,
        View::new(&[1u16], Shape::new([1; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    let mut out = [77];
    assert_eq!(
        gaussian_windowed_into(
            src,
            [1.; 3],
            Some([1; 3]),
            GaussianNumerics::COMPACT_F32,
            Boundary::default(),
            ViewMut::new(&mut out, Shape::new([1; 3]).unwrap()).unwrap()
        ),
        Err(ImageError::Layout)
    );
    assert_eq!(out, [77]);
}
