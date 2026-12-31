use chunkprocessing::{registration::fit_plane_translation, *};
#[path = "../../../tests/support/allocations.rs"]
mod allocations;

#[test]
fn shared_shape_across_representations() {
    let shape = Shape::new([1, 2, 3]).unwrap();
    let data = [1u8, 2, 3, 4, 5, 6];
    let view = View::new(&data, shape).unwrap();
    assert_eq!(view.shape(), shape);
    assert_eq!(Window::whole(&data, shape).unwrap().shape(), shape);
    assert_eq!(Region::new([0; 3], shape).unwrap(), view.region());
    let cells = [view];
    assert_eq!(Window::grid(shape, shape, &cells).unwrap().shape(), shape);
    let planes = [&data[..]];
    let input = PlaneWindow::new(shape, 0, &planes).unwrap();
    assert_eq!(input.shape(), shape);
    let kernel = View::new(&[1., f32::NAN], Shape::new([1; 3]).unwrap()).unwrap();
    let mut result = [0; 6];
    convolve_plane_into(input, 0, kernel, &mut result).unwrap();
    assert_eq!(result, data);
    let bad = View::strided(&[1.; 9], Shape::new([1, 3, 1]).unwrap(), [9, 3, 1]).unwrap();
    assert_eq!(
        convolve_plane_into(input, 0, bad, &mut result),
        Err(ImageError::Layout)
    );
    assert_eq!(result, data);
}

#[test]
fn plane_views_check_shape_origin_and_layout_before_writes() {
    let shape = Shape::new([2, 3]).unwrap();
    let src = View::new(&[1., 2., 3., 4., 5., 6., 99.], shape).unwrap();
    let other = Shape::new([3, 2]).unwrap();
    let mut out = [77.; 7];
    let apply = |s: View<f32, 2>, d: ViewMut<f32, 2>| {
        convolve_xy_plane_into(s, Axis::X, &[1.], Boundary::default(), d)
    };
    assert_eq!(
        apply(src, ViewMut::new(&mut out, other).unwrap()),
        Err(ImageError::Layout)
    );
    assert_eq!(
        apply(
            src.at([1, 0]).unwrap(),
            ViewMut::new(&mut out, shape).unwrap()
        ),
        Err(ImageError::Bounds)
    );
    assert_eq!(
        apply(src, ViewMut::strided(&mut out, shape, [4, 1]).unwrap()),
        Err(ImageError::Layout)
    );
    assert_eq!(
        convolve_xy_plane_into(
            src,
            Axis::Z,
            &[1.],
            Boundary::default(),
            ViewMut::new(&mut out, shape).unwrap()
        ),
        Err(ImageError::Axis)
    );
    assert_eq!(out, [77.; 7]);
    apply(src, ViewMut::new(&mut out, shape).unwrap()).unwrap();
    assert_eq!(out, [1., 2., 3., 4., 5., 6., 77.]);
    assert!(fit_plane_translation(src, View::new(&out, other).unwrap(), 1, 1.).is_err());
    assert_eq!(
        fit_plane_translation(src, View::new(&out, shape).unwrap(), 0, 1.).unwrap(),
        [0, 0]
    );
}

#[test]
fn propagate_validation_errors_across_operations() {
    fn process(width: u64, radius: u32, weight: f32) -> Result<(), ImageError> {
        let shape = Shape::new([1, 1, width])?;
        let ball = Ball::new(radius)?;
        let planes = [&[1u8][..]];
        let src = PlaneWindow::new(shape, 0, &planes)?;
        let weights = [weight];
        let kernel = View::new(&weights, shape)?;
        let mut output = [0];
        ball.dilate(
            View::new(planes[0], shape)?,
            ViewMut::new(&mut output, shape)?,
        )?;
        convolve_plane_into(src, 0, kernel, &mut output)?;
        Ok(())
    }

    let before = allocations::count();
    assert_eq!(process(1, 1, 1.), Ok(()));
    let image = process(0, 1, 1.).unwrap_err();
    assert_eq!(image, ImageError::Extent);
    let ball = process(1, 33, 1.).unwrap_err();
    assert_eq!(ball, ImageError::Radius);
    let kernel = process(1, 1, f32::NAN).unwrap_err();
    assert_eq!(kernel, ImageError::Kernel);
    assert_eq!(allocations::count(), before);
    for error in [image, ball, kernel] {
        assert!(!error.to_string().is_empty());
    }
}
