use chunkprocessing::{registration::slice_shift, *};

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
    assert!(convolve_plane_into(input, 0, bad, &mut result).is_err());
    assert_eq!(result, data);
}

#[test]
fn plane_views_check_shape_origin_and_layout_before_writes() {
    let shape = Shape::new([2, 3]).unwrap();
    let src = View::new(&[1., 2., 3., 4., 5., 6., 99.], shape).unwrap();
    let other = Shape::new([3, 2]).unwrap();
    let mut out = [77.; 7];
    let apply = |s: View<f32, 2>, d: ViewMut<f32, 2>| {
        convolve_xy_plane_into(s, Axis::X, &[1.], PlaneBoundary::Zero, d)
    };
    assert!(apply(src, ViewMut::new(&mut out, other).unwrap()).is_err());
    assert!(apply(
        src.at([1, 0]).unwrap(),
        ViewMut::new(&mut out, shape).unwrap()
    )
    .is_err());
    assert!(apply(src, ViewMut::strided(&mut out, shape, [4, 1]).unwrap()).is_err());
    assert_eq!(out, [77.; 7]);
    apply(src, ViewMut::new(&mut out, shape).unwrap()).unwrap();
    assert_eq!(out, [1., 2., 3., 4., 5., 6., 77.]);
    assert!(slice_shift(src, View::new(&out, other).unwrap(), 1, 1.).is_err());
    assert_eq!(
        slice_shift(src, View::new(&out, shape).unwrap(), 0, 1.).unwrap(),
        [0, 0]
    );
}

#[test]
fn propagate_validation_errors_across_operations() {
    fn process(width: u64, radius: u32) -> Result<(), Box<dyn std::error::Error>> {
        let shape = Shape::new([1, 1, width])?;
        let _ball = Ball::new(radius)?;
        let planes = [&[1u8][..]];
        let src = PlaneWindow::new(shape, 0, &planes)?;
        let kernel = View::new(&[f32::NAN], shape)?;
        convolve_plane_into(src, 0, kernel, &mut [0])?;
        Ok(())
    }

    let image = process(0, 1).unwrap_err();
    assert_eq!(image.downcast_ref(), Some(&ImageError::Extent));
    let ball = process(1, 33).unwrap_err();
    assert_eq!(ball.downcast_ref(), Some(&MorphologyError::Radius));
    let kernel = process(1, 1).unwrap_err();
    assert_eq!(kernel.downcast_ref(), Some(&ConvolutionError::Kernel));
    for error in [image, ball, kernel] {
        assert!(!error.to_string().is_empty());
    }
}
