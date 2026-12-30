//! Whole-image conveniences must use the same kernels as the pooled calls.
use chunkprocessing::{
    convolution::*,
    derivatives::*,
    linear_algebra::Pca,
    median::*,
    morphology::*,
    resampling::{Exterior, Mapping, Spline},
    Boundary, ImageError, Shape, View, ViewMut,
};
#[path = "../../../tests/support/allocations.rs"]
mod allocations;
type Result = std::result::Result<(), ImageError>;

#[test]
fn median_storage_and_guards() -> Result {
    let shape = Shape::new([3, 5, 7])?;
    let pixels: [u8; 105] = std::array::from_fn(|i| (i * 37) as u8);
    let src = View::new(&pixels, shape)?;
    let mut dst = [255; 106];
    let mut other = [0; 105];
    let n = median_preferred_scratch_len::<u8>(shape, 2)?;
    let before = allocations::bytes();
    median_into(src, 2, ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(allocations::bytes() - before, n);
    let before = allocations::count();
    median_with_workspace_into(src, 2, &mut [0; 125], ViewMut::new(&mut other, shape)?)?;
    assert_eq!(allocations::count(), before);
    assert_eq!(dst[..105], other);
    assert_eq!(dst[105], 255);
    let mut out = [0f32; 105];
    median_output_into(src, 2, Boundary::Reflect, ViewMut::new(&mut out, shape)?)?;
    median_with_boundary_into(src, 2, Boundary::Reflect, ViewMut::new(&mut other, shape)?)?;
    assert_eq!(out, other.map(f32::from));
    let before = allocations::count();
    assert_eq!(
        median_into(src, usize::MAX, ViewMut::new(&mut dst, shape)?),
        Err(ImageError::Overflow)
    );
    assert_eq!(
        median_into(src, 2, ViewMut::new(&mut dst, Shape::new([5, 3, 7])?)?),
        Err(ImageError::Layout)
    );
    assert_eq!(allocations::count(), before);
    Ok(())
}

#[test]
fn morphology_and_objects() -> Result {
    let shape = Shape::new([1, 1, 5])?;
    let src = View::new(&[0u8, 1, 0, 1, 1], shape)?;
    let mut dst = [0; 5];
    let b = Ball::new(1)?.xy();
    let before = allocations::count();
    b.dilate(src, ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(allocations::count(), before);
    assert_eq!(dst, [1; 5]);
    let rect = Rectangle {
        size: [1, 1, 3],
        anchor: [0, 0, 1],
        boundary: Boundary::Nearest,
    };
    rect.open(src, ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(dst, [0, 0, 0, 1, 1]);
    let mut ids = [0; 5];
    assert_eq!(
        connected_components_into(src, ViewMut::new(&mut ids, shape)?)?,
        2
    );
    assert_eq!(ids, [0, 1, 0, 2, 2]);
    let mut wide = [0u64; 5];
    assert_eq!(label_into(src, 1, ViewMut::new(&mut wide, shape)?)?, 2);
    assert_eq!(wide, ids.map(u64::from));
    edit_into(src, Edit::RemoveSmall(1), ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(dst, [0, 0, 0, 1, 1]);
    let mut distance = [0.; 5];
    edt_into(src, ViewMut::new(&mut distance, shape)?)?;
    assert_eq!(distance, [0., 1., 0., 1., 2.]);
    let mut signed = [0.; 5];
    signed_distance_into(src, 3, ViewMut::new(&mut signed, shape)?)?;
    // The signed band includes virtual background just outside both Z faces.
    assert_eq!(signed, [1., -1., 1., -1., -1.]);
    Ok(())
}

#[test]
fn centered_partials_on_all_axes() -> Result {
    for (a, axis) in [Axis::Z, Axis::Y, Axis::X].into_iter().enumerate() {
        let mut dims = [1; 3];
        dims[a] = 9;
        let shape = Shape::new(dims)?;
        let mut left = dims;
        let mut right = dims;
        left[a] = 4;
        right[a] = 5;
        let mut start = [0; 3];
        start[a] = 4;
        let mut factorial = 1.;
        for order in 1..=6 {
            factorial *= order as f32;
            let x: [f32; 9] = std::array::from_fn(|i| (i as f32 - 4.).powi(order as i32));
            let parts = [
                View::new(&x[..4], Shape::new(left)?)?,
                View::new(&x[4..], Shape::new(right)?)?.at(start)?,
            ];
            let src = View::new(&x, shape)?;
            let win = chunkprocessing::Window::slabs(shape, a, &parts)?;
            let mut dense = [0.; 9];
            let mut split = [0.; 9];
            let before = allocations::bytes();
            let filter = Partial::new(axis, order)?;
            filter.convolve(src, ViewMut::new(&mut dense, shape)?)?;
            filter.convolve_windowed(win, ViewMut::new(&mut split, shape)?)?;
            assert_eq!(allocations::bytes(), before);
            assert_eq!(dense, split);
            assert_eq!(dense[4], factorial);
            partial_into(src, a, order, ViewMut::new(&mut split, shape)?)?;
            assert_eq!(dense, split);
        }
        // An impulse samples the convolution kernel in its original order.
        let impulse = [0., 0., 0., 0., 1., 0., 0., 0., 0.];
        let mut response = [0.; 9];
        Partial::new(axis, 1)?.convolve(
            View::new(&impulse, shape)?,
            ViewMut::new(&mut response, shape)?,
        )?;
        assert_eq!(response, [0., 0., 0., 0.5, 0., -0.5, 0., 0., 0.]);
        let x = [0., 1., 2., 3., 4., 5., 6., 7., 8.];
        let mut out = [0.; 9];
        let mut edges = [Boundary::Mirror; 3];
        edges[a] = Boundary::Periodic;
        Partial::new(axis, 1)?
            .boundaries(edges)
            .convolve(View::new(&x, shape)?, ViewMut::new(&mut out, shape)?)?;
        assert_eq!(out, [-3.5, 1., 1., 1., 1., 1., 1., 1., -3.5]);
        Partial::new(axis, 1)?
            .boundary(Boundary::Nearest)
            .convolve(View::new(&x, shape)?, ViewMut::new(&mut out, shape)?)?;
        assert_eq!(out, [0.5, 1., 1., 1., 1., 1., 1., 1., 0.5]);
    }
    assert!(Partial::new(Axis::X, 0).is_err());
    assert!(Partial::new(Axis::X, 7).is_err());
    Ok(())
}

#[test]
fn gaussian_derivative_physical_axes_and_default_exterior() -> Result {
    let shape = Shape::new([1, 1, 3])?;
    let src = View::new(&[1., 2., 4.], shape)?;
    let p = GaussianPartial::new([0., 0., 1.], [0, 0, 1])?.with_radius([0, 0, 1]);
    let edges = [Boundary::Reflect, Boundary::Nearest, Boundary::Periodic];
    let axes = [2, 0, 1];
    let w = 1. / (2. + 0.5_f64.exp());
    for (filter, diffs) in [
        (p, [2., 3., -2.]),
        (p.boundary(Boundary::Nearest), [1., 3., 2.]),
        (p.axis_order(axes)?.boundaries(edges), [-2., 3., -1.]),
        (p.boundaries(edges).axis_order(axes)?, [-2., 3., -1.]),
    ] {
        let mut dst = [0_f64; 3];
        filter.convolve(src, ViewMut::new(&mut dst, shape)?)?;
        for (v, d) in dst.into_iter().zip(diffs) {
            assert!((v - d * w).abs() < 1e-14);
        }
    }
    assert!(p.axis_order([1, 1, 2]).is_err());
    assert!(p.axis_order([0, 1, usize::MAX]).is_err());
    assert!(GaussianPartial::new([f64::NAN; 3], [1; 3]).is_err());
    assert!(GaussianPartial::new([-1.; 3], [1; 3]).is_err());
    assert!(GaussianPartial::new([1.; 3], [0, 7, 0]).is_err());
    Ok(())
}

#[test]
fn automatic_gaussian_and_derivatives() -> Result {
    let shape = Shape::new([2, 3, 4])?;
    let x: [f32; 24] = std::array::from_fn(|i| i as f32);
    let src = View::new(&x, shape)?;
    let mut a = [0.; 24];
    let mut b = [0.; 24];
    let filter = Gaussian::new([1.; 3])?.boundary(Boundary::Reflect);
    let p = GaussianPartial::new([1.; 3], [0; 3])?.boundary(Boundary::Reflect);
    filter.convolve(src, ViewMut::new(&mut a, shape)?)?;
    gaussian_lines_into(src, &filter, [0, 1, 2], ViewMut::new(&mut b, shape)?)?;
    assert_eq!(a, b);
    gaussian_propagate_into(src, &p, ViewMut::new(&mut b, shape)?)?;
    assert_eq!(a, b);
    let p = GaussianPartial::new([1.; 3], [0, 0, 1])?.boundary(Boundary::Reflect);
    p.convolve(src, ViewMut::new(&mut a, shape)?)?;
    p.convolve_with_workspace(src, &mut [0.; 24], ViewMut::new(&mut b, shape)?)?;
    assert_eq!(a, b);
    let integers = x.map(|v| v as i16);
    let mut actual = [0; 24];
    p.convolve_integer(
        View::new(&integers, shape)?,
        ViewMut::new(&mut actual, shape)?,
    )?;
    assert_eq!(actual, b.map(|v| v.round_ties_even() as i16));
    let mut pooled = [0.; 24];
    p.convolve_with_workspace(src, &mut [0.; 4], ViewMut::new(&mut pooled, shape)?)?;
    assert_eq!(pooled, b);
    let mut cache = vec![0.; p.required_integer_workspace(shape)?];
    let mut same = [0; 24];
    let before = allocations::count();
    p.convolve_integer_with_workspace(
        View::new(&integers, shape)?,
        &mut cache,
        ViewMut::new(&mut same, shape)?,
    )?;
    assert_eq!(allocations::count(), before);
    assert_eq!(same, actual);
    let mut fields = [[0.; 24]; 3];
    Operator::new(Kind::Gradient, Method::Centered, 0., 0.)?
        .apply(src, &mut fields.each_mut().map(|a| &mut a[..]))?;
    assert_eq!(fields[2][1], 1.);
    Ok(())
}

#[test]
fn spline_and_pca() -> Result {
    let shape = Shape::new([1, 2, 3])?;
    let data = [1u16, 2, 3, 4, 5, 6];
    let mut dst = [0; 6];
    let spline = Spline {
        rank: 2,
        order: 3,
        exterior: Exterior::Nearest,
        fill: 0.,
    };
    spline.resample_into(
        View::new(&data, shape)?,
        Mapping::Zoom { grid: false },
        ViewMut::new(&mut dst, shape)?,
    )?;
    assert_eq!(data, dst);
    let mut p = Pca::new(2)?;
    p.update(&[&[0., 1., 2.], &[0.; 3]])?;
    let mut values = [0.; 2];
    let mut rows = [0.; 4];
    p.solve_into((&mut values, &mut rows))?;
    assert!(values[0] > 0.);
    assert_eq!(values[1], 0.);
    Ok(())
}

#[test]
fn trivial_and_invalid_calls_do_not_rent_scratch() -> Result {
    let shape = Shape::new([1, 1, 4])?;
    let src = View::new(&[2u8, 0, 3, 0], shape)?;
    let mut dst = [99; 4];
    let before = allocations::count();
    assert_eq!(
        edit_into(src, Edit::FillHoles(1, 0), ViewMut::new(&mut dst, shape)?),
        Err(ImageError::Kernel)
    );
    assert_eq!(dst, [99; 4]);
    median_into(src, 0, ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(dst, [2, 0, 3, 0]);
    assert_eq!(allocations::count(), before);
    Ok(())
}

#[test]
fn sparse_and_packed_masks_use_the_same_geometry() -> Result {
    use chunkprocessing::{BinaryView, BinaryViewMut};
    let shape = Shape::new([1, 1, 5])?;
    let src = View::new(&[0u8, 1, 0, 1, 0], shape)?;
    let footprint = Neighborhood {
        offsets: &[[0, 0, -1], [0, 0, 0], [0, 0, 1]],
        boundary: Boundary::default(),
    };
    let mut out = [0; 5];
    footprint.close(src, ViewMut::new(&mut out, shape)?)?;
    assert_eq!(out, [0, 1, 1, 1, 0]);
    let mut wide = [0; 5];
    footprint.structured_wide(
        src,
        Operation::Closing,
        &[0; 3],
        ViewMut::new(&mut wide, shape)?,
    )?;
    assert_eq!(out, wide);
    let mut packed = [0];
    Ball::new(1)?.xy().apply_packed(
        BinaryView::packed(&[0b01010], shape)?,
        BinaryFilter::Dilate,
        BinaryViewMut::packed(&mut packed, shape)?,
    )?;
    assert_eq!(packed, [0b11111]);
    Ok(())
}

#[test]
fn gaussian_partial_dispatch_keeps_bits_and_borrowed_storage() -> Result {
    let shape = Shape::new([3, 5, 67])?;
    let input: Vec<u32> = (0..shape.elements()?)
        .map(|i| (1 << 24) + (i * 37 % 251) as u32)
        .collect();
    let floats: Vec<_> = input.iter().map(|&v| f64::from(v) / 17.).collect();
    let n = input.len();
    let mut automatic = vec![0_f64; n];
    let mut out = vec![0_f64; n + 1];
    let mut work = vec![997_f64; 2 * 5 * 67 + 1];
    for axis in 0..3 {
        let mut orders = [0; 3];
        orders[axis] = 1;
        for edges in [
            [Boundary::default(); 3],
            [Boundary::Reflect, Boundary::Mirror, Boundary::Periodic],
            [
                Boundary::Constant(-1.25),
                Boundary::Nearest,
                Boundary::Reflect,
            ],
        ] {
            let f = GaussianPartial::new([0.75, 1.3, 1.1], orders)?.boundaries(edges);
            let planes = f.required_workspace(shape)?;
            assert_eq!(planes, 2 * 5 * 67);
            let src = View::new(&floats, shape)?;
            f.convolve(src, ViewMut::new(&mut automatic, shape)?)?;
            let taps = (7 + 11 + 9) * size_of::<f64>();
            for size in [67, planes] {
                work.fill(997.);
                out.fill(-777.);
                let before = allocations::bytes();
                f.convolve_with_workspace(src, &mut work[..size], ViewMut::new(&mut out, shape)?)?;
                assert_eq!(allocations::bytes() - before, taps);
                assert!(out
                    .iter()
                    .zip(&automatic)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                assert_eq!(out[n], -777.);
                assert_eq!(work[size], 997.);
                assert_ne!(work[size - 1], 997.);
            }
            out.fill(-777.);
            assert_eq!(
                f.convolve_with_workspace(src, &mut work[..66], ViewMut::new(&mut out, shape)?),
                Err(ImageError::Workspace)
            );
            assert!(out.iter().all(|&x| x == -777.));
            let src = View::new(&input, shape)?;
            let mut a = vec![0_f32; n];
            let mut b = a.clone();
            f.convolve(src, ViewMut::new(&mut a, shape)?)?;
            f.convolve_with_workspace(src, &mut [0.; 67], ViewMut::new(&mut b, shape)?)?;
            assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(f.axis_order([1, 0, 2])?.required_workspace(shape)?, 67);
        }
    }
    for (sigma, orders, count) in [
        ([1.; 3], [1, 1, 0], 67),
        ([1.; 3], [0, 2, 0], 67),
        ([0., 1., 1.], [0, 0, 1], 5 * 67),
        ([0., 0., 1.], [0, 0, 1], 0),
        ([0.; 3], [1, 0, 0], 0),
    ] {
        assert_eq!(
            GaussianPartial::new(sigma, orders)?.required_workspace(shape)?,
            count
        );
    }
    Ok(())
}

#[test]
fn gaussian_partial_extreme_scales_and_near_equal_neighbors() -> Result {
    let shape = Shape::new([1, 1, 3])?;
    let input = View::new(&[0., 0., 1.], shape)?;
    let filter = |s, n| {
        GaussianPartial::new([0., 0., s], [0, 0, n])
            .unwrap()
            .with_radius([0, 0, 1])
    };
    let mut dst = [777_f64; 3];
    for order in [1, 3, 5] {
        filter(1e-200, order).convolve(input, ViewMut::new(&mut dst, shape)?)?;
        assert_eq!(dst, [0.; 3]);
    }
    dst.fill(777.);
    assert_eq!(
        filter(1e-200, 2).convolve(input, ViewMut::new(&mut dst, shape)?),
        Err(ImageError::Kernel)
    );
    assert_eq!(dst, [777.; 3]);
    filter(1e155, 1).convolve(input, ViewMut::new(&mut dst, shape)?)?;
    assert!(dst[1] > 0. && (dst[1] - 1e-310 / 3.).abs() <= f64::from_bits(1));
    let offset = 2_f64.powi(50);
    let src = [offset, offset, offset + 0.25];
    filter(1., 1).convolve(View::new(&src, shape)?, ViewMut::new(&mut dst, shape)?)?;
    assert!((dst[1] - 0.25 / (2. + 0.5_f64.exp())).abs() < 1e-15);
    Ok(())
}
