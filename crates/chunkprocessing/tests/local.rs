use chunkprocessing::{
    convolution,
    derivatives::*,
    median::median_windowed_into,
    statistics::*,
    types::{Arithmetic, Logic, Operand, Unary},
    *,
};
#[path = "../../../tests/support/views.rs"]
mod views;
use views::{line, line_mut};
#[test]
fn minimum_seams() {
    let a = [1, 4, 2, 9, 3];
    for cut in 1..5 {
        let v = [
            View::new(&a, Shape::new([cut]).unwrap()).unwrap(),
            View::new(&a[cut as usize..], Shape::new([5 - cut]).unwrap())
                .unwrap()
                .at([cut])
                .unwrap(),
        ];
        let mut b = [77; 6];
        minimum_windowed_into(
            Window::slabs(Shape::new([5]).unwrap(), 0, &v).unwrap(),
            [true],
            ViewMut::new(&mut b, Shape::new([5]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(b, [1, 1, 2, 2, 3, 77]);
    }
}
#[test]
fn box_and_differences() {
    let src = Window::whole(&[3., 6., 9.], Shape::new([1, 1, 3]).unwrap()).unwrap();
    let mut dst = [0.; 3];
    let plan = convolution::Box::new([0, 0, 1]).unwrap();
    plan.convolve_windowed::<f32>(
        src,
        &mut [0.; 6],
        ViewMut::new(&mut dst, Shape::new([1, 1, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [3., 6., 5.]);
    for order in 1..=6 {
        let signal: Vec<f32> = (-3..=3).map(|x| (x as f32).powi(order as i32)).collect();
        let mut out = [0.];
        partial_windowed_into(
            Window::whole(&signal, Shape::new([1, 1, 7]).unwrap()).unwrap(),
            2,
            order,
            ViewMut::new(&mut out, Shape::new([1; 3]).unwrap())
                .unwrap()
                .at([0, 0, 3])
                .unwrap(),
        )
        .unwrap();
        assert_eq!(out[0], [1., 2., 6., 24., 120., 720.][order - 1]);
    }
    assert!(convolution::Box::new([0, usize::MAX, 0]).is_err());
}
#[test]
fn sobel_grid_median_and_missing_coverage() {
    let a: Vec<_> = (0..125).map(|i| (i % 5) as f32).collect();
    let parts: Vec<_> = a
        .as_chunks::<25>()
        .0
        .iter()
        .enumerate()
        .map(|(i, p)| {
            View::new(p, Shape::new([1, 5, 5]).unwrap())
                .unwrap()
                .at([i as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let shape = Shape::new([5; 3]).unwrap();
    let grid = Window::grid(shape, Shape::new([1, 5, 5]).unwrap(), &parts).unwrap();
    let mut out = [99.; 2];
    fn point(s: &mut [f32]) -> ViewMut<'_, f32, 3> {
        ViewMut::new(s, Shape::new([1; 3]).unwrap())
            .unwrap()
            .at([2; 3])
            .unwrap()
    }
    sobel_windowed_into(grid, point(&mut out)).unwrap();
    assert_eq!(out, [2., 99.]);
    median_windowed_into(grid, 1, &mut [0.; 27], point(&mut out)).unwrap();
    assert_eq!(out[0], 2.);
    let only = Window::singleton(shape, parts[2]).unwrap();
    assert_eq!(
        sobel_windowed_into(only, point(&mut out)),
        Err(ImageError::Coverage)
    );
    assert_eq!(
        median_windowed_into(grid, 1, &mut [0.; 26], point(&mut out)),
        Err(ImageError::Workspace)
    );
    assert_eq!(out, [2., 99.]);
    let mut b = [99u8];
    median_windowed_into(
        Window::whole(&[7], Shape::new([1; 3]).unwrap()).unwrap(),
        1,
        &mut [0; 27],
        ViewMut::new(&mut b, Shape::new([1; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(b, [7]);
}
#[test]
fn intensity_contract() -> Result<(), chunkprocessing::ImageError> {
    let shape = Shape::new([2])?;
    let a = [2., 4.];
    let mut b = [0.; 2];
    let src = View::new(&a, shape)?;
    Operand::Scalar(8.).arithmetic_into(src, Arithmetic::Divide, ViewMut::new(&mut b, shape)?)?;
    assert_eq!(b, [4., 2.]);
    assert!(src
        .arithmetic_into(
            View::new(&[1., 0.], shape)?,
            Arithmetic::Divide,
            ViewMut::new(&mut b, shape)?
        )
        .is_err());
    assert_eq!(b, [4., 2.]);
    src.arithmetic_into(8., Arithmetic::Subtract, ViewMut::new(&mut b, shape)?)?;
    assert_eq!(b, [-6., -4.]);
    let mut m = [0; 2];
    for (op, expected) in [
        (Comparison::Less, [1, 0]),
        (Comparison::Equal, [0, 1]),
        (Comparison::LessOrEqual, [1, 1]),
        (Comparison::NotEqual, [1, 0]),
        (Comparison::Greater, [0, 0]),
        (Comparison::GreaterOrEqual, [0, 1]),
    ] {
        src.compare_into(
            View::new(&[3., 4.], shape)?,
            op,
            ViewMut::new(&mut m, shape)?,
        )?;
        assert_eq!(m, expected);
    }
    src.mask_into(
        BinaryView::bytes(&m, shape)?,
        -1.,
        ViewMut::new(&mut b, shape)?,
    )?;
    assert_eq!(b, [-1., 4.]);
    src.range_into([2., 4.], BinaryViewMut::bytes(&mut m, shape)?)?;
    assert_eq!(m, [1, 1]);
    View::new(&[3, 1], shape)?.bitwise_into(
        View::new(&[1, 1], shape)?,
        Logic::Xor,
        ViewMut::new(&mut m, shape)?,
    )?;
    assert_eq!(m, [2, 0]);
    BinaryView::bytes(&[255, 0], shape)?.not_into(BinaryViewMut::bytes(&mut m, shape)?)?;
    assert_eq!(m, [0, 1]);
    View::new(&[0u16, 65535], shape)?.cast_into(ViewMut::new(&mut b, shape)?)?;
    assert_eq!(b, [0., 65535.]);
    Ok(())
}
#[test]
fn distributions() {
    let mut bins = [0; 256];
    line(&[-128i8, 0, 127, -128])
        .histogram_into(&mut bins)
        .unwrap();
    assert_eq!([bins[0], bins[128], bins[255]], [2, 1, 1]);
    let mut counts = [0; 3];
    let keys = [0., 5., 10.];
    line(&[-1., 0., 4., 5., 10., 20., f64::NAN])
        .binned_into(&keys, &mut counts)
        .unwrap();
    assert_eq!(counts, [3, 1, 2]);
    assert!(merge_counts_into(&[1, 1, u64::MAX], &mut counts).is_err());
    assert_eq!(counts, [3, 1, 2]);
    let h = HistogramView::explicit(&keys, &[3, 0, 3]).unwrap();
    let single = HistogramView::explicit(&keys, &[0, 1, 0]).unwrap();
    for estimate in [
        HistogramView::otsu_threshold,
        HistogramView::moments_threshold,
    ] {
        assert_eq!(estimate(h).unwrap(), 5.);
        assert_eq!(estimate(single).unwrap(), 5.);
    }
    assert!(HistogramView::explicit(&keys, &[0; 3]).is_err());
    assert_eq!(h.quantile(0.5).unwrap(), 0.);
    assert_eq!(h.quantile(1.).unwrap(), 10.);
    assert_eq!(
        HistogramView::explicit(&keys, &[1, 1, 1])
            .unwrap()
            .otsu_threshold()
            .unwrap(),
        2.5
    );
    for cut in 0..=3 {
        let a = [0f32, 2., 4.];
        let mut s = Statistics::of(&a[..cut]);
        s.merge(Statistics::of(&a[cut..])).unwrap();
        assert_eq!(
            (
                s.count,
                s.min,
                s.max,
                s.sum,
                s.mean,
                s.variance(),
                s.std_dev()
            ),
            (3, 0., 4., 6., 2., 4., 2.)
        );
    }
}

#[test]
fn explicit_narrowing_and_unary() -> Result<(), chunkprocessing::ImageError> {
    let source = [
        -1.,
        0.5,
        1.5,
        2.5,
        255.7,
        65536.,
        f32::INFINITY,
        f32::NAN,
        f32::NEG_INFINITY,
    ];
    let mut a = [1; 9];
    let mut b = [1; 9];
    let shape = Shape::new([9])?;
    let src = View::new(&source, shape)?;
    src.saturating_cast_into::<u8>(ViewMut::new(&mut a, shape)?)?;
    src.saturating_cast_into::<u16>(ViewMut::new(&mut b, shape)?)?;
    assert_eq!(a, [0, 0, 2, 2, 255, 255, 255, 0, 0]);
    assert_eq!(b, [0, 0, 2, 2, 256, 65535, 65535, 0, 0]);
    let mut c = [0.; 2];
    let shape = Shape::new([2])?;
    View::new(&[2., -3.], shape)?
        .unary_into(Unary::ShiftScale(3., 4.), ViewMut::new(&mut c, shape)?)?;
    assert_eq!(c, [20., 0.]);
    View::new(&[0., 1.], shape)?.clamp_into([2., 0.], ViewMut::new(&mut c, shape)?)?;
    assert_eq!(c, [0., 0.]);
    Ok(())
}
#[test]
fn sobel_borrowed_x_seams() {
    let [d, h, w] = [3, 4, 131];
    let data: Vec<_> = (0..d * h * w).map(|i| (i % 19) as f32).collect();
    let dims = [d, h, w];
    for split in [1, 64, 130] {
        let parts = [
            View::strided(&data, Shape::new([d, h, split]).unwrap(), [524, 131, 1]).unwrap(),
            View::strided(
                &data[split as usize..],
                Shape::new([d, h, w - split]).unwrap(),
                [524, 131, 1],
            )
            .unwrap()
            .at([0, 0, split])
            .unwrap(),
        ];
        let src = Window::slabs(Shape::new(dims).unwrap(), 2, &parts).unwrap();
        let mut out = vec![0.; data.len()];
        sobel_windowed_into(
            src,
            ViewMut::new(&mut out, Shape::new(dims).unwrap()).unwrap(),
        )
        .unwrap();
        for (i, &v) in out.iter().enumerate() {
            let p = [i / 524, i / 131 % 4, i % 131];
            let mut grad = [0f32; 3];
            for t in 0..27 {
                let q = [t / 9, t / 3 % 3, t % 3];
                let idx = std::array::from_fn::<_, 3, _>(|j| (p[j] + q[j]).wrapping_sub(1));
                if (0..3).any(|j| idx[j] >= dims[j] as usize) {
                    continue;
                }
                let a = data[idx[0] * 524 + idx[1] * 131 + idx[2]];
                for axis in 0..3 {
                    let weights = [0.25, 0.5, 0.25];
                    grad[axis] += a
                        * [-1., 0., 1.][q[axis]]
                        * weights[q[(axis + 1) % 3]]
                        * weights[q[(axis + 2) % 3]];
                }
            }
            assert_eq!(v, grad.iter().map(|g| g * g).sum::<f32>().sqrt());
        }
    }
}

#[test]
fn ordered_reductions() {
    let mut bins = [0; 256];
    bins[1] = 2;
    bins[3] = 2;
    let mut eq = HistogramView::dense::<u8>(&bins)
        .unwrap()
        .equalizer([0., 8.])
        .unwrap();
    let mut dst = [99; 6];
    eq.apply(line(&[1u8]), line_mut(&mut dst[..1])).unwrap();
    eq.apply(line(&[1u8, 2, 3, 3, 1]), line_mut(&mut dst[1..]))
        .unwrap();
    assert_eq!(dst, [1, 3, 4, 5, 7, 1]);
    eq.reset();
    eq.apply(line(&[1u8]), line_mut(&mut dst[..1])).unwrap();
    assert_eq!(dst[0], 1);
    assert!(eq.apply(line(&[1u16]), line_mut(&mut [0])).is_err());
    for (op, expected) in [
        (Projection::Identity, 1.),
        (Projection::Abs, 7.),
        (Projection::Square, 25.),
    ] {
        let mut sum = [0.];
        for p in [-3, 4] {
            accumulate_projection(&[p], op, &mut sum).unwrap();
        }
        assert_eq!(sum, [expected]);
    }
}

#[test]
fn pointwise_binding_arithmetic() -> Result<(), chunkprocessing::ImageError> {
    use chunkprocessing::types::Arithmetic::*;
    let shape = Shape::new([4])?;
    let mut out = [0.; 4];
    let a = [0., -0., f32::NAN, 2.];
    let b = [-0., 0., 3., f32::NAN];
    for op in [MinimumRight, MaximumRight] {
        View::new(&a, shape)?.arithmetic_into(
            View::new(&b, shape)?,
            op,
            ViewMut::new(&mut out, shape)?,
        )?;
        assert_eq!(out.map(f32::to_bits), b.map(f32::to_bits));
    }
    Operand::Scalar(1.).arithmetic_into(
        View::new(&a, shape)?,
        DivideIeee,
        ViewMut::new(&mut out, shape)?,
    )?;
    assert_eq!(&out[..2], &[f32::INFINITY, f32::NEG_INFINITY]);
    assert!(out[2].is_nan());
    assert_eq!(out[3], 0.5);
    let mut mask = [9; 4];
    View::new(&[0u8, 1, 2, 255], Shape::new([4])?)?.compare_into(
        2,
        Comparison::GreaterOrEqual,
        ViewMut::new(&mut mask, Shape::new([4])?)?,
    )?;
    assert_eq!(mask, [0, 0, 1, 1]);
    Ok(())
}

#[test]
fn sobel_fuses_squared_components_in_xyz_order() {
    // Each face impulse contributes one quarter of its value to one component.
    // Scalar fmaf and sqrtf give 1105327220. Split squares give 1105327219.
    let mut input = [0.; 27];
    for (i, bits) in [(14, 1099401096), (16, 1097674029), (22, 1099462776)] {
        input[i] = 4. * f32::from_bits(bits);
    }
    let mut dst = [0.; 27];
    sobel_windowed_into(
        Window::whole(&input, Shape::new([3; 3]).unwrap()).unwrap(),
        ViewMut::new(&mut dst, Shape::new([3; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(dst[13].to_bits(), 1105327220);
}

#[test]
fn clamp_follows_the_same_rules_across_partitions() {
    fn apply(src: &[f32], lo: f32, hi: f32, dst: &mut [f32]) -> Result<(), ImageError> {
        let shape = Shape::new([src.len() as u64])?;
        View::new(src, shape)?.clamp_into([lo, hi], ViewMut::new(dst, shape)?)
    }
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/clamp-extended.json")).unwrap();
    let number = |v: &serde_json::Value| v.as_str().unwrap().parse::<f32>().unwrap();
    let samples: Vec<_> = fixture["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(number)
        .collect();
    let check = |x: f32, y: f32| {
        if y.is_nan() {
            assert!(x.is_nan());
        } else {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    };
    for case in fixture["cases"].as_array().unwrap() {
        let (lo, hi) = (number(&case[0]), number(&case[1]));
        let expected: Vec<_> = case[2].as_array().unwrap().iter().map(number).collect();
        for n in [1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 131] {
            let src: Vec<f32> = samples.iter().copied().cycle().take(n).collect();
            let mut out = vec![77.; n + 3];
            let mut split = vec![88.; n];
            apply(&src, lo, hi, &mut out[1..=n]).unwrap();
            let cut = n / 3;
            if cut > 0 {
                apply(&src[..cut], lo, hi, &mut split[..cut]).unwrap();
            }
            apply(&src[cut..], lo, hi, &mut split[cut..]).unwrap();
            assert_eq!(out[0], 77.);
            assert_eq!(out[n + 1..], [77.; 2]);
            for i in 0..n {
                check(out[1 + i], expected[i % expected.len()]);
                check(split[i], out[1 + i]);
            }
        }
    }
    let mut dst = [77.; 2];
    assert_eq!(
        View::new(&[1.], Shape::new([1]).unwrap())
            .unwrap()
            .clamp_into(
                [f32::NAN, 0.],
                ViewMut::new(&mut dst, Shape::new([2]).unwrap()).unwrap()
            ),
        Err(ImageError::Layout)
    );
    assert_eq!(dst, [77.; 2]);
}

#[test]
fn clamp_matches_lower_then_upper_including_subnormals() {
    // An independent total-order oracle gives -0 < +0 after excluding NaNs.
    let values = [
        f32::NEG_INFINITY,
        f32::MIN,
        -f32::MIN_POSITIVE,
        -f32::from_bits(1),
        -0.,
        0.,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::from_bits(0xffc01234),
    ];
    let src: Vec<_> = values.into_iter().cycle().take(137).collect();
    let mut dst = vec![0.; src.len()];
    for lo in values {
        for hi in values {
            let shape = Shape::new([src.len() as u64]).unwrap();
            View::new(&src, shape)
                .unwrap()
                .clamp_into([lo, hi], ViewMut::new(&mut dst, shape).unwrap())
                .unwrap();
            for (&x, &actual) in src.iter().zip(&dst) {
                if x.is_nan() || lo.is_nan() || hi.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    let lower = if x.total_cmp(&lo).is_lt() { lo } else { x };
                    let expected = if lower.total_cmp(&hi).is_gt() {
                        hi
                    } else {
                        lower
                    };
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
    }
}

#[test]
fn pointwise_views_validate_before_writing_and_ignore_capacity() -> Result<(), ImageError> {
    let shape = Shape::new([2, 3])?;
    let transposed = Shape::new([3, 2])?;
    let data = [1., 2., 3., 4., 5., 6., 0.];
    let a = View::new(&data, shape)?;
    let mut dst = [99.; 7];
    let mut bytes = [99; 7];
    let wrong = Err(ImageError::Layout);
    assert_eq!(
        a.arithmetic_into(
            View::new(&data, transposed)?,
            Arithmetic::Add,
            ViewMut::new(&mut dst, shape)?
        ),
        wrong
    );
    assert_eq!(
        a.unary_into(Unary::Square, ViewMut::new(&mut dst, transposed)?),
        wrong
    );
    assert_eq!(
        a.mask_into(
            BinaryView::bytes(&[1; 6], transposed)?,
            0.,
            ViewMut::new(&mut dst, shape)?
        ),
        wrong
    );
    assert_eq!(
        a.range_into([1., 6.], BinaryViewMut::bytes(&mut bytes[..6], transposed)?),
        wrong
    );
    assert_eq!(
        a.compare_into(
            View::new(&data, transposed)?,
            Comparison::Equal,
            ViewMut::new(&mut bytes, shape)?
        ),
        wrong
    );
    let b = View::new(&[2u8; 6], shape)?;
    assert_eq!(
        b.bitwise_into(
            View::new(&[1; 6], transposed)?,
            Logic::And,
            ViewMut::new(&mut bytes, shape)?
        ),
        wrong
    );
    assert_eq!(
        a.at([1, 0])?
            .arithmetic_into(2., Arithmetic::Add, ViewMut::new(&mut dst, shape)?),
        Err(ImageError::Bounds)
    );
    assert_eq!(
        View::strided(&data, shape, [4, 1])?.unary_into(Unary::Abs, ViewMut::new(&mut dst, shape)?),
        wrong
    );
    assert_eq!(dst, [99.; 7]);
    assert_eq!(bytes, [99; 7]);
    b.bitwise_into(
        View::new(&[1; 6], shape)?,
        Logic::And,
        ViewMut::new(&mut bytes, shape)?,
    )?;
    assert_eq!(bytes, [0, 0, 0, 0, 0, 0, 99]);
    b.bitwise_into(
        View::new(&[1; 6], shape)?,
        Logic::Difference,
        ViewMut::new(&mut bytes, shape)?,
    )?;
    assert_eq!(bytes, [2, 2, 2, 2, 2, 2, 99]);
    b.bitwise_not_into(ViewMut::new(&mut bytes, shape)?)?;
    assert_eq!(bytes, [253, 253, 253, 253, 253, 253, 99]);
    BinaryView::bytes(&[2; 6], shape)?.logic_into(
        BinaryView::bytes(&[1; 6], shape)?,
        Logic::And,
        BinaryViewMut::bytes(&mut bytes[..6], shape)?,
    )?;
    assert_eq!(bytes, [1, 1, 1, 1, 1, 1, 99]);
    Operand::Scalar(2.).arithmetic_into(
        3.,
        Arithmetic::Subtract,
        ViewMut::new(&mut dst, shape)?,
    )?;
    assert_eq!(dst, [-1., -1., -1., -1., -1., -1., 99.]);
    Operand::Scalar(60.).arithmetic_into(a, Arithmetic::Divide, ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(dst, [60., 30., 20., 15., 12., 10., 99.]);
    Ok(())
}

#[test]
fn packed_range_and_mask_respect_row_ends() -> Result<(), ImageError> {
    let shape = Shape::new([2, 65])?;
    let mut data = std::array::from_fn::<_, 130, _>(|i| i as f32);
    data[64] = f32::NAN;
    let a = View::new(&data, shape)?;
    let mut bits = [u64::MAX; 4];
    a.range_into([63., 129.], BinaryViewMut::packed(&mut bits, shape)?)?;
    assert_eq!(bits, [1 << 63, 0, u64::MAX, 1]);
    let mut dst = [7.; 131];
    a.mask_into(
        BinaryView::packed(&bits, shape)?,
        -1.,
        ViewMut::new(&mut dst, shape)?,
    )?;
    for (i, &v) in dst[..130].iter().enumerate() {
        assert_eq!(v, if i == 63 || i >= 65 { i as f32 } else { -1. });
    }
    assert_eq!(dst[130], 7.);
    Ok(())
}
