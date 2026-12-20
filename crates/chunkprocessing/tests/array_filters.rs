use chunkprocessing::{array_filters::*, Gaussian, GaussianMode};

#[test]
fn upper_median_and_reflected_ramp() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/array-filters.json")).unwrap();
    let data = |key: &str| {
        fixture[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap() as u16)
            .collect::<Vec<_>>()
    };
    let offsets: Vec<_> = (0..8)
        .map(|i| [i / 4 - 1, i / 2 % 2 - 1, i % 2 - 1])
        .collect();
    let plan = Neighborhood {
        operation: Operation::Median,
        offsets: &offsets,
        mode: Mode::Reflect,
        cval: 0,
    };
    let mut dst = [99; 8];
    assert_eq!(plan.workspace([2; 3]).unwrap(), 8);
    assert!(plan
        .apply_into([2; 3], &data("cube"), &mut dst, &mut [0; 7])
        .is_err());
    assert_eq!(dst, [99; 8]);
    plan.apply_into([2; 3], &data("cube"), &mut dst, &mut [0; 8])
        .unwrap();
    assert_eq!(dst.as_slice(), data("median2"));
    for rank in [2, 3] {
        let mut out = [0f32; 3];
        sobel_magnitude_into([1, 1, 3], rank, &[0f32, 1., 2.], &mut out).unwrap();
        assert_eq!(
            out.as_slice(),
            data(&format!("sobel{rank}"))
                .into_iter()
                .map(f32::from)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn boundaries_and_invalid_layouts() {
    let mut out = [99; 3];
    for (mode, expected) in [
        (Mode::Reflect, 2),
        (Mode::Mirror, 7),
        (Mode::Wrap, 9),
        (Mode::Constant, 5),
        (Mode::Nearest, 2),
    ] {
        let plan = Neighborhood {
            operation: Operation::Maximum,
            offsets: &[[0, 0, -1]],
            mode,
            cval: 5,
        };
        plan.apply_into([1, 1, 3], &[2, 7, 9], &mut out, &mut [])
            .unwrap();
        assert_eq!(out, [expected, 2, 7]);
        assert!(plan.workspace([usize::MAX, 2, 1]).is_err());
    }
    let g = Gaussian::new([1.; 3], Some([1; 3]), GaussianMode::ZyxReflect).unwrap();
    let mut dst = [77.; 3];
    assert!(gaussian_into(
        [1, 1, 3],
        &[1.; 3],
        &mut dst,
        &mut [0.; 5],
        &g,
        Mode::Wrap,
        0.
    )
    .is_err());
    assert_eq!(dst, [77.; 3]);
    gaussian_into(
        [1, 1, 3],
        &[1.; 3],
        &mut dst,
        &mut [0.; 6],
        &g,
        Mode::Constant,
        1.,
    )
    .unwrap();
    assert_eq!(dst, [1.; 3]);
}

#[test]
fn shared_centered_ramp_and_promoted_sobel() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/array-analysis.json")).unwrap();
    let mut x = [0f64; 5];
    let plan = Analysis::new(Kind::Gradient, Method::Centered, 0., 0.).unwrap();
    let mut work = vec![0.; plan.workspace([1, 1, 5]).unwrap()];
    plan.apply_into(
        [1, 1, 5],
        &[0., 1., 2., 3., 4.],
        &mut [&mut [0.; 5], &mut [0.; 5], &mut x],
        &mut work,
    )
    .unwrap();
    for (i, &v) in x.iter().enumerate() {
        assert_eq!(Some(v), fixture["dx"][i].as_f64());
    }
    let mut bits = [0u16; 3];
    sobel_magnitude_into([1, 1, 3], 2, &[0u8, 3, 6], &mut bits).unwrap();
    assert_eq!(bits, [0x4a00, 0x4800, 0x4a00]);
}

#[test]
fn fourth_order_extends_before_smoothing() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/array-analysis.json")).unwrap();
    let plan = Analysis::new(Kind::Gradient, Method::Centered4, 1., 0.).unwrap();
    assert!(Analysis::new(Kind::Hessian, Method::Centered4, 1., 0.).is_err());
    assert!(plan.workspace([1, 1, usize::MAX]).is_err());
    for shape in [[5, 1, 1], [1, 5, 1], [1, 1, 5]] {
        let [_, h, w] = shape;
        let n = 7 * h * w + 12 * (h + w);
        assert_eq!(plan.workspace(shape).unwrap(), n);
        let mut work = vec![42.; n + 1];
        let mut out = [[99.; 5]; 3];
        let a = [0., 1., 2., 3., 4.];
        assert!(plan
            .apply_into(
                shape,
                &a,
                &mut out.each_mut().map(|x| x.as_mut_slice()),
                &mut work[..n - 1]
            )
            .is_err());
        assert_eq!(out, [[99.; 5]; 3]);
        plan.apply_into(
            shape,
            &a,
            &mut out.each_mut().map(|x| x.as_mut_slice()),
            &mut work,
        )
        .unwrap();
        assert_eq!(work[n], 42.);
        for (size, row) in shape.into_iter().zip(out) {
            for (i, sample) in row.into_iter().enumerate() {
                let expected = if size == 1 {
                    0.
                } else {
                    fixture["centered4_sigma1"][i].as_f64().unwrap()
                };
                assert!((sample - expected).abs() < 1e-12);
            }
        }
    }
}
