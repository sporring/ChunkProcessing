use chunkprocessing::{
    morphology::{bounding_boxes_into, edt_with_workspace_into, label_windowed_into},
    resampling::{resample_into, Exterior, Interpolation, Mapping, Options},
    ImageError, Shape, View, ViewMut, Window,
};

#[test]
fn face_edge_corner_across_independent_planes() {
    let a = [1u16, 0, 0, 0, 1, 0, 0, 0, 0];
    let b = [0u16, 0, 0, 0, 0, 0, 0, 0, 1];
    let planes = [
        View::new(&a, Shape::new([1, 3, 3]).unwrap()).unwrap(),
        View::new(&b, Shape::new([1, 3, 3]).unwrap())
            .unwrap()
            .at([1, 0, 0])
            .unwrap(),
    ];
    let window = Window::slabs(Shape::new([2, 3, 3]).unwrap(), 0, &planes).unwrap();
    let mut ids = [99usize; 18];
    let mut work = [99usize; 11];
    for (k, expected) in [(1, [1, 2, 3]), (2, [1, 1, 2]), (3, [1, 1, 1])] {
        let n = label_windowed_into(
            window,
            k,
            &mut work[..10],
            ViewMut::new(&mut ids, window.shape()).unwrap(),
        )
        .unwrap();
        assert_eq!(n, expected[2]);
        assert_eq!([ids[0], ids[4], ids[17]], expected);
        assert_eq!(ids.iter().filter(|&&id| id != 0).count(), 3);
        assert_eq!(work[10], 99);
    }
    let before = ids;
    assert_eq!(
        label_windowed_into(
            window,
            1,
            &mut work[..9],
            ViewMut::new(&mut ids, window.shape()).unwrap()
        ),
        Err(ImageError::Workspace)
    );
    assert_eq!(ids, before);
}

#[test]
fn compact_labels_and_sparse_boxes() {
    let f: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/label-bridge.json")).unwrap();
    let input: Vec<u8> = serde_json::from_value(f["mask"].clone()).unwrap();
    let mut ids = [0u32; 27];
    let mut work = [0; 15];
    let n = label_windowed_into(
        Window::whole(&input, Shape::new([3, 3, 3]).unwrap()).unwrap(),
        1,
        &mut work,
        ViewMut::new(&mut ids, Shape::new([3, 3, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(n, 3);
    assert_eq!(serde_json::json!(ids), f["labels"]);
    ids[7] = 0;
    let (mut lo, mut hi, mut present) = ([[9; 3]; 3], [[9; 3]; 3], [1; 3]);
    bounding_boxes_into(
        View::new(&ids, Shape::new([3, 3, 3]).unwrap()).unwrap(),
        &mut lo,
        &mut hi,
        &mut present,
    )
    .unwrap();
    assert_eq!(present, [1, 0, 1]);
    assert_eq!(lo, [[0; 3], [0; 3], [2; 3]]);
    assert_eq!(hi, [[3, 1, 3], [0; 3], [3; 3]]);
}

#[test]
fn distance_matches_exhaustive_sites() {
    let dims = Shape::new([2, 2, 3]).unwrap();
    let mut line = [[0.; 3]; 3];
    let mut dst = [0.; 12];
    for mask in 0..4096 {
        let src: [u8; 12] = std::array::from_fn(|i| ((mask >> i) & 1) as u8);
        edt_with_workspace_into(
            View::new(&src, dims).unwrap(),
            &mut line,
            ViewMut::new(&mut dst, dims).unwrap(),
        )
        .unwrap();
        for (i, &v) in dst.iter().enumerate() {
            let (z, y, x) = (i / 6, i / 3 % 2, i % 3);
            let d2 = src
                .iter()
                .enumerate()
                .filter(|(_, a)| **a == 0)
                .map(|(j, _)| {
                    z.abs_diff(j / 6).pow(2)
                        + y.abs_diff(j / 3 % 2).pow(2)
                        + x.abs_diff(j % 3).pow(2)
                })
                .min()
                .unwrap_or((z + 1).pow(2) + y * y + x * x);
            assert_eq!(v, (d2 as f64).sqrt());
        }
    }
}

#[test]
fn half_ties_and_point_validation() {
    let shape = Shape::new([1, 1, 3]).unwrap();
    let out = Shape::new([1, 1, 5]).unwrap();
    let options = Options {
        interpolation: Interpolation::Linear,
        exterior: Exterior::Constant,
        fill: 0.,
    };
    let mut dst = [9i16; 5];
    let src = [-1i16, 0, 1];
    resample_into(
        View::new(&src, shape).unwrap(),
        Mapping::Zoom { grid: false },
        options,
        ViewMut::new(&mut dst, out).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [-1, -1, 0, 1, 1]);
    let invalid = Mapping::Points(None, &[0.; 5], &[0., 0., 0., 0., f64::NAN]);
    assert!(resample_into(
        View::new(&src, shape).unwrap(),
        invalid,
        options,
        ViewMut::new(&mut dst, out).unwrap()
    )
    .is_err());
    assert_eq!(dst, [-1, -1, 0, 1, 1]);
}

#[test]
fn reordered_smoothing_preserves_intermediate_precision() {
    use chunkprocessing::{
        convolution::gaussian_lines_with_workspace_into, Boundary, Gaussian, GaussianNumerics,
    };
    let plan = Gaussian::with_options(
        [1., 0., 1.],
        Some([1, 0, 1]),
        GaussianNumerics::FOUR_SIGMA_F64,
    )
    .unwrap();
    let mut work = [-1f32; 4];
    let mut out = [-1f32; 9];
    let plan = plan.boundaries([Boundary::Periodic, Boundary::Mirror, Boundary::Reflect]);
    let axes = [2, 0, 1];
    let src = [0u16, 0, 0, 0, 1, 0, 0, 0, 0];
    assert_eq!(
        gaussian_lines_with_workspace_into(
            View::new(&src, Shape::new([3, 1, 3]).unwrap()).unwrap(),
            &plan,
            axes,
            &mut work[..2],
            ViewMut::new(&mut out, Shape::new([3, 1, 3]).unwrap()).unwrap()
        ),
        Err(ImageError::Workspace)
    );
    assert_eq!(out, [-1.; 9]);
    gaussian_lines_with_workspace_into(
        View::new(&src, Shape::new([3, 1, 3]).unwrap()).unwrap(),
        &plan,
        axes,
        &mut work,
        ViewMut::new(&mut out, Shape::new([3, 1, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    let tap = (-0.5f64).exp();
    let weights = [tap, 1., tap].map(|v| v / (1. + 2. * tap));
    for (i, &v) in out.iter().enumerate() {
        assert_eq!(
            v,
            (weights[i / 3] * f64::from(weights[i % 3] as f32)) as f32
        );
    }
    assert_eq!(work[3], -1.);
}

#[test]
fn single_partial_repeats_boundary_taps_and_respects_output_guards() {
    use chunkprocessing::derivatives::GaussianPartial;
    let plan = GaussianPartial::new([0., 0., 1.], [0, 0, 1])
        .unwrap()
        .with_radius([0, 0, 2])
        .boundary(chunkprocessing::Boundary::Reflect);
    let mut dst = [7_f64; 4];
    plan.convolve_with_workspace(
        View::new(&[-1., 1.], Shape::new([1, 1, 2]).unwrap()).unwrap(),
        &mut [],
        ViewMut::new(&mut dst[1..3], Shape::new([1, 1, 2]).unwrap()).unwrap(),
    )
    .unwrap();
    let tap = (-0.5f64).exp();
    let expected = 2. * tap / (1. + 2. * tap + 2. * (-2f64).exp());
    for x in &dst[1..3] {
        assert!((x - expected).abs() < 1e-14);
    }
    assert_eq!([dst[0], dst[3]], [7.; 2]);
}

#[test]
fn distant_nearest_preserves_repeated_tap_weights() {
    let f: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/exterior-weights.json"
    ))
    .unwrap();
    let dims: [u64; 3] = serde_json::from_value(f["shape"].clone()).unwrap();
    let shape = Shape::new(dims).unwrap();
    let mut image = vec![0u16; shape.elements().unwrap()];
    for (i, v) in f["edge_values"].as_array().unwrap().iter().enumerate() {
        image[(4 * 6 + 4 + i) * 9] = v.as_u64().unwrap() as u16;
    }
    let options = Options {
        interpolation: Interpolation::Linear,
        exterior: Exterior::Nearest,
        fill: 0.,
    };
    let mut out = [0u16];
    for c in f["coordinates"].as_array().unwrap() {
        let [z, y, x]: [f64; 3] = serde_json::from_value(c.clone()).unwrap();
        resample_into(
            View::new(&image, shape).unwrap(),
            Mapping::Points(Some(&[z]), &[y], &[x]),
            options,
            ViewMut::new(&mut out, Shape::new([1; 3]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(u64::from(out[0]), f["expected"].as_u64().unwrap());
    }
}

#[test]
fn spline_reconstructs_centers_and_midpoint() {
    use chunkprocessing::resampling::Spline;
    let shape = Shape::new([1, 1, 2]).unwrap();
    let output = Shape::new([1, 1, 3]).unwrap();
    for order in 2..=5 {
        let spline = Spline {
            rank: 2,
            order,
            exterior: Exterior::Constant,
            fill: 0.,
        };
        assert_eq!(spline.required_workspace(shape), Ok(2));
        let mut dst = [-7.; 3];
        let mut work = [-1.; 3];
        let mut run = |dst: &mut [f64], n| {
            spline.resample_with_workspace_into(
                View::new(&[1., 3.], shape).unwrap(),
                Mapping::Zoom { grid: false },
                &mut work[..n],
                ViewMut::new(dst, output).unwrap(),
            )
        };
        assert_eq!(run(&mut dst, 1), Err(ImageError::Workspace));
        assert_eq!(dst, [-7.; 3]);
        run(&mut dst, 3).unwrap();
        assert_eq!(work[2], -1.);
        for (v, want) in dst.into_iter().zip([1., 2., 3.]) {
            assert!((v - want).abs() < 1e-12);
        }
    }
}

#[test]
fn derivative_and_structured_votes() {
    use chunkprocessing::morphology::{Neighborhood, Operation};
    use chunkprocessing::{derivatives::GaussianPartial, Boundary};
    let params = GaussianPartial::new([0., 0., 1.], [0, 0, 2])
        .unwrap()
        .with_radius([0, 0, 1])
        .boundary(Boundary::Reflect);
    let mut dst = [0.; 3];
    params
        .convolve_with_workspace(
            View::new(&[0., 1., 0.], Shape::new([1, 1, 3]).unwrap()).unwrap(),
            &mut [0.; 3],
            ViewMut::new(&mut dst, Shape::new([1, 1, 3]).unwrap()).unwrap(),
        )
        .unwrap();
    assert!((dst[1] + 1. / (1. + 2. * (-0.5f64).exp())).abs() < 1e-12);
    let filter = Neighborhood {
        offsets: &[[0, 0, -1], [0, 0, 0], [0, 0, 1]],
        boundary: Boundary::Reflect,
    };
    let mut tmp = [0u8; 3];
    filter
        .structured_with_workspace(
            View::new(&[0, 1, 2], Shape::new([1, 1, 3]).unwrap()).unwrap(),
            Operation::Minimum,
            &[0., 4., 0.],
            &mut [],
            ViewMut::new(&mut tmp, Shape::new([1, 1, 3]).unwrap()).unwrap(),
        )
        .unwrap();
    assert_eq!(tmp, [252, 253, 254]);
}

#[test]
fn widened_integer_morphology_saturates_only_after_all_passes() {
    use chunkprocessing::{
        morphology::{Neighborhood, Operation::*},
        Boundary,
    };
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/wide-morphology.json")).unwrap();
    let offsets = [[0, 0, -1], [0, 0, 0], [0, 0, 1]];
    let shape = [1, 1, 3];
    let opening = [
        (Minimum, "erosion"),
        (Opening, "opening"),
        (WhiteTophat, "white_tophat"),
    ];
    let closing = [
        (Dilation, "dilation"),
        (Closing, "closing"),
        (BlackTophat, "black_tophat"),
    ];
    macro_rules! example {
        ($i:expr, $t:ty, $cases:expr) => {{
            let c = &fixture[$i];
            let src: [$t; 3] = serde_json::from_value(c["samples"].clone()).unwrap();
            let heights: [i64; 3] = serde_json::from_value(c["heights"].clone()).unwrap();
            for (operation, name) in $cases {
                let filter = Neighborhood {
                    offsets: &offsets,
                    boundary: Boundary::Reflect,
                };
                let mut work = [-11i64; 4];
                let mut dst = [17; 3];
                let want: [$t; 3] = serde_json::from_value(c[name].clone()).unwrap();
                let n = filter
                    .structured_workspace_len(
                        operation,
                        Shape::new(shape.map(|n| n as u64)).unwrap(),
                    )
                    .unwrap();
                if n > 0 {
                    assert_eq!(
                        filter.structured_wide_with_workspace(
                            View::new(&src, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap(),
                            operation,
                            &heights,
                            &mut work[..n - 1],
                            ViewMut::new(&mut dst, Shape::new(shape.map(|n| n as u64)).unwrap())
                                .unwrap()
                        ),
                        Err(ImageError::Workspace)
                    );
                }
                let invalid = [0, i64::MIN, 0];
                assert_eq!(
                    filter.structured_wide_with_workspace(
                        View::new(&src, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap(),
                        operation,
                        &invalid,
                        &mut work,
                        ViewMut::new(&mut dst, Shape::new(shape.map(|n| n as u64)).unwrap())
                            .unwrap()
                    ),
                    Err(ImageError::Kernel)
                );
                assert_eq!(dst, [17; 3]);
                filter
                    .structured_wide_with_workspace(
                        View::new(&src, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap(),
                        operation,
                        &heights,
                        &mut work,
                        ViewMut::new(&mut dst, Shape::new(shape.map(|n| n as u64)).unwrap())
                            .unwrap(),
                    )
                    .unwrap();
                assert_eq!(dst, want);
                assert_eq!(work[n], -11);
            }
        }};
    }
    example!(0, u32, opening);
    example!(1, u8, opening);
    example!(2, i8, closing);
}

#[test]
fn edt_uses_logical_axes_and_leaves_pool_tails_untouched() {
    let mask = [0u8, 1, 1, 1, 1, 1, 0];
    let mut dst = [-1.; 7];
    let mut work = [[-1.; 3]; 4];
    let (a, b) = (2f64.sqrt(), 5f64.sqrt());
    for (dims, expected) in [
        ([1, 2, 3], [0., 1., 2., 1., a, b]),
        ([1, 3, 2], [0., 1., 1., a, 2., b]),
    ] {
        edt_with_workspace_into(
            View::new(&mask, Shape::new(dims).unwrap()).unwrap(),
            &mut work,
            ViewMut::new(&mut dst, Shape::new(dims).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(dst[..6], expected);
        assert_eq!(dst[6], -1.);
        assert_eq!(work[3], [-1.; 3]);
    }
}

#[test]
fn edt_checks_both_views_and_scratch_before_mutation() {
    let dims = Shape::new([1, 2, 3]).unwrap();
    let mask = [0u8; 7];
    let src = View::new(&mask, dims).unwrap();
    let mut dst = [-1.; 7];
    let mut work = [[-1.; 3]; 3];
    assert_eq!(
        edt_with_workspace_into(
            src,
            &mut work,
            ViewMut::new(&mut dst, Shape::new([1, 3, 2]).unwrap()).unwrap()
        ),
        Err(ImageError::Layout)
    );
    assert_eq!(
        edt_with_workspace_into(
            src.at([1, 0, 0]).unwrap(),
            &mut work,
            ViewMut::new(&mut dst, dims).unwrap()
        ),
        Err(ImageError::Bounds)
    );
    assert_eq!(
        edt_with_workspace_into(
            src,
            &mut work,
            ViewMut::new(&mut dst, dims).unwrap().at([0, 1, 0]).unwrap()
        ),
        Err(ImageError::Bounds)
    );
    assert_eq!(
        edt_with_workspace_into(
            View::strided(&mask, dims, [7, 4, 1]).unwrap(),
            &mut work,
            ViewMut::new(&mut dst, dims).unwrap()
        ),
        Err(ImageError::Layout)
    );
    assert_eq!(
        edt_with_workspace_into(
            src,
            &mut work,
            ViewMut::strided(&mut dst, dims, [7, 4, 1]).unwrap()
        ),
        Err(ImageError::Layout)
    );
    assert_eq!(
        edt_with_workspace_into(src, &mut work[..2], ViewMut::new(&mut dst, dims).unwrap()),
        Err(ImageError::Workspace)
    );
    assert_eq!(dst, [-1.; 7]);
    assert_eq!(work, [[-1.; 3]; 3]);
}

#[test]
fn boxes_borrow_the_active_label_view_only() {
    let labels = View::new(&[1, 0, 0, 0, 1, 0, 1], Shape::new([2, 3]).unwrap()).unwrap();
    let (mut lo, mut hi, mut present) = ([[9; 2]], [[9; 2]], [9]);
    assert_eq!(
        bounding_boxes_into(labels.at([0, 1]).unwrap(), &mut lo, &mut hi, &mut present),
        Err(ImageError::Bounds)
    );
    assert_eq!((lo, hi, present), ([[9; 2]], [[9; 2]], [9]));
    bounding_boxes_into(labels, &mut lo, &mut hi, &mut present).unwrap();
    assert_eq!((lo, hi, present), ([[0, 0]], [[2, 2]], [1]));
}

#[test]
fn dense_layout_checks_precede_scratch_and_destination_writes() {
    use chunkprocessing::{
        derivatives::sobel_magnitude_into, morphology::connected_components_windowed_into,
    };
    let dims = Shape::new([1, 2, 3]).unwrap();
    let wrong = [1, 3, 2];
    let mask = [0u8, 1, 1, 0, 1, 1, 1];
    let window = Window::whole(&mask[..6], dims).unwrap();
    let mut dst = [99; 7];
    let mut parents = [99; 5];
    assert_eq!(
        connected_components_windowed_into(
            window,
            &mut parents,
            ViewMut::new(&mut dst, Shape::new(wrong).unwrap()).unwrap()
        ),
        Err(ImageError::Layout)
    );
    assert_eq!(
        connected_components_windowed_into(
            window,
            &mut parents,
            ViewMut::new(&mut dst, dims).unwrap().at([1, 0, 0]).unwrap()
        ),
        Err(ImageError::Bounds)
    );
    assert_eq!(
        connected_components_windowed_into(
            window,
            &mut parents,
            ViewMut::strided(&mut dst, dims, [7, 4, 1]).unwrap()
        ),
        Err(ImageError::Layout)
    );
    assert_eq!(parents, [99; 5]);
    assert_eq!(dst, [99; 7]);
    assert_eq!(
        connected_components_windowed_into(
            window,
            &mut parents,
            ViewMut::new(&mut dst, dims).unwrap()
        ),
        Ok(1)
    );
    assert_eq!(dst, [0, 1, 1, 0, 1, 1, 99]);
    assert_eq!(parents[4], 99);

    let mut out = [-1f32; 7];
    let src = View::new(&[0f32; 7], dims).unwrap();
    assert_eq!(
        sobel_magnitude_into(
            src,
            2,
            ViewMut::new(&mut out, Shape::new(wrong).unwrap()).unwrap()
        ),
        Err(ImageError::Layout)
    );
    assert_eq!(
        sobel_magnitude_into(
            src.at([1, 0, 0]).unwrap(),
            2,
            ViewMut::new(&mut out, dims).unwrap()
        ),
        Err(ImageError::Bounds)
    );
    assert_eq!(out, [-1.; 7]);
    sobel_magnitude_into(src, 2, ViewMut::new(&mut out, dims).unwrap()).unwrap();
    assert_eq!(out, [0., 0., 0., 0., 0., 0., -1.]);
}

#[test]
fn bounding_boxes_follow_image_axes_including_singletons() {
    fn check<const D: usize>(dims: [u64; D], expected_lo: [usize; D], expected_hi: [usize; D]) {
        let data = [0i32, -1, 3, 0, 0, 1, 0, 1];
        let labels = View::new(&data, Shape::new(dims).unwrap()).unwrap();
        let mut lo = [[99; D]; 2];
        let mut hi = [[99; D]; 2];
        let mut present = [99; 2];
        assert_eq!(
            bounding_boxes_into(labels, &mut lo, &mut hi[..1], &mut present),
            Err(ImageError::Buffer)
        );
        assert_eq!((lo, hi, present), ([[99; D]; 2], [[99; D]; 2], [99; 2]));
        bounding_boxes_into(labels, &mut lo, &mut hi, &mut present).unwrap();
        assert_eq!(lo, [expected_lo, [0; D]]);
        assert_eq!(hi, [expected_hi, [0; D]]);
        assert_eq!(present, [1, 0]);
        bounding_boxes_into(labels, &mut [], &mut [], &mut []).unwrap();
    }
    check([8], [5], [8]);
    check([2, 4], [1, 1], [2, 4]);
    check([1, 2, 4], [0, 1, 1], [1, 2, 4]);
    check([2, 2, 1, 2], [1, 0, 0, 1], [2, 2, 1, 2]);
}
