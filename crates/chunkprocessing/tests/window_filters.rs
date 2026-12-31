use chunkprocessing::*;
use serde_json::{from_str, from_value, Value};

#[test]
fn wide_rows_cross_grid_boundaries_without_touching_padding() {
    let s = Shape::new([3, 2, 131]).unwrap();
    let domain = s;
    let input: Vec<u16> = (0..domain.elements().unwrap())
        .map(|i| (i * 379) as u16)
        .collect();
    let mut views = Vec::new();
    for z in 0..3 {
        for y in 0..2 {
            for x in (0..131).step_by(35) {
                let i = ((z * 2 + y) * 131 + x) as usize;
                views.push(
                    View::new(&input[i..], Shape::new([1, 1, 35.min(131 - x)]).unwrap())
                        .unwrap()
                        .at([z, y, x])
                        .unwrap(),
                );
            }
        }
    }
    let grid = Window::grid(domain, Shape::new([1, 1, 35]).unwrap(), &views).unwrap();
    let dense = Window::whole(&input, s).unwrap();
    for (mode, edge) in [
        (GaussianNumerics::COMPACT_F32, Boundary::default()),
        (GaussianNumerics::FOUR_SIGMA_F64, Boundary::Reflect),
    ] {
        let plan = Gaussian::with_options([1.2, 0.6, 1.5], Some([2, 3, 4]), mode)
            .unwrap()
            .boundary(edge);
        let mut work = vec![0; plan.required_workspace(domain).unwrap()];
        let mut expected = vec![0; input.len()];
        plan.convolve_windowed::<u16>(dense, &mut work, ViewMut::new(&mut expected, s).unwrap())
            .unwrap();
        let mut out = [99; 264];
        let row = ViewMut::new(&mut out, Shape::new([1, 1, 131]).unwrap()).unwrap();
        assert!(plan.convolve_windowed::<u16>(grid, &mut work, row).is_err());
        assert_eq!(out, [99; 264]);
        let target = ViewMut::strided(&mut out, Shape::new([1, 2, 131]).unwrap(), [264, 132, 1])
            .unwrap()
            .at([1, 0, 0])
            .unwrap();
        plan.convolve_windowed::<u16>(grid, &mut work, target)
            .unwrap();
        assert_eq!(&out[..131], &expected[262..393]);
        assert_eq!(&out[132..263], &expected[393..524]);
        assert_eq!([out[131], out[263]], [99; 2]);
    }
    let mut a = vec![0; input.len()];
    let mut b = vec![0; input.len()];
    maximum_windowed_into(dense, [true; 3], ViewMut::new(&mut a, s).unwrap()).unwrap();
    maximum_windowed_into(grid, [true; 3], ViewMut::new(&mut b, s).unwrap()).unwrap();
    assert_eq!(a, b);
}

#[test]
fn convolution_respects_mixed_pitches_and_kernel_origin() {
    let domain = Shape::new([2, 2, 2]).unwrap();
    let a = [1f32, 2., 3., 4.];
    let b = [5., 6., -100., 7., 8.];
    let views = [
        View::new(&a, Shape::new([1, 2, 2]).unwrap()).unwrap(),
        View::strided(&b, Shape::new([1, 2, 2]).unwrap(), [5, 3, 1])
            .unwrap()
            .at([1, 0, 0])
            .unwrap(),
    ];
    let src = Window::slabs(domain, 0, &views).unwrap();
    for kernel in [
        View::new(&[1., 2., 3.], Shape::new([3, 1, 1]).unwrap()).unwrap(),
        View::strided(
            &[1., f32::NAN, 2., f32::NAN, 3.],
            Shape::new([3, 1, 1]).unwrap(),
            [2, 1, 1],
        )
        .unwrap(),
    ] {
        let mut out = [-1.; 9];
        convolve_windowed_into(
            src,
            kernel.at([12, 6, 9]).unwrap(),
            ViewMut::new(&mut out, Shape::new([2, 2, 2]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [7., 10., 13., 16., 13., 18., 23., 28., -1.]);
    }
}

#[test]
fn asymmetric_kernel_reads_across_faces_edges_and_corners() {
    let cases: Vec<Value> =
        from_str(include_str!("../../../tests/fixtures/convolution-3d.json")).unwrap();
    let c = cases.iter().find(|c| c["id"] == "asymmetric").unwrap();
    let data: Vec<f32> = from_value(c["input"].clone()).unwrap();
    let expected: Vec<f32> = from_value(c["convolution"].clone()).unwrap();
    let taps: Vec<f32> = from_value(c["weights"].clone()).unwrap();
    let shape = Shape::new([3, 2, 4]).unwrap();
    let kernel = View::new(&taps, Shape::new([3; 3]).unwrap()).unwrap();
    let cells: Vec<_> = data.iter().map(|&x| Box::new([x])).collect();
    let views: Vec<_> = cells
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let j = i as u64;
            View::new(b.as_slice(), Shape::new([1; 3]).unwrap())
                .unwrap()
                .at([j / 8, (j / 4) % 2, j % 4])
                .unwrap()
        })
        .collect();
    let slabs = [
        View::new(&data[..8], Shape::new([1, 2, 4]).unwrap()).unwrap(),
        View::new(&data[8..], Shape::new([2, 2, 4]).unwrap())
            .unwrap()
            .at([1, 0, 0])
            .unwrap(),
    ];
    for win in [
        Window::whole(&data, Shape::new([3, 2, 4]).unwrap()).unwrap(),
        Window::slabs(shape, 0, &slabs).unwrap(),
        Window::grid(shape, Shape::new([1; 3]).unwrap(), &views).unwrap(),
    ] {
        let mut out = [-77.; 26];
        convolve_windowed_into(
            win,
            kernel,
            ViewMut::new(&mut out[1..], Shape::new([3, 2, 4]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(&out[1..25], expected);
        assert_eq!([out[0], out[25]], [-77.; 2]);
        correlate_windowed_into(win, kernel, ViewMut::new(&mut out[1..], shape).unwrap()).unwrap();
        assert_eq!(
            &out[1..25],
            from_value::<Vec<f32>>(c["expected"].clone()).unwrap()
        );
        let mut tile = [-77.; 8];
        convolve_windowed_into(
            win,
            kernel,
            ViewMut::strided(&mut tile, Shape::new([2, 1, 2]).unwrap(), [4, 2, 1])
                .unwrap()
                .at([1, 1, 1])
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            tile,
            [
                expected[13],
                expected[14],
                -77.,
                -77.,
                expected[21],
                expected[22],
                -77.,
                -77.
            ]
        );
    }
}

#[test]
fn wide_kernel_requires_real_neighbors_and_checked_weights() {
    let data = [1., 2., 3., 4., 5.];
    let views: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, x)| {
            View::new(std::slice::from_ref(x), Shape::new([1; 3]).unwrap())
                .unwrap()
                .at([i as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let shape = Shape::new([5, 1, 1]).unwrap();
    let k = View::new(&[1., 2., 3., 4., 5.], Shape::new([5, 1, 1]).unwrap()).unwrap();
    let mut dst = [77.];
    let input = Window::slabs(shape, 0, &views).unwrap();
    let call = |win, kernel, d: &mut [f32]| {
        convolve_windowed_into(
            win,
            kernel,
            ViewMut::new(d, Shape::new([1; 3]).unwrap())
                .unwrap()
                .at([2, 0, 0])
                .unwrap(),
        )
    };
    assert!(call(Window::slabs(shape, 0, &views[1..]).unwrap(), k, &mut dst).is_err());
    assert!(call(
        input,
        View::new(&[1., 2.], Shape::new([1, 1, 2]).unwrap()).unwrap(),
        &mut dst
    )
    .is_err());
    assert!(call(
        input,
        View::new(&[f32::NAN], Shape::new([1; 3]).unwrap()).unwrap(),
        &mut dst
    )
    .is_err());
    assert_eq!(dst, [77.]);
    call(input, k, &mut dst).unwrap();
    assert_eq!(dst, [35.]);
    let mut out = [0.; 5];
    convolve_windowed_into(
        input,
        k,
        ViewMut::new(&mut out, Shape::new([5, 1, 1]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(out, [10., 20., 35., 44., 46.]);
    let mut single = [0.];
    convolve_windowed_into(
        Window::whole(&[4f32], Shape::new([1; 3]).unwrap()).unwrap(),
        k,
        ViewMut::new(&mut single, Shape::new([1; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(single, [12.]);
}

#[test]
fn reflected_gaussian_preserves_per_pass_integer_truncation() {
    let cases: Vec<Value> = from_str(include_str!(
        "../../../tests/fixtures/gaussian-singletons.json"
    ))
    .unwrap();
    for c in cases {
        let sigma = c["sigma"].as_f64().unwrap();
        let plan = Gaussian::with_options([sigma; 3], None, GaussianNumerics::FOUR_SIGMA_F64)
            .unwrap()
            .boundary(Boundary::Reflect);
        let got = [1, 7, 255, 65535].map(|v| {
            let mut out = [0];
            plan.convolve_windowed::<u16>(
                Window::whole(&[v], Shape::new([1; 3]).unwrap()).unwrap(),
                &mut [0; 2],
                ViewMut::new(&mut out, Shape::new([1; 3]).unwrap()).unwrap(),
            )
            .unwrap();
            out[0]
        });
        assert_eq!(
            got,
            from_value::<[u16; 4]>(c.get("fused").unwrap_or(&c["expected"]).clone()).unwrap(),
            "sigma={sigma}"
        );
    }
}

#[test]
fn gaussian_profiles_match_fixtures_and_partitioned_outputs() {
    let cases: Vec<Value> =
        from_str(include_str!("../../../tests/fixtures/gaussian-3d.json")).unwrap();
    for c in cases {
        let sigma: [f64; 3] = from_value(c["sigma_zyx"].clone()).unwrap();
        let radius = from_value(c["radius_zyx"].clone()).unwrap();
        for (mode, edge, key) in [
            (
                GaussianNumerics::COMPACT_F32,
                Boundary::default(),
                "stackprocessing",
            ),
            (GaussianNumerics::FOUR_SIGMA_F64, Boundary::Reflect, "qim3d"),
        ] {
            let plan = Gaussian::with_options(sigma, radius, mode)
                .unwrap()
                .boundary(edge);
            let shape = Shape::new([3, 2, 4]).unwrap();
            let len = plan.required_workspace(shape).unwrap();
            assert_eq!(len, if key == "qim3d" { 16 } else { 32 });
            if c["dtype"] == "uint16" {
                let input: Vec<u16> = from_value(c["input"].clone()).unwrap();
                let expected: Vec<u16> = from_value(c[key].clone()).unwrap();
                let mut dst = [0; 24];
                let mut work = vec![99; len + 1];
                plan.convolve_windowed::<u16>(
                    Window::whole(&input, Shape::new([3, 2, 4]).unwrap()).unwrap(),
                    &mut work,
                    ViewMut::new(&mut dst, Shape::new([3, 2, 4]).unwrap()).unwrap(),
                )
                .unwrap();
                assert_eq!(dst.as_slice(), expected, "{key}");
                assert_eq!(work[len], 99);
            } else {
                let input: Vec<f32> = from_value(c["input"].clone()).unwrap();
                let expected: Vec<f32> = from_value(c[key].clone()).unwrap();
                let views: Vec<_> = input
                    .chunks(8)
                    .enumerate()
                    .map(|(z, b)| {
                        View::new(b, Shape::new([1, 2, 4]).unwrap())
                            .unwrap()
                            .at([z as u64, 0, 0])
                            .unwrap()
                    })
                    .collect();
                let win = Window::slabs(shape, 0, &views).unwrap();
                let mut work = vec![0.; len];
                for batch in [1, 2, 3] {
                    let mut dst = [-99.; 24];
                    for (i, b) in dst.chunks_mut(batch * 8).enumerate() {
                        let n = b.len() as u64 / 8;
                        let out = ViewMut::new(b, Shape::new([n, 2, 4]).unwrap())
                            .unwrap()
                            .at([(i * batch) as u64, 0, 0])
                            .unwrap();
                        plan.convolve_windowed::<f32>(win, &mut work, out).unwrap();
                    }
                    for (&got, &want) in dst.iter().zip(&expected) {
                        assert!(
                            (got - want).abs() <= 1e-6 + 1e-6 * want.abs(),
                            "{key}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn gaussian_workspace_is_bounded_and_reused_over_long_streams() {
    let shape = Shape::new([17, 1, 1]).unwrap();
    let large = Shape::new([u64::MAX, 1, 1]).unwrap();
    let values: Vec<_> = (0..17).map(|i| (i * i) as f32).collect();
    let k = [0.27406862f32, 0.45186275, 0.27406862];
    for (mode, edge) in [
        (GaussianNumerics::COMPACT_F32, Boundary::default()),
        (GaussianNumerics::FOUR_SIGMA_F64, Boundary::Reflect),
    ] {
        let plan = Gaussian::with_options([1.; 3], Some([1, 0, 0]), mode)
            .unwrap()
            .boundary(edge);
        let n = plan.required_workspace(shape).unwrap();
        assert_eq!(n, plan.required_workspace(large).unwrap());
        assert_eq!(
            n,
            if mode == GaussianNumerics::COMPACT_F32 {
                4
            } else {
                2
            }
        );
        let mut work = vec![-1.; n];
        let mut dst = [-77.; 17];
        let src = Window::whole(&values, Shape::new([17, 1, 1]).unwrap()).unwrap();
        assert!(plan
            .convolve_windowed::<f32>(
                src,
                &mut work[..n - 1],
                ViewMut::new(&mut dst, Shape::new([17, 1, 1]).unwrap()).unwrap()
            )
            .is_err());
        assert!(plan
            .convolve_windowed::<f32>(
                Window::singleton(
                    shape,
                    View::new(&values, Shape::new([16, 1, 1]).unwrap()).unwrap()
                )
                .unwrap(),
                &mut work,
                ViewMut::new(&mut dst, Shape::new([17, 1, 1]).unwrap()).unwrap()
            )
            .is_err());
        assert_eq!(dst, [-77.; 17]);
        assert_eq!(work, vec![-1.; n]);
        plan.convolve_windowed::<f32>(
            src,
            &mut work,
            ViewMut::new(&mut dst, Shape::new([17, 1, 1]).unwrap()).unwrap(),
        )
        .unwrap();
        for i in 0usize..17 {
            let next = if i < 16 {
                values[i + 1]
            } else if mode == GaussianNumerics::COMPACT_F32 {
                0.
            } else {
                values[i]
            };
            let expected = values[i.saturating_sub(1)] * k[0] + values[i] * k[1] + next * k[2];
            assert!((dst[i] - expected).abs() <= 1e-6 + expected * 1e-6);
        }
    }
    for mode in [
        GaussianNumerics::COMPACT_F32,
        GaussianNumerics::FOUR_SIGMA_F64,
    ] {
        assert!(Gaussian::with_options([0.; 3], None, mode)
            .unwrap()
            .is_identity());
        for sigma in [-1., f64::NAN, f64::INFINITY] {
            assert!(Gaussian::with_options([sigma; 3], None, mode).is_err());
        }
    }
    assert!(Gaussian::with_options(
        [1.; 3],
        Some([usize::MAX; 3]),
        GaussianNumerics::FOUR_SIGMA_F64
    )
    .is_err());
}
