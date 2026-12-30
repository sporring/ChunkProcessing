use chunkprocessing::{
    convolution::{Gaussian, GaussianNumerics, GaussianSupport, PassOrder, Precision, Rounding},
    Boundary, ImageError, Kernel, Shape, View, ViewMut, Window,
};

#[test]
fn default_and_independent_boundary() {
    let dims = Shape::new([1, 1, 3]).unwrap();
    let input = View::new(&[1f64; 3], dims).unwrap();
    let g = Gaussian::new([0., 0., 1.])
        .unwrap()
        .boundary(Boundary::Reflect);
    assert_eq!(g.radii(), [0, 0, 4]);
    let mut dst = [99.; 3];
    g.convolve_with_workspace(input, &mut [], ViewMut::new(&mut dst, dims).unwrap())
        .unwrap();
    assert!(dst.iter().all(|v| (*v - 1.).abs() < 1e-14));
    let g = Gaussian::new([0., 0., 1.]).unwrap();
    g.convolve_with_workspace(input, &mut [], ViewMut::new(&mut dst, dims).unwrap())
        .unwrap();
    let t = |x: i32| (-0.5 * (x * x) as f64).exp();
    let total: f64 = (-4..=4).map(t).sum();
    for (x, v) in dst.into_iter().enumerate() {
        let expected = (0..3).map(|i| t(i - x as i32)).sum::<f64>() / total;
        assert!((v - expected).abs() < 1e-14);
    }
    let g = Gaussian::new([0., 0., 1.]).unwrap();
    g.boundary(Boundary::Periodic)
        .convolve_with_workspace(input, &mut [], ViewMut::new(&mut dst, dims).unwrap())
        .unwrap();
    assert!(dst.iter().all(|v| (*v - 1.).abs() < 1e-14));
}

#[test]
fn gaussian_controls_are_independent_across_seams() {
    let dims = [3, 2, 4];
    let shape = Shape::new(dims).unwrap();
    let data: [u16; 24] = std::array::from_fn(|i| ((i * 179 + 17) % 479) as u16);
    let slices: Vec<_> = data
        .chunks(4)
        .enumerate()
        .map(|(i, a)| {
            View::new(a, Shape::new([1, 1, 4]).unwrap())
                .unwrap()
                .at([(i / 2) as u64, (i % 2) as u64, 0])
                .unwrap()
        })
        .collect();
    let src = Window::grid(shape, Shape::new([1, 1, 4]).unwrap(), &slices).unwrap();
    for order in [PassOrder::Xyz, PassOrder::Zyx] {
        for precision in [Precision::F32, Precision::F64] {
            for rounding in [Rounding::NearestEven, Rounding::Truncate] {
                for boundary in [Boundary::Reflect, Boundary::default()] {
                    let opts = GaussianNumerics {
                        order,
                        precision,
                        rounding,
                        support: GaussianSupport::Compact,
                    };
                    let g = Gaussian::with_options([1.; 3], None, opts)
                        .unwrap()
                        .boundary(boundary);
                    assert_eq!(g.radii(), [1; 3]);
                    let mut expected = data;
                    let a = (-0.5f64).exp();

                    for axis in if order == PassOrder::Xyz {
                        [2, 1, 0]
                    } else {
                        [0, 1, 2]
                    } {
                        let prev = expected;
                        for (i, d) in expected.iter_mut().enumerate() {
                            let stride = [8, 4, 1][axis];
                            let pos = (i / stride) % dims[axis] as usize;
                            // Radius one. Reflection clamps either endpoint. Normalize
                            // before summing so a symmetric slope cannot spuriously
                            // lose a unit on truncation through a final division.
                            let sample = |delta: isize| {
                                let p = pos as isize + delta;
                                let q = p.clamp(0, dims[axis] as isize - 1);
                                if p == q || boundary == Boundary::Reflect {
                                    f64::from(prev[i - pos * stride + q as usize * stride])
                                } else {
                                    0.
                                }
                            };
                            let [l, c, r] = [-1, 0, 1].map(sample);
                            let v = match precision {
                                Precision::F32 => {
                                    let w = a as f32;
                                    let norm = (w + 1.) + w;
                                    let left = l as f32 * (w / norm);
                                    let middle = (c as f32).mul_add(1. / norm, left);
                                    f64::from((r as f32).mul_add(w / norm, middle))
                                }
                                Precision::F64 => {
                                    let norm = (a + 1.) + a;
                                    (a / norm).mul_add(l + r, c * (1. / norm))
                                }
                            };
                            *d = match rounding {
                                Rounding::NearestEven => v.round_ties_even() as u16,
                                Rounding::Truncate => v as u16,
                            };
                        }
                    }
                    let n = g.required_workspace(shape).unwrap();
                    assert_eq!(n, if order == PassOrder::Xyz { 32 } else { 16 });
                    let mut dst = [99; 24];
                    let mut work = vec![0; n];
                    for z in 0..3 {
                        let out = ViewMut::new(&mut dst[z * 8..], Shape::new([1, 2, 4]).unwrap())
                            .unwrap()
                            .at([z as u64, 0, 0])
                            .unwrap();
                        g.convolve_windowed(src, &mut work, out).unwrap();
                    }
                    assert_eq!(dst, expected, "{opts:?}");
                }
            }
        }
    }
}

#[test]
fn fixed_and_separable_borrow_coefficients_and_check_before_mutation() {
    let shape = [1, 1, 3];
    let src = View::new(&[1u16, 3, 5], Shape::new(shape).unwrap()).unwrap();
    let mut out = [99; 3];
    let fixed =
        Kernel::new(View::new(&[1f32, 2., 3.], Shape::new(shape).unwrap()).unwrap()).unwrap();
    assert_eq!(fixed.required_workspace(src.shape()).unwrap(), 0);
    fixed
        .convolve_with_workspace(
            src,
            &mut [],
            ViewMut::new(&mut out, Shape::new(shape).unwrap()).unwrap(),
        )
        .unwrap();
    assert_eq!(out, [5, 14, 19]);
    let sep = Kernel::separable([&[0.5f32][..], &[2.], &[1.]]).unwrap();
    let n = sep.required_workspace(src.shape()).unwrap();
    assert_eq!(n, 6);
    let mut work = [77; 7];
    assert_eq!(
        sep.convolve_with_workspace(
            src,
            &mut work[..n - 1],
            ViewMut::new(&mut out, Shape::new(shape).unwrap()).unwrap()
        ),
        Err(ImageError::Workspace)
    );
    assert_eq!(out, [5, 14, 19]);
    sep.convolve_with_workspace(
        src,
        &mut work,
        ViewMut::new(&mut out, Shape::new(shape).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(out, [0, 4, 4]);
    assert_eq!(work[n], 77);
    for taps in [&[][..], &[1., 2.], &[f32::NAN]] {
        assert!(Kernel::separable([taps, &[1.], &[1.]]).is_err());
    }
    assert!(
        Kernel::new(View::new(&[f32::INFINITY], Shape::new([1; 3]).unwrap()).unwrap()).is_err()
    );
    assert!(Kernel::new(View::new(&[1f32; 2], Shape::new([1, 1, 2]).unwrap()).unwrap()).is_err());
    assert_eq!(
        sep.required_workspace(Shape::new([1, u64::MAX, 2]).unwrap()),
        Err(ImageError::Overflow)
    );
}

#[test]
fn asymmetric_factors_follow_xyz_on_independent_planes() {
    let shape = Shape::new([6, 2, 3]).unwrap();
    let data: Vec<Vec<f64>> = (0..6)
        .map(|z| (0..6).map(|i| (10 * z + i) as f64).collect())
        .collect();
    let views: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(z, p)| {
            View::new(p, Shape::new([1, 2, 3]).unwrap())
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let taps = [&[1f64, 2., -3.][..], &[-1., 2., 3.], &[2., 1., -1.]];
    let c = Kernel::separable(taps).unwrap();
    let mut work = vec![0.; c.required_workspace(shape).unwrap()];
    assert_eq!(work.len(), 24);
    let mut dst = [-99.; 36];
    let input = Window::slabs(shape, 0, &views[1..4]).unwrap();
    assert_eq!(
        c.convolve_windowed(
            input,
            &mut work,
            ViewMut::new(&mut dst, Shape::new([1, 2, 3]).unwrap())
                .unwrap()
                .at([1, 0, 0])
                .unwrap()
        ),
        Err(ImageError::Coverage)
    );
    assert_eq!(dst, [-99.; 36]);
    for (start, end) in [(0usize, 2usize), (2, 3), (3, 6)] {
        let input =
            Window::slabs(shape, 0, &views[start.saturating_sub(1)..(end + 1).min(6)]).unwrap();
        c.convolve_windowed(
            input,
            &mut work,
            ViewMut::new(
                &mut dst[start * 6..],
                Shape::new([(end - start) as u64, 2, 3]).unwrap(),
            )
            .unwrap()
            .at([start as u64, 0, 0])
            .unwrap(),
        )
        .unwrap();
    }
    for (i, v) in dst.into_iter().enumerate() {
        let mut sum = 0.;
        for (dz, &a) in taps[2].iter().rev().enumerate() {
            for (dy, &b) in taps[1].iter().rev().enumerate() {
                for (dx, &w) in taps[0].iter().rev().enumerate() {
                    let (z, y, x) = (i / 6 + dz, i / 3 % 2 + dy, i % 3 + dx);
                    if (1..=6).contains(&z) && (1..=2).contains(&y) && (1..=3).contains(&x) {
                        sum += data[z - 1][(y - 1) * 3 + x - 1] * a * b * w;
                    }
                }
            }
        }
        assert_eq!(v, sum);
    }
}

#[test]
fn wide_asymmetric_factors_match_axis_calls_for_every_type() {
    use chunkprocessing::{convolve_axis_into, Axis};
    let shape = Shape::new([2, 2, 67]).unwrap();
    macro_rules! compare {
        ($t:ty,$w:ty) => {{
            let data: [$t; 268] = std::array::from_fn(|i| (i * 101 % 127) as $t);
            let taps: [&[$w]; 3] = [
                &[0.125, 0.625, 0.25],
                &[-0.25, 1., 0.125],
                &[1., 0.5, 0.125, 0.25, -0.5],
            ];
            let mut prev = data;
            for (axis, k) in [Axis::X, Axis::Y, Axis::Z].into_iter().zip(taps) {
                let mut next = [0 as $t; 268];
                convolve_axis_into(
                    View::new(&prev, shape).unwrap(),
                    axis,
                    k,
                    ViewMut::new(&mut next, shape).unwrap(),
                )
                .unwrap();
                prev = next;
            }
            let mut out = [0 as $t; 268];
            let mut work = [0 as $t; 402];
            let c = Kernel::separable(taps).unwrap();
            c.convolve_with_workspace(
                View::new(&data, shape).unwrap(),
                &mut work,
                ViewMut::new(&mut out, shape).unwrap(),
            )
            .unwrap();
            assert_eq!(out, prev);
        }};
    }
    compare!(i8, f32);
    compare!(u8, f32);
    compare!(i16, f32);
    compare!(u16, f32);
    compare!(i32, f32);
    compare!(u32, f32);
    compare!(f32, f32);
    compare!(f64, f64);
}

#[test]
fn configured_gaussian_wide_reflections_and_partial_rows() {
    let shape = Shape::new([2, 1, 71]).unwrap();
    let data: [f64; 142] = std::array::from_fn(|i| (i % 37) as f64);
    let tiles: Vec<_> = (0..71)
        .step_by(9)
        .map(|x| {
            View::strided(
                &data[x..],
                Shape::new([2, 1, (71 - x).min(9) as u64]).unwrap(),
                [71, 9, 1],
            )
            .unwrap()
            .at([0, 0, x as u64])
            .unwrap()
        })
        .collect();
    let slab = Window::slabs(shape, 2, &tiles).unwrap();
    for precision in [Precision::F32, Precision::F64] {
        for boundary in [Boundary::default(), Boundary::Reflect] {
            let opts = GaussianNumerics {
                precision,
                rounding: Rounding::NearestEven,
                ..GaussianNumerics::FOUR_SIGMA_F64
            };
            for sigma in [[0., 0., 1.], [1., 0., 1.], [1., 1., 0.], [1.; 3]] {
                let plan = Gaussian::with_options(sigma, Some([6, 3, 4]), opts)
                    .unwrap()
                    .boundary(boundary);
                let mut work = vec![0.; plan.required_workspace(shape).unwrap()];
                let mut want = [0.; 142];
                plan.convolve_with_workspace(
                    View::new(&data, shape).unwrap(),
                    &mut work,
                    ViewMut::new(&mut want, shape).unwrap(),
                )
                .unwrap();
                let mut actual = [99.; 142];
                plan.convolve_windowed(slab, &mut work, ViewMut::new(&mut actual, shape).unwrap())
                    .unwrap();
                assert_eq!(actual.map(f64::to_bits), want.map(f64::to_bits));
            }
        }
    }
}
