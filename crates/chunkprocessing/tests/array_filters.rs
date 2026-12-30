use chunkprocessing::{
    convolution::gaussian_propagate_with_workspace_into,
    derivatives::*,
    morphology::{Neighborhood, Operation, Propagate},
    types::Boundary,
    Gaussian, GaussianNumerics, Shape, View, ViewMut,
};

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
        offsets: &offsets,
        boundary: Boundary::Reflect,
    };
    let mut dst = [99; 8];
    assert_eq!(
        plan.required_workspace(Operation::Median, Shape::new([2; 3]).unwrap())
            .unwrap(),
        8
    );
    assert!(plan
        .apply_with_workspace(
            View::new(&data("cube"), Shape::new([2; 3]).unwrap()).unwrap(),
            Operation::Median,
            &mut [0; 7],
            ViewMut::new(&mut dst, Shape::new([2; 3]).unwrap()).unwrap()
        )
        .is_err());
    assert_eq!(dst, [99; 8]);
    plan.apply_with_workspace(
        View::new(&data("cube"), Shape::new([2; 3]).unwrap()).unwrap(),
        Operation::Median,
        &mut [0; 8],
        ViewMut::new(&mut dst, Shape::new([2; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(dst.as_slice(), data("median2"));
    for rank in [2, 3] {
        let mut out = [0f32; 3];
        sobel_magnitude_into(
            View::new(&[0f32, 1., 2.], Shape::new([1, 1, 3]).unwrap()).unwrap(),
            rank,
            ViewMut::new(&mut out, Shape::new([1, 1, 3]).unwrap()).unwrap(),
        )
        .unwrap();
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
        (Boundary::Reflect, 2),
        (Boundary::Mirror, 7),
        (Boundary::Periodic, 9),
        (Boundary::Constant(5), 5),
        (Boundary::Nearest, 2),
    ] {
        let plan = Neighborhood {
            offsets: &[[0, 0, -1]],
            boundary: mode,
        };
        plan.apply_with_workspace(
            View::new(&[2, 7, 9], Shape::new([1, 1, 3]).unwrap()).unwrap(),
            Operation::Maximum,
            &mut [],
            ViewMut::new(&mut out, Shape::new([1, 1, 3]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [expected, 2, 7]);
        assert!(plan
            .required_workspace(
                Operation::Maximum,
                Shape::new([usize::MAX, 2, 1].map(|n| n as u64)).unwrap()
            )
            .is_err());
    }
    let g =
        Gaussian::with_options([1.; 3], Some([1; 3]), GaussianNumerics::FOUR_SIGMA_F64).unwrap();
    let mut dst = [77.; 3];
    assert!(g
        .boundary(Boundary::Periodic)
        .convolve_with_workspace(
            View::new(&[1.; 3], Shape::new([1, 1, 3]).unwrap()).unwrap(),
            &mut [0.; 5],
            ViewMut::new(&mut dst, Shape::new([1, 1, 3]).unwrap()).unwrap()
        )
        .is_err());
    assert_eq!(dst, [77.; 3]);
    Gaussian::with_options([1.; 3], Some([1; 3]), GaussianNumerics::default())
        .unwrap()
        .boundary(Boundary::Constant(1.))
        .convolve_with_workspace(
            View::new(&[1.; 3], Shape::new([1, 1, 3]).unwrap()).unwrap(),
            &mut [0.; 6],
            ViewMut::new(&mut dst, Shape::new([1, 1, 3]).unwrap()).unwrap(),
        )
        .unwrap();
    assert_eq!(dst, [1.; 3]);
}

#[test]
fn shared_centered_ramp_and_promoted_sobel() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/array-analysis.json")).unwrap();
    let mut x = [0f64; 5];
    let plan = Operator::new(Kind::Gradient, Method::Centered, 0., 0.)
        .unwrap()
        .boundary(Boundary::Nearest);
    let mut work = vec![
        0.;
        plan.required_workspace(Shape::new([1, 1, 5]).unwrap())
            .unwrap()
    ];
    plan.apply_with_workspace(
        View::new(&[0., 1., 2., 3., 4.], Shape::new([1, 1, 5]).unwrap()).unwrap(),
        &mut work,
        &mut [&mut [0.; 5], &mut [0.; 5], &mut x],
    )
    .unwrap();
    for (i, &v) in x.iter().enumerate() {
        assert_eq!(Some(v), fixture["dx"][i].as_f64());
    }
    let mut bits = [0u16; 3];
    sobel_magnitude_into(
        View::new(&[0u8, 3, 6], Shape::new([1, 1, 3]).unwrap()).unwrap(),
        2,
        ViewMut::new(&mut bits, Shape::new([1, 1, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(bits, [0x4a00, 0x4800, 0x4a00]);
}

#[test]
fn fourth_order_extends_before_smoothing() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/array-analysis.json")).unwrap();
    let plan = Operator::new(Kind::Gradient, Method::Centered4, 1., 0.)
        .unwrap()
        .boundary(Boundary::Nearest);
    assert!(Operator::new(Kind::Hessian, Method::Centered4, 1., 0.).is_err());
    assert!(plan
        .required_workspace(Shape::new([1, 1, usize::MAX].map(|n| n as u64)).unwrap())
        .is_err());
    for shape in [[5, 1, 1], [1, 5, 1], [1, 1, 5]] {
        let [_, h, w] = shape;
        let n = 7 * h * w + 12 * (h + w);
        assert_eq!(
            plan.required_workspace(Shape::new(shape.map(|n| n as u64)).unwrap())
                .unwrap(),
            n
        );
        let mut work = vec![42.; n + 1];
        let mut out = [[99.; 5]; 3];
        let a = [0., 1., 2., 3., 4.];
        assert!(plan
            .apply_with_workspace(
                View::new(&a, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap(),
                &mut work[..n - 1],
                &mut out.each_mut().map(|x| x.as_mut_slice())
            )
            .is_err());
        assert_eq!(out, [[99.; 5]; 3]);
        plan.apply_with_workspace(
            View::new(&a, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap(),
            &mut work,
            &mut out.each_mut().map(|x| x.as_mut_slice()),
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

#[test]
fn float64_propagation_is_independent_of_plane_scratch() {
    use Boundary::*;
    for width in [1, 7, 64, 65, 73, 128, 137] {
        let shape = [5, 6, width];
        let n = shape.iter().product();
        let mut src = vec![0.1; n];
        let mut out = vec![0f64; n];
        let mut line = vec![0.; n];
        let mut scratch = vec![456.; 12 * width + 1];
        for (i, v) in src.iter_mut().enumerate() {
            *v = match i % 173 {
                0..=17 => -0.,
                28 => f64::MAX,
                29 => -f64::MAX,
                46 => f64::NAN,
                69 => f64::INFINITY,
                72 => f64::NEG_INFINITY,
                _ => ((i % 103) as f64 - 51.) / 7.,
            };
        }
        for ordinary in [false, true] {
            if ordinary {
                for (i, v) in src.iter_mut().enumerate() {
                    *v = ((i * 197 % 103) as f64 - 51.) / 7.;
                }
            }
            for mode in [
                Reflect,
                Nearest,
                Mirror,
                Periodic,
                Constant(if ordinary { 7.25 } else { -0. }),
            ] {
                for sigma in [[0.8; 3], [0.001, 0.8, 0.001], [0., 0.8, 1.], [0.8, 0., 0.8]] {
                    let p = GaussianPartial::new(sigma, [0; 3])
                        .unwrap()
                        .with_radius([3, 4, 3]);
                    let p = if sigma[0] == 0. {
                        p.boundaries([Reflect, mode, Mirror])
                            .axis_order([1, 2, 0])
                            .unwrap()
                    } else {
                        p.boundary(mode)
                    };
                    gaussian_propagate_with_workspace_into(
                        View::new(&src, Shape::new(shape.map(|v| v as u64)).unwrap()).unwrap(),
                        &p,
                        &mut scratch[..width.max(6)],
                        ViewMut::new(&mut line, Shape::new(shape.map(|v| v as u64)).unwrap())
                            .unwrap(),
                    )
                    .unwrap();
                    gaussian_propagate_with_workspace_into(
                        View::new(&src, Shape::new(shape.map(|v| v as u64)).unwrap()).unwrap(),
                        &p,
                        &mut scratch,
                        ViewMut::new(&mut out, Shape::new(shape.map(|v| v as u64)).unwrap())
                            .unwrap(),
                    )
                    .unwrap();
                    for (&a, &b) in line.iter().zip(&out) {
                        assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
                    }
                }
            }
        }
        assert_eq!(*scratch.last().unwrap(), 456.);
        let p = GaussianPartial::new([0.8; 3], [0; 3])
            .unwrap()
            .boundary(Reflect);
        for constant in [0.1, -0., f64::MAX] {
            src.fill(constant);
            gaussian_propagate_with_workspace_into(
                View::new(&src, Shape::new(shape.map(|v| v as u64)).unwrap()).unwrap(),
                &p,
                &mut scratch,
                ViewMut::new(&mut out, Shape::new(shape.map(|v| v as u64)).unwrap()).unwrap(),
            )
            .unwrap();
            assert!(out.iter().all(|v| v.to_bits() == constant.to_bits()));
        }
    }
}

#[test]
fn sparse_ranks_against_sorted_votes() {
    // Fold each axis independently, including offsets spanning many periods.
    fn index(p: usize, delta: i32, len: usize, mode: Boundary) -> Option<usize> {
        let q = p as i64 + i64::from(delta);
        let n = len as i64;
        Some(match mode {
            Boundary::Constant(_) if !(0..n).contains(&q) => return None,
            Boundary::Constant(_) | Boundary::Nearest => q.clamp(0, n - 1),
            Boundary::Periodic => q.rem_euclid(n),
            Boundary::Mirror if n == 1 => 0,
            Boundary::Mirror => (q + n - 1).rem_euclid(2 * (n - 1)).abs_diff(n - 1) as i64,
            Boundary::Reflect => {
                let t = q.rem_euclid(2 * n);
                if t < n {
                    t
                } else {
                    2 * n - 1 - t
                }
            }
        } as usize)
    }
    let offsets = [
        [0, 0, -2],
        [0, 0, 1],
        [0, 0, 1],
        [1, -1, 0],
        [1, -1, 2],
        [-1, 2, -1],
        [0, 0, 0],
        [0, 0, 3],
        [i32::MIN, 0, i32::MAX],
        [0, i32::MAX, i32::MIN],
    ];
    let values = [0, u32::MAX, 1 << 24, (1 << 24) + 1, 17, u32::MAX - 5, 23];
    let special = [
        -0.0,
        0.0,
        f32::from_bits(0xffc00012),
        -1.,
        f32::INFINITY,
        f32::from_bits(0x7fc00013),
        1.,
    ];
    for shape @ [d, h, w] in [[1, 1, 1], [1, 3, 4], [2, 3, 129], [3, 2, 257]] {
        let n = d * h * w;
        let src: Vec<_> = values.into_iter().cycle().take(n).collect();
        let floats: Vec<_> = special.into_iter().cycle().take(n).collect();
        let prop: Vec<_> = floats.iter().copied().map(Propagate).collect();
        for mode in [
            Boundary::Nearest,
            Boundary::Constant(13.),
            Boundary::Reflect,
            Boundary::Mirror,
            Boundary::Periodic,
        ] {
            for votes in [&offsets[..7], &offsets[..8], &offsets[..]] {
                for operation in [Operation::Minimum, Operation::Maximum, Operation::Median] {
                    let plan = Neighborhood {
                        offsets: votes,
                        boundary: mode.map_constant(|_| 13u32),
                    };
                    let mut out = vec![0f64; n];
                    let mut rounded = vec![0f32; n];
                    let mut total = vec![0f32; n];
                    let mut propagated = vec![Propagate(0f32); n];
                    plan.rank_with_workspace(
                        View::new(&src, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap(),
                        operation,
                        &mut [0; 10],
                        ViewMut::new(&mut out, Shape::new(shape.map(|n| n as u64)).unwrap())
                            .unwrap(),
                    )
                    .unwrap();
                    plan.rank_with_workspace(
                        View::new(&src, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap(),
                        operation,
                        &mut [0; 10],
                        ViewMut::new(&mut rounded, Shape::new(shape.map(|n| n as u64)).unwrap())
                            .unwrap(),
                    )
                    .unwrap();
                    Neighborhood {
                        offsets: votes,
                        boundary: mode.map_constant(|_| -0f32),
                    }
                    .rank_with_workspace(
                        View::new(&floats, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap(),
                        operation,
                        &mut [0.; 10],
                        ViewMut::new(&mut total, Shape::new(shape.map(|n| n as u64)).unwrap())
                            .unwrap(),
                    )
                    .unwrap();
                    Neighborhood {
                        offsets: votes,
                        boundary: mode.map_constant(|_| Propagate(-0f32)),
                    }
                    .rank_with_workspace(
                        View::new(&prop, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap(),
                        operation,
                        &mut [Propagate(0.); 10],
                        ViewMut::new(
                            &mut propagated,
                            Shape::new(shape.map(|n| n as u64)).unwrap(),
                        )
                        .unwrap(),
                    )
                    .unwrap();
                    let rank = match operation {
                        Operation::Median => votes.len() / 2,
                        Operation::Minimum => 0,
                        _ => votes.len() - 1,
                    };
                    for i in 0..n {
                        let indices = votes.iter().map(|&[dz, dy, dx]| {
                            let z = index(i / w / h, dz, d, mode)?;
                            let y = index(i / w % h, dy, h, mode)?;
                            let x = index(i % w, dx, w, mode)?;
                            Some((z * h + y) * w + x)
                        });
                        let mut integers: Vec<_> =
                            indices.clone().map(|p| p.map_or(13, |j| src[j])).collect();
                        integers.sort_unstable();
                        assert_eq!(out[i], integers[rank] as f64);
                        assert_eq!(rounded[i], integers[rank] as f32);
                        let mut f: Vec<_> = indices.map(|p| p.map_or(-0., |j| floats[j])).collect();
                        let first_nan = f.iter().copied().find(|x| x.is_nan());
                        f.sort_by(f32::total_cmp);
                        assert_eq!(total[i].to_bits(), f[rank].to_bits());
                        assert_eq!(
                            propagated[i].0.to_bits(),
                            first_nan.unwrap_or(f[rank]).to_bits()
                        );
                    }
                }
            }
        }
    }
}
