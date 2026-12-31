use chunkprocessing::{linear_algebra::*, resampling::*, *};
#[test]
fn crop_resize_affine() {
    let a: Vec<_> = (0..27)
        .map(|i| (i % 3 + 10 * (i / 3 % 3) + 100 * (i / 9)) as f32)
        .collect();
    let src = Window::whole(&a, Shape::new([3; 3]).unwrap()).unwrap();
    let mut b = [0.; 3];
    crop_windowed_into(
        src,
        [1, 1, 0],
        ViewMut::new(&mut b, Shape::new([1, 1, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(b, [110., 111., 112.]);
    let map = [[1., 0., 0., 0.], [0., 1., 0., 0.5], [0., 0., 1., 0.5]];
    affine_windowed_into(
        src,
        map,
        -1.,
        ViewMut::new(&mut b, Shape::new([1, 1, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(b, [55., 56., -1.]);
    assert!(affine_windowed_into(
        src,
        [[0.; 4]; 3],
        0.,
        ViewMut::new(&mut b, Shape::new([1, 1, 3]).unwrap()).unwrap()
    )
    .is_err());
    let partial = Window::singleton(
        src.shape(),
        View::new(&a, Shape::new([1, 3, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        affine_windowed_into(
            partial,
            map,
            0.,
            ViewMut::new(&mut b, Shape::new([1, 1, 3]).unwrap()).unwrap()
        ),
        Err(ImageError::Coverage)
    );
    assert_eq!(b, [55., 56., -1.]);
    for (mode, mid) in [(Interpolation::Linear, 5.), (Interpolation::Nearest, 10.)] {
        resize_windowed_into(
            Window::whole(&[0., 10.], Shape::new([1, 1, 2]).unwrap()).unwrap(),
            Shape::new([1, 1, 3]).unwrap(),
            mode,
            ViewMut::new(&mut b, Shape::new([1, 1, 3]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(b, [0., mid, 10.]);
    }
}
#[test]
fn matrix_and_pca() {
    let (d, q) = SymmetricMatrix3 {
        xx: 1.,
        xy: 0.,
        xz: 0.,
        yy: 3.,
        yz: 0.,
        zz: 2.,
    }
    .eigen()
    .unwrap();
    assert_eq!(d, [3., 2., 1.]);
    assert_eq!(q[0][1].abs(), 1.);
    let (d, q) = SymmetricMatrix3 {
        xx: 2.,
        xy: 1.,
        xz: 0.,
        yy: 2.,
        yz: 0.,
        zz: 1.,
    }
    .eigen()
    .unwrap();
    for (i, v) in q.0.iter().enumerate() {
        let [x, y, z] = *v;
        assert!((d[i] - [3., 1., 1.][i]).abs() < 1e-10);
        assert!((2. * x + y - d[i] * x).abs() < 1e-10 && (2. * y + x - d[i] * y).abs() < 1e-10);
        assert!((x * x + y * y + z * z - 1.).abs() < 1e-10);
        for b in &q.0[..i] {
            assert!((b[0] * x + b[1] * y + b[2] * z).abs() < 1e-10)
        }
    }
    let mut p = Pca::new(3).unwrap();
    let mut m = [0.; 9];
    assert!(p.covariance_into(&mut m).is_err());
    p.update(&[&[0f32], &[0.], &[0.]]).unwrap();
    p.update(&[&[2f32], &[0.], &[0.]]).unwrap();
    p.covariance_into(&mut m).unwrap();
    assert_eq!(m, [1., 0., 0., 0., 0., 0., 0., 0., 0.]);
    let mut v = [0.; 3];
    p.solve_with_workspace_into(&mut [0.; 9], (&mut v, &mut m))
        .unwrap();
    assert_eq!(v, [1., 0., 0.]);
    let mut p = Pca::new(2).unwrap();
    p.update(&[&[0., 2.], &[0., 4.]]).unwrap();
    p.solve_with_workspace_into(&mut [0.; 4], (&mut v[..2], &mut m[..4]))
        .unwrap();
    assert!((v[0] - 5.).abs() < 1e-10 && v[1].abs() < 1e-10);
}
#[test]
fn tensor_uses_global_halo() {
    let a: Vec<_> = (0..729).map(|i| (i % 9) as f32).collect();
    let s = Shape::new([9; 3]).unwrap();
    let out = Region::new([4, 0, 0], Shape::new([1, 9, 9]).unwrap()).unwrap();
    let plan = StructureTensor::new(Some((1., 1)), Some((1., 1))).unwrap();
    let n = plan.required_workspace(s, out).unwrap();
    assert_eq!(
        n,
        plan.required_workspace(Shape::new([900, 9, 9]).unwrap(), out)
            .unwrap()
    );
    let mut work = vec![0.; n];
    let mut data = [[77.; 81]; 6];
    let pieces: Vec<_> = a
        .as_chunks::<81>()
        .0
        .iter()
        .enumerate()
        .map(|(i, x)| {
            View::new(x, Shape::new([1, 9, 9]).unwrap())
                .unwrap()
                .at([i as u64, 0, 0])
                .unwrap()
        })
        .collect();
    for first in [2, 1] {
        let src = Window::slabs(s, 0, &pieces[first..8]).unwrap();
        let dst = data.each_mut().map(|x| {
            ViewMut::new(x, Shape::new([1, 9, 9]).unwrap())
                .unwrap()
                .at([4, 0, 0])
                .unwrap()
        });
        let res = plan.apply_windowed(src, &mut work, SymmetricMatrix3::from_array(dst));
        if first == 2 {
            assert_eq!(res, Err(ImageError::Coverage));
            assert_eq!(data, [[77.; 81]; 6]);
        } else {
            res.unwrap();
        }
    }
    for (i, v) in data.iter().enumerate() {
        assert!((v[40] - if i == 0 { 1. } else { 0. }).abs() < 1e-5);
    }
}

#[test]
fn tensor_uneven_output_matches_whole() {
    let shape = Shape::new([7, 4, 5]).unwrap();
    let input: Vec<_> = (0..140).map(|i| (i * 73 % 31) as f32 - 15.).collect();
    let plan = StructureTensor::new(Some((1., 2)), Some((1., 1))).unwrap();
    let src = Window::whole(&input, shape).unwrap();
    let mut whole = [[0.; 140]; 6];
    let mut scratch = vec![0.; plan.required_workspace(shape, src.region()).unwrap()];
    plan.apply_windowed(
        src,
        &mut scratch,
        SymmetricMatrix3::from_array(whole.each_mut().map(|p| ViewMut::new(p, shape).unwrap())),
    )
    .unwrap();
    let mut result = [[0.; 140]; 6];
    for start in [0usize, 3, 6] {
        let depth = (7 - start).min(3);
        let dst = result.each_mut().map(|p| {
            ViewMut::new(
                &mut p[start * 20..],
                Shape::new([depth as u64, 4, 5]).unwrap(),
            )
            .unwrap()
            .at([start as u64, 0, 0])
            .unwrap()
        });
        plan.apply_windowed(src, &mut scratch, SymmetricMatrix3::from_array(dst))
            .unwrap();
    }
    assert_eq!(whole, result);
}

#[test]
fn resize_repeats_singleton_axes_even_for_positioned_outputs() {
    for mode in [Interpolation::Nearest, Interpolation::Linear] {
        for dims in [[1, 1, 3], [1, 3, 1], [3, 1, 1]] {
            let axis = dims.iter().position(|&n| n == 3).unwrap();
            let src = Window::whole(&[1., 2., 3.], Shape::new(dims).unwrap()).unwrap();
            let shape = Shape::new([3; 3]).unwrap();
            let mut out = [0.; 27];
            resize_windowed_into(
                src,
                shape,
                mode,
                ViewMut::new(&mut out, Shape::new([3; 3]).unwrap()).unwrap(),
            )
            .unwrap();
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(v, (1 + [i / 9, i / 3 % 3, i % 3][axis]) as f32);
            }
            let mut last = [0.];
            resize_windowed_into(
                src,
                shape,
                mode,
                ViewMut::new(&mut last, Shape::new([1; 3]).unwrap())
                    .unwrap()
                    .at([2; 3])
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(last, [3.]);
        }
        let mut out = [0.; 9];
        resize_windowed_into(
            Window::whole(&[7.], Shape::new([1; 3]).unwrap()).unwrap(),
            Shape::new([1, 3, 3]).unwrap(),
            mode,
            ViewMut::new(&mut out, Shape::new([1, 3, 3]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [7.; 9]);
    }
}

#[test]
fn resize_uses_global_coordinates_across_pitched_partial_rows() {
    // f(z,y,x) = 100z + 10y + x on a local part of the domain.
    let shape = Shape::new([6, 5, 8]).unwrap();
    let target = Shape::new([11, 9, 15]).unwrap();
    let slabs = [1, 2].map(|d| {
        let start = if d == 1 { 2 } else { 3 };
        let mut a = vec![f64::NAN; d * 24];
        for z in 0..d {
            for y in 0..3 {
                for x in 0..4 {
                    a[z * 24 + y * 7 + x] = (100 * (z + start) + 10 * (y + 1) + x + 3) as f64;
                }
            }
        }
        a
    });
    let views = [0, 1].map(|i| {
        View::strided(
            &slabs[i],
            Shape::new([1 + i as u64, 3, 4]).unwrap(),
            [24, 7, 1],
        )
        .unwrap()
        .at([2 + i as u64, 1, 3])
        .unwrap()
    });
    let src = Window::slabs(shape, 0, &views).unwrap();
    for mode in [Interpolation::Nearest, Interpolation::Linear] {
        let mut out = [-1.; 80];
        let dst = ViewMut::strided(&mut out, Shape::new([4, 3, 5]).unwrap(), [20, 6, 1])
            .unwrap()
            .at([5, 4, 8])
            .unwrap();
        resize_windowed_into(src, target, mode, dst).unwrap();
        let mut expected = [-1.; 80];
        let f = |i: usize| {
            if mode == Interpolation::Nearest {
                (i as f64 / 2.).round()
            } else {
                i as f64 / 2.
            }
        };
        for z in 0..4 {
            for y in 0..3 {
                for x in 0..5 {
                    expected[z * 20 + y * 6 + x] = 100. * f(z + 5) + 10. * f(y + 4) + f(x + 8);
                }
            }
        }
        assert_eq!(out, expected);
        let dst = ViewMut::new(&mut out, Shape::new([4, 3, 6]).unwrap())
            .unwrap()
            .at([5, 4, 8])
            .unwrap();
        assert_eq!(
            resize_windowed_into(src, target, mode, dst),
            Err(ImageError::Coverage)
        );
        assert_eq!(out, expected);
    }
}

#[test]
fn resize_retains_exact_samples_and_matches_fragmented_rows() {
    let a = [f32::from_bits(0xffc01234), -0., f32::INFINITY, 3., 4., 5.];
    let src = Window::whole(&a, Shape::new([1, 2, 3]).unwrap()).unwrap();
    let mut out = [1.; 6];
    resize_windowed_into(
        src,
        src.shape(),
        Interpolation::Linear,
        ViewMut::new(&mut out, Shape::new([1, 2, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(out.map(f32::to_bits), a.map(f32::to_bits));

    let a: Vec<_> = (0..60).map(|i| ((i * 71) % 113) as f64 / 17.).collect();
    let src = Window::whole(&a, Shape::new([3, 4, 5]).unwrap()).unwrap();
    let parts = [0, 2].map(|x| {
        View::strided(
            &a[x..],
            Shape::new([3, 4, if x == 0 { 2 } else { 3 }]).unwrap(),
            [20, 5, 1],
        )
        .unwrap()
        .at([0, 0, x as u64])
        .unwrap()
    });
    let split = Window::slabs(src.shape(), 2, &parts).unwrap();
    for dims in [[8, 7, 14], [1, 8, 2], [5, 1, 9]] {
        let shape = Shape::new(dims).unwrap();
        for mode in [Interpolation::Nearest, Interpolation::Linear] {
            let run = |s| {
                let mut out = vec![0.; shape.elements().unwrap()];
                resize_windowed_into(s, shape, mode, ViewMut::new(&mut out, shape).unwrap())
                    .unwrap();
                out
            };
            assert_eq!(run(src), run(split));
        }
    }
}

#[test]
fn offset_crop_crosses_x_seam_without_copying_padding() {
    let a = [1, 2, 3, 99, 4, 5, 6];
    let b = [7, 8, 99, 9, 10];
    let parts = [
        View::strided(&a, Shape::new([1, 2, 3]).unwrap(), [8, 4, 1])
            .unwrap()
            .at([6, 5, 4])
            .unwrap(),
        View::strided(&b, Shape::new([1, 2, 2]).unwrap(), [6, 3, 1])
            .unwrap()
            .at([6, 5, 7])
            .unwrap(),
    ];
    let src = Window::slabs(Shape::new([9, 9, 9]).unwrap(), 2, &parts).unwrap();
    let mut out = [-1; 10];
    let dst = ViewMut::strided(&mut out, Shape::new([1, 2, 3]).unwrap(), [9, 5, 1])
        .unwrap()
        .at([1, 2, 3])
        .unwrap();
    crop_windowed_into(src, [5, 3, 2], dst).unwrap();
    assert_eq!(out, [2, 3, 7, -1, -1, 5, 6, 9, -1, -1]);
}

#[test]
fn affine_shear_changes_planes_across_one_output_row() {
    let a: Vec<_> = (0..6 * 3 * 9)
        .map(|i| (100 * (i / 27) + 10 * (i / 9 % 3) + i % 9) as f32)
        .collect();
    let dense = Window::whole(&a, Shape::new([6, 3, 9]).unwrap()).unwrap();
    let views = [(0, 2), (2, 1), (3, 3)].map(|(z, d)| {
        View::new(&a[z * 27..], Shape::new([d, 3, 9]).unwrap())
            .unwrap()
            .at([z as u64, 0, 0])
            .unwrap()
    });
    let uneven = Window::slabs(dense.shape(), 0, &views).unwrap();
    let halves = [0, 5].map(|x| {
        View::strided(
            &a[x..],
            Shape::new([6, 3, if x == 0 { 5 } else { 4 }]).unwrap(),
            [27, 9, 1],
        )
        .unwrap()
        .at([0, 0, x as u64])
        .unwrap()
    });
    let split = Window::slabs(dense.shape(), 2, &halves).unwrap();
    // Source Z falls from 4.25 to 0.75. Both owner slots must change.
    let map = [[1., 0., 0., 0.5], [0., 1., 0., 0.25], [-0.5, 0., 1., 4.25]];
    for src in [dense, uneven, split] {
        let mut out = [-9.; 9];
        affine_windowed_into(
            src,
            map,
            -1.,
            ViewMut::new(&mut out, Shape::new([1, 1, 9]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [428., 379., 330., 281., 232., 183., 134., 85., -1.]);
        let mut typed = [-9.; 9];
        affine_windowed_into(
            src,
            chunkprocessing::Affine3::from_rows(map),
            -1.,
            ViewMut::new(&mut typed, Shape::new([1, 1, 9]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(typed.map(f32::to_bits), out.map(f32::to_bits));
    }
    let missing = Window::slabs(dense.shape(), 0, &views[1..]).unwrap();
    let mut out = [-9.; 9];
    assert_eq!(
        affine_windowed_into(
            missing,
            map,
            -1.,
            ViewMut::new(&mut out, Shape::new([1, 1, 9]).unwrap()).unwrap()
        ),
        Err(ImageError::Coverage)
    );
    assert_eq!(out, [-9.; 9]);
}

#[test]
fn trilinear_samples_cross_xyz_grid_corners() {
    // Each tile owns its own storage. A half-sample offset alternates
    // between an interior pair and the next tile along each axis.
    let shape = Shape::new([6; 3]).unwrap();
    let value = |z, y, x| (100 * z + 10 * y + x) as f32;
    let tiles: Vec<_> = (0..27)
        .map(|i| {
            std::array::from_fn::<_, 8, _>(|j| {
                value(
                    2 * (i / 9) + j / 4,
                    2 * (i / 3 % 3) + j / 2 % 2,
                    2 * (i % 3) + j % 2,
                )
            })
        })
        .collect();
    let parts: Vec<_> = tiles
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let i = i as u64;
            View::new(a, Shape::new([2; 3]).unwrap())
                .unwrap()
                .at([2 * (i / 9), 2 * (i / 3 % 3), 2 * (i % 3)])
                .unwrap()
        })
        .collect();
    let src = Window::grid(shape, Shape::new([2; 3]).unwrap(), &parts).unwrap();
    let map = [[1., 0., 0., 0.5], [0., 1., 0., 0.5], [0., 0., 1., 0.5]];
    let mut out = [-1.; 125];
    affine_windowed_into(
        src,
        map,
        -1.,
        ViewMut::new(&mut out, Shape::new([5; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    for (i, &v) in out.iter().enumerate() {
        assert_eq!(v, value(i / 25, i / 5 % 5, i % 5) + 55.5);
    }
    let mut resized = [-1.; 1331];
    let dims = Shape::new([11; 3]).unwrap();
    resize_windowed_into(
        src,
        dims,
        Interpolation::Linear,
        ViewMut::new(&mut resized, dims).unwrap(),
    )
    .unwrap();
    for (i, &v) in resized.iter().enumerate() {
        assert_eq!(v, 0.5 * value(i / 121, i / 11 % 11, i % 11));
    }
}

#[test]
fn trilinear_resize_across_independent_planes() {
    let lower = [0f32; 4];
    let upper = [0., 0., 0., 8.];
    let planes = [
        View::new(&lower, Shape::new([1, 2, 2]).unwrap()).unwrap(),
        View::new(&upper, Shape::new([1, 2, 2]).unwrap())
            .unwrap()
            .at([1, 0, 0])
            .unwrap(),
    ];
    let dense = [lower, upper].concat();
    let input = View::new(&dense, Shape::new([2; 3]).unwrap()).unwrap();
    let window = Window::slabs(input.shape(), 0, &planes).unwrap();
    let expected: [f32; 27] = std::array::from_fn(|i| ((i / 9) * (i / 3 % 3) * (i % 3)) as f32);
    let mut full = [f32::NAN; 27];
    resize_into(
        input,
        Interpolation::Linear,
        ViewMut::new(&mut full, Shape::new([3; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(full, expected);
    let mut middle = [f32::NAN; 9];
    resize_windowed_into(
        window,
        Shape::new([3; 3]).unwrap(),
        Interpolation::Linear,
        ViewMut::new(&mut middle, Shape::new([1, 3, 3]).unwrap())
            .unwrap()
            .at([1, 0, 0])
            .unwrap(),
    )
    .unwrap();
    assert_eq!(middle, expected[9..18]);
    let mut pair = [f32::NAN; 9];
    resize_pair_into(
        [
            View::new(&lower, Shape::new([2; 2]).unwrap()).unwrap(),
            View::new(&upper, Shape::new([2; 2]).unwrap()).unwrap(),
        ],
        [0.5; 2],
        0.5,
        Interpolation::Linear,
        ViewMut::new(&mut pair, Shape::new([3; 2]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(pair, middle);
}
