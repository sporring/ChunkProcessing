use chunkprocessing::*;
const COMPACT_F32: GaussianNumerics = GaussianNumerics::COMPACT_F32;
const FOUR_SIGMA_F64: GaussianNumerics = GaussianNumerics::FOUR_SIGMA_F64;

#[test]
fn explicit_identity_copies_only_the_requested_slab_bit_for_bit() {
    let shape = Shape::new([9, 2, 2]).unwrap();
    let bits = [0x80000000, 0x7fa12345, 0xffc54321, 0];
    let input = bits.map(f32::from_bits);
    let at = [4, 0, 0];
    let dims = Shape::new([1, 2, 2]).unwrap();
    let views = [View::new(&input, dims).unwrap().at(at).unwrap()];
    let src = Window::slabs(shape, 0, &views).unwrap();
    let values = [0u16, u16::MAX, 1, 237];
    let ints = Window::singleton(shape, View::new(&values, dims).unwrap().at(at).unwrap()).unwrap();
    for (mode, edge) in [
        (COMPACT_F32, Boundary::default()),
        (FOUR_SIGMA_F64, Boundary::Reflect),
    ] {
        for radius in [None, Some([4, 3, 2])] {
            let plan = Gaussian::with_options([-0., 0., -0.], radius, mode)
                .unwrap()
                .boundary(edge);
            assert!(plan.is_identity());
            assert_eq!(plan.radii(), [0; 3]);
            assert_eq!(plan.required_workspace(shape).unwrap(), 0);
            let mut out = [9.; 6];
            plan.convolve_windowed::<f32>(
                src,
                &mut [],
                ViewMut::strided(&mut out, dims, [6, 3, 1])
                    .unwrap()
                    .at(at)
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                out.map(f32::to_bits),
                [
                    bits[0],
                    bits[1],
                    9f32.to_bits(),
                    bits[2],
                    bits[3],
                    9f32.to_bits()
                ]
            );
            assert_eq!(input.map(f32::to_bits), bits);
            let mut result = [9; 4];
            assert!(plan
                .convolve_windowed::<u16>(ints, &mut [], ViewMut::new(&mut result, dims).unwrap())
                .is_err());
            assert_eq!(result, [9; 4]);
            plan.convolve_windowed::<u16>(
                ints,
                &mut [],
                ViewMut::new(&mut result, dims).unwrap().at(at).unwrap(),
            )
            .unwrap();
            assert_eq!(result, values);
        }
        assert!(Gaussian::with_options([0.; 3], Some([usize::MAX; 3]), mode).is_err());
        assert!(!Gaussian::with_options([1.; 3], Some([0; 3]), mode)
            .unwrap()
            .is_identity());
    }
}

#[test]
fn y_only_ignores_absent_z_halo_and_keeps_real_borders() {
    let a = [0., 1., 0.];
    let b = [0., 1., 0., 0., 1., 0.];
    let parts = [
        View::new(&a, Shape::new([1, 3, 1]).unwrap())
            .unwrap()
            .at([2, 0, 0])
            .unwrap(),
        View::new(&b, Shape::new([2, 3, 1]).unwrap())
            .unwrap()
            .at([3, 0, 0])
            .unwrap(),
    ];
    let src = Window::slabs(Shape::new([7, 3, 1]).unwrap(), 0, &parts).unwrap();
    for (mode, edge) in [
        (COMPACT_F32, Boundary::default()),
        (FOUR_SIGMA_F64, Boundary::Reflect),
    ] {
        let plan = Gaussian::with_options([0., 1., 0.], Some([8, 1, 7]), mode)
            .unwrap()
            .boundary(edge);
        assert_eq!(plan.radii(), [0, 1, 0]);
        let mut out = [9.; 9];
        plan.convolve_windowed::<f32>(
            src,
            &mut [],
            ViewMut::new(&mut out, Shape::new([3, 3, 1]).unwrap())
                .unwrap()
                .at([2, 0, 0])
                .unwrap(),
        )
        .unwrap();
        for row in out.as_chunks::<3>().0 {
            for (&v, w) in row.iter().zip([0.27406862, 0.45186275, 0.27406862]) {
                assert!((v - w).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn all_axis_subsets_across_grid_seams_match_typed_one_tap_controls() {
    let s = Shape::new([5, 3, 7]).unwrap();
    let shape = s;
    let data: Vec<_> = (0..105).map(|i| (i * 3791) as u16).collect();
    let mut parts = Vec::new();
    for z in 0..5 {
        for x in [0, 4] {
            parts.push(
                View::strided(
                    &data[(21 * z + x) as usize..],
                    Shape::new([1, 3, 4.min(7 - x)]).unwrap(),
                    [21, 7, 1],
                )
                .unwrap()
                .at([z, 0, x])
                .unwrap(),
            );
        }
    }
    let grid = Window::grid(shape, Shape::new([1, 3, 4]).unwrap(), &parts).unwrap();
    let dense = Window::whole(&data, s).unwrap();
    for (mode, edge) in [
        (COMPACT_F32, Boundary::default()),
        (FOUR_SIGMA_F64, Boundary::Reflect),
    ] {
        for mask in 0..8 {
            let radii = [4, 2, 1].map(|bit| usize::from(mask & bit != 0));
            let plan = Gaussian::with_options(radii.map(|v| v as f64), Some([1; 3]), mode)
                .unwrap()
                .boundary(edge);
            let control = Gaussian::with_options([1.; 3], Some(radii), mode)
                .unwrap()
                .boundary(edge);
            let mut expected = [0; 105];
            control
                .convolve_windowed::<u16>(
                    dense,
                    &mut [0; 84],
                    ViewMut::new(&mut expected, s).unwrap(),
                )
                .unwrap();
            let count = plan.required_workspace(shape).unwrap();
            let planes = match mode.order {
                PassOrder::Xyz => [0, 0, 0, 1, 0, 3, 3, 4],
                PassOrder::Zyx => [0, 0, 0, 1, 0, 1, 1, 2],
            };
            assert_eq!(count, 21 * planes[mask]);
            let mut out = [0; 63];
            let mut scratch = vec![0; count];
            let dst = ViewMut::new(&mut out, Shape::new([3, 3, 7]).unwrap())
                .unwrap()
                .at([1, 0, 0])
                .unwrap();
            plan.convolve_windowed::<u16>(grid, &mut scratch, dst)
                .unwrap();
            assert_eq!(out, expected[21..84], "{mode:?} {mask}");
        }
    }
}

#[test]
fn planning_checks_width_even_for_identity_and_preserves_positive_rounding() {
    for sigma in [0., -0., 1.] {
        for width in [0, 2, u32::MAX] {
            assert!(GaussianPass::new(sigma, Some(width)).is_err());
        }
    }
    for sigma in [-1., f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(GaussianPass::new(sigma, None).is_err());
    }
    for (sigma, width, n) in [
        (0., None, 0),
        (-0., Some(7), 0),
        (1., Some(1), 1),
        (1., None, 3),
        (1.2, None, 5),
        (1., Some(65), 65),
    ] {
        let p = GaussianPass::new(sigma, width).unwrap();
        assert_eq!(
            (p.is_identity(), p.radius(), p.tap_count()),
            (n == 0, n / 2, n)
        );
        let mut taps = vec![0.; n];
        p.write_taps(&mut taps).unwrap();
        if n > 0 {
            assert!((taps.iter().sum::<f32>() - 1.).abs() < 1e-6);
        }
    }
    let mut taps = [0.; 3];
    GaussianPass::new(1., None)
        .unwrap()
        .write_taps(&mut taps)
        .unwrap();
    assert_eq!(taps, [0.27406862, 0.45186275, 0.27406862]);
    let input = [46155u16, 32012, 29087];
    let mut out = [0; 3];
    let shape = Shape::new([1, 1, 3]).unwrap();
    let plan = Gaussian::with_options([1.; 3], Some([0, 0, 1]), COMPACT_F32)
        .unwrap()
        .boundary(Boundary::default());
    plan.convolve_windowed::<u16>(
        Window::whole(&input, shape).unwrap(),
        &mut [0; 6],
        ViewMut::new(&mut out, shape).unwrap(),
    )
    .unwrap();
    // The legacy split product gave 35086. Both fused routes must agree.
    assert_eq!(out, [29629, 35087, 21917]);
    convolve_axis_plane_into(
        PlaneWindow::new(Shape::new([1, 1, 3]).unwrap(), 0, &[&input]).unwrap(),
        0,
        Axis::X,
        &taps,
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [29629, 35087, 21917]);
}

#[test]
fn disabled_tensor_smoothing_keeps_derivatives_and_only_their_halo() {
    let plan = derivatives::StructureTensor::new(Some((0., 4)), Some((-0., 2))).unwrap();
    let domain = Shape::new([9, 3, 3]).unwrap();
    let output = Region::new([4, 0, 0], Shape::new([1, 3, 3]).unwrap()).unwrap();
    assert_eq!(plan.required_workspace(domain, output).unwrap(), 27);
    let input = [0., 1., 2.].repeat(9);
    let src = Window::singleton(
        domain,
        View::new(&input, Shape::new([3, 3, 3]).unwrap())
            .unwrap()
            .at([3, 0, 0])
            .unwrap(),
    )
    .unwrap();
    let mut data = [[9.; 9]; 6];
    let dst = data.each_mut().map(|d| {
        ViewMut::new(d, Shape::new([1, 3, 3]).unwrap())
            .unwrap()
            .at([4, 0, 0])
            .unwrap()
    });
    plan.apply_windowed(src, &mut [0.; 27], SymmetricMatrix3::from_array(dst))
        .unwrap();
    assert_eq!(data.map(|d| d[4]), [1., 0., 0., 0., 0., 0.]);
}

#[test]
fn reflected_x_only_walks_split_rows_in_both_directions() {
    for width in [2, 7, 131] {
        let s = Shape::new([1, 1, width]).unwrap();
        let input: Vec<_> = (0..width).map(|x| (x * 9343 + 1) as u16).collect();
        let tile = width.min(17) - 1;
        let views: Vec<_> = input
            .chunks(tile as usize)
            .enumerate()
            .map(|(i, part)| {
                View::new(part, Shape::new([1, 1, part.len() as u64]).unwrap())
                    .unwrap()
                    .at([0, 0, i as u64 * tile])
                    .unwrap()
            })
            .collect();
        let grid = Window::grid(s, Shape::new([1, 1, tile]).unwrap(), &views).unwrap();
        let plan = Gaussian::with_options([0., 0., 4.], Some([1, 1, 19]), FOUR_SIGMA_F64).unwrap();
        let mut expected = vec![0; input.len()];
        let mut actual = expected.clone();
        plan.convolve_windowed::<u16>(
            Window::whole(&input, s).unwrap(),
            &mut [],
            ViewMut::new(&mut expected, s).unwrap(),
        )
        .unwrap();
        plan.convolve_windowed::<u16>(grid, &mut [], ViewMut::new(&mut actual, s).unwrap())
            .unwrap();
        assert_eq!(actual, expected);
    }
}

#[test]
fn reflected_fma_matches_across_axes_and_split_rows() {
    let line: Vec<f64> = (0..131).map(|i| ((i * 3) % 17) as f64 / 7. - 1.).collect();
    for r in [9, 10, 16, 19] {
        let mut expected = None;
        for axis in [2, 1, 0] {
            let mut dims = [1; 3];
            dims[axis] = 131;
            let mut sigma = [0.; 3];
            sigma[axis] = 3.;
            let plan = Gaussian::with_options(sigma, Some([r; 3]), FOUR_SIGMA_F64).unwrap();
            let parts: Vec<_> = line
                .chunks(13)
                .enumerate()
                .map(|(i, part)| {
                    let mut n = [1; 3];
                    n[axis] = part.len() as u64;
                    let mut p = [0; 3];
                    p[axis] = (i * 13) as u64;
                    View::new(part, Shape::new(n).unwrap())
                        .unwrap()
                        .at(p)
                        .unwrap()
                })
                .collect();
            let split = Window::slabs(Shape::new(dims).unwrap(), axis, &parts).unwrap();
            for src in [
                Window::whole(&line, Shape::new(dims).unwrap()).unwrap(),
                split,
            ] {
                let mut out = vec![0.; line.len()];
                plan.convolve_windowed(
                    src,
                    &mut [],
                    ViewMut::new(&mut out, Shape::new(dims).unwrap()).unwrap(),
                )
                .unwrap();
                let bits: Vec<_> = out.into_iter().map(f64::to_bits).collect();
                if let Some(reference) = &expected {
                    assert_eq!(&bits, reference);
                } else {
                    expected = Some(bits);
                }
            }
        }
    }
}

#[test]
fn reflected_radius_zero_starts_with_positive_zero_on_all_axes() {
    // An active one-tap filter uses the same FMA in each direction, including
    // negative zero. A disabled axis still copies input bits unchanged.
    for axis in 0..3 {
        let mut sigma = [0.; 3];
        sigma[axis] = 1.;
        let plan = Gaussian::with_options(sigma, Some([0; 3]), FOUR_SIGMA_F64).unwrap();
        let mut out = [-1.; 1];
        plan.convolve_windowed(
            Window::whole(&[-0.0f64], Shape::new([1; 3]).unwrap()).unwrap(),
            &mut [],
            ViewMut::new(&mut out, Shape::new([1; 3]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(out[0].to_bits(), 0);
    }
}

#[test]
fn pitched_z_owners_and_split_rows_agree_on_all_first_passes() {
    let dims = Shape::new([5, 3, 67]).unwrap();
    let data: Vec<_> = (0..5 * 3 * 67)
        .map(|i| (i * 97 % 109) as f32 - 36.5)
        .collect();
    let dense = Window::whole(&data, dims).unwrap();
    let pages: Vec<_> = data
        .as_chunks::<201>()
        .0
        .iter()
        .map(|plane| {
            let mut p = vec![f32::NAN; 210];
            for (src, dst) in plane
                .as_chunks::<67>()
                .0
                .iter()
                .zip(p.as_chunks_mut::<70>().0)
            {
                dst[..67].copy_from_slice(src);
            }
            p
        })
        .collect();
    let views: Vec<_> = pages
        .iter()
        .enumerate()
        .map(|(z, p)| {
            View::strided(p, Shape::new([1, 3, 67]).unwrap(), [210, 70, 1])
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let planes = Window::slabs(dense.shape(), 0, &views).unwrap();
    let parts = [0, 29].map(|x| {
        View::strided(
            &data[x..],
            Shape::new([5, 3, if x == 0 { 29 } else { 38 }]).unwrap(),
            [201, 67, 1],
        )
        .unwrap()
        .at([0, 0, x as u64])
        .unwrap()
    });
    let split = Window::slabs(dense.shape(), 2, &parts).unwrap();
    for (mode, edge) in [
        (COMPACT_F32, Boundary::default()),
        (FOUR_SIGMA_F64, Boundary::Reflect),
    ] {
        for mask in 0..8 {
            let sigma = std::array::from_fn(|i| if mask & (1 << i) == 0 { 0. } else { 1.2 });
            let plan = Gaussian::with_options(sigma, Some([6, 2, 4]), mode)
                .unwrap()
                .boundary(edge);
            let run = |s| {
                let mut out = vec![-999.; 210 * 3];
                let dst = ViewMut::strided(&mut out, Shape::new([3, 3, 67]).unwrap(), [210, 70, 1])
                    .unwrap()
                    .at([1, 0, 0])
                    .unwrap();
                let mut work = vec![0.; plan.required_workspace(dense.shape()).unwrap()];
                plan.convolve_windowed(s, &mut work, dst).unwrap();
                assert!(out
                    .as_chunks::<70>()
                    .0
                    .iter()
                    .all(|row| row[67..] == [-999.; 3]));
                out
            };
            let expected = run(split);
            assert_eq!(run(planes), expected);
            assert_eq!(run(dense), expected);
        }
    }
}

#[test]
fn wide_z_support_handles_missing_coverage_and_partial_output() {
    let shape = Shape::new([13, 1, 1]).unwrap();
    let data: Vec<_> = (0..13).map(|i| (i * i) as f32).collect();
    let views: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, p)| {
            View::new(std::slice::from_ref(p), Shape::new([1; 3]).unwrap())
                .unwrap()
                .at([i as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let full = Window::slabs(shape, 0, &views).unwrap();
    let missing = Window::slabs(shape, 0, &views[..11]).unwrap();
    for (mode, edge) in [
        (COMPACT_F32, Boundary::default()),
        (FOUR_SIGMA_F64, Boundary::Reflect),
    ] {
        let g = Gaussian::with_options([2., 0., 0.], Some([5, 0, 0]), mode)
            .unwrap()
            .boundary(edge);
        let mut out = [-1.; 13];
        g.convolve_windowed(
            full,
            &mut [],
            ViewMut::new(&mut out, Shape::new([13, 1, 1]).unwrap()).unwrap(),
        )
        .unwrap();
        let mut part = [-1.; 7];
        let run = |s, v: &mut [f32]| {
            g.convolve_windowed(
                s,
                &mut [],
                ViewMut::new(v, Shape::new([7, 1, 1]).unwrap())
                    .unwrap()
                    .at([1, 0, 0])
                    .unwrap(),
            )
        };
        assert_eq!(run(missing, &mut part), Err(ImageError::Coverage));
        assert_eq!(part, [-1.; 7]);
        run(full, &mut part).unwrap();
        assert_eq!(part, out[1..8]);
    }
}
