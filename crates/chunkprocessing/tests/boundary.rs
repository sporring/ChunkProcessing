use chunkprocessing::{
    median::{median_with_boundary_windowed_into, median_with_boundary_with_workspace_into},
    Boundary, Gaussian, GaussianNumerics, ImageError, Shape, View, ViewMut, Window,
};

#[test]
fn signed_coordinates_and_complete_periods() {
    use Boundary::*;
    for (mode, expected) in [
        (Reflect::<f64>, [1, 0, 3, 2]),
        (Mirror, [2, 1, 2, 1]),
        (Nearest, [0, 0, 3, 3]),
        (Periodic, [2, 3, 0, 1]),
    ] {
        assert_eq!([-2, -1, 4, 5].map(|i| mode.map(i, 4)), expected.map(Some));
        for i in [i128::MIN, -1, 0, 1, i128::MAX] {
            assert_eq!(mode.map(i, 1), Some(0));
            assert_eq!(mode.map(i, 0), None);
        }
    }
    for mode in [Constant(0.), Constant(7.)] {
        assert_eq!(mode.map(-1, 4), None);
        assert_eq!(mode.map(4, 4), None);
        assert_eq!(mode.map(2, 4), Some(2));
    }
    assert_eq!(Boundary::<f64>::Periodic.map(i128::MIN, 3), Some(1));
    assert_eq!(
        Boundary::<f64>::Periodic.map(-1, u64::MAX),
        Some(u64::MAX - 1)
    );
}

#[test]
fn periodic_gaussian_preserves_plane_order_and_coverage() {
    for (depth, r) in [(7usize, 1usize), (8, 2), (4, 5), (1, 3)] {
        let shape = Shape::new([depth as u64, 2, 3]).unwrap();
        let plane = Shape::new([1, 2, 3]).unwrap();
        let data: Vec<_> = (0..depth * 6).map(|i| ((17 * i + 2) % 31) as f32).collect();
        let owners: Vec<_> = data.chunks(6).map(<[f32]>::to_vec).collect();
        let views: Vec<_> = owners
            .iter()
            .enumerate()
            .map(|(i, a)| View::new(a, plane).unwrap().at([i as u64, 0, 0]).unwrap())
            .collect();
        let window = Window::slabs(shape, 0, &views).unwrap();
        for options in [
            GaussianNumerics::COMPACT_F32,
            GaussianNumerics::FOUR_SIGMA_F64,
        ] {
            let g = Gaussian::with_options([1.; 3], Some([r, 1, 1]), options).unwrap();
            let n = g.required_workspace(shape).unwrap();
            let g = g.boundary(Boundary::Periodic);
            assert_eq!(g.required_workspace(shape).unwrap(), n);
            let mut work = vec![0.; n];
            let mut out = vec![-1.; data.len()];
            g.convolve_with_workspace(
                View::new(&data, shape).unwrap(),
                &mut work,
                ViewMut::new(&mut out, shape).unwrap(),
            )
            .unwrap();
            let kernel = |x: isize| (-0.5 * (x * x) as f64).exp();
            let r = r as isize;
            let norm = (-r..=r).map(kernel).sum::<f64>() * (1. + 2. * kernel(1)).powi(2);
            for (i, &sample) in out.iter().enumerate() {
                let mut sum = 0.;
                for z in -r..=r {
                    for y in -1..=1 {
                        for x in -1..=1 {
                            let k = (i as isize / 6 + z).rem_euclid(depth as isize);
                            let j = (i as isize / 3 + y).rem_euclid(2);
                            let l = (i as isize + x).rem_euclid(3);
                            sum += kernel(z)
                                * kernel(y)
                                * kernel(x)
                                * data[(k * 6 + j * 3 + l) as usize] as f64;
                        }
                    }
                }
                assert!(
                    (sample as f64 - sum / norm).abs() < 1e-5,
                    "{depth} {i} {options:?}"
                );
            }
            for z in 0..depth {
                let mut partial = [-1.; 6];
                let dst = ViewMut::new(&mut partial, plane)
                    .unwrap()
                    .at([z as u64, 0, 0])
                    .unwrap();
                g.convolve_windowed(window, &mut work, dst).unwrap();
                assert_eq!(partial, out[z * 6..z * 6 + 6]);
            }
            // The caller supplies both Z halos by rebasing only the borrows.
            // This also exercises repeated owners when the radius exceeds depth.
            let radius = r as usize;
            let batch = depth.min(2);
            let local = Shape::new([(batch + 2 * radius) as u64, 2, 3]).unwrap();
            let target = Shape::new([batch as u64, 2, 3]).unwrap();
            let mut local_work = vec![0.; g.required_workspace(local).unwrap()];
            for start in [0, depth - batch] {
                let borrowed: Vec<_> = (0..batch + 2 * radius)
                    .map(|j| {
                        let physical =
                            (start as isize + j as isize - r).rem_euclid(depth as isize) as usize;
                        View::new(&owners[physical], plane)
                            .unwrap()
                            .at([j as u64, 0, 0])
                            .unwrap()
                    })
                    .collect();
                let stream = Window::slabs(local, 0, &borrowed).unwrap();
                let mut result = vec![f32::NAN; batch * 6];
                let dst = ViewMut::new(&mut result, target)
                    .unwrap()
                    .at([radius as u64, 0, 0])
                    .unwrap();
                g.convolve_windowed(stream, &mut local_work, dst).unwrap();
                assert_eq!(result, out[start * 6..(start + batch) * 6]);
            }
            // An interior destination needs just the usual halos.
            let center = depth / 2;
            if center > r as usize {
                let local =
                    Window::slabs(shape, 0, &views[center - r as usize..=center + r as usize])
                        .unwrap();
                let mut partial = [0.; 6];
                let dst = ViewMut::new(&mut partial, plane)
                    .unwrap()
                    .at([center as u64, 0, 0])
                    .unwrap();
                g.convolve_windowed(local, &mut work, dst).unwrap();
                assert_eq!(partial, out[center * 6..center * 6 + 6]);
            }
            if depth > 2 {
                let clipped = Window::slabs(shape, 0, &views[..depth - 1]).unwrap();
                let mut dst = [77.; 6];
                assert_eq!(
                    g.convolve_windowed(clipped, &mut work, ViewMut::new(&mut dst, plane).unwrap()),
                    Err(ImageError::Coverage)
                );
                assert_eq!(dst, [77.; 6]);
            }
        }
    }
}

#[test]
fn wrapped_votes_cross_both_physical_ends() {
    let shape = Shape::new([1, 1, 5]).unwrap();
    let data = [9u8, 2, 7, 5, 4];
    let src = View::new(&data, shape).unwrap();
    let mut out = [0; 5];
    let mut scratch = [0; 13];
    for r in [1, 6] {
        median_with_boundary_with_workspace_into(
            src,
            r,
            Boundary::Periodic,
            &mut scratch,
            ViewMut::new(&mut out, shape).unwrap(),
        )
        .unwrap();
        for (i, &v) in out.iter().enumerate() {
            let mut votes: Vec<_> = (0..=2 * r).map(|d| data[(i + 10 + d - r) % 5]).collect();
            votes.sort_unstable();
            assert_eq!(v, votes[r]);
        }
    }
    let left = View::new(&data[..3], Shape::new([1, 1, 3]).unwrap()).unwrap();
    let mut one = [77];
    let dst = ViewMut::new(&mut one, Shape::new([1; 3]).unwrap()).unwrap();
    assert_eq!(
        median_with_boundary_windowed_into(
            Window::slabs(shape, 2, &[left]).unwrap(),
            1,
            Boundary::Periodic,
            &mut scratch,
            dst
        ),
        Err(ImageError::Coverage)
    );
    assert_eq!(one, [77]);
}

#[test]
fn zero_and_explicit_fill_remain_distinct() {
    let shape = Shape::new([1, 1, 3]).unwrap();
    let src = View::new(&[0f32; 3], shape).unwrap();
    let g = Gaussian::new([0., 0., 1.]).unwrap();
    let mut work = vec![0.; g.required_workspace(shape).unwrap()];
    for mode in [Boundary::default(), Boundary::Constant(12.)] {
        let mut dst = [-1.; 3];
        Gaussian::new([0., 0., 1.])
            .unwrap()
            .boundary(mode)
            .convolve_with_workspace(src, &mut work, ViewMut::new(&mut dst, shape).unwrap())
            .unwrap();
        assert_eq!(dst[0] > 0., mode == Boundary::Constant(12.));
    }
}

#[test]
fn periodic_median_matches_sorted_votes_with_both_scratch_sizes() {
    use chunkprocessing::median::{median_preferred_scratch_len, median_scratch_len_for};
    let shape = Shape::new([3, 4, 9]).unwrap();
    let data: Vec<u8> = (0..108).map(|p| ((73 * p + 11) % 251) as u8).collect();
    let src = View::new(&data, shape).unwrap();
    for radius in [1, 2, 3] {
        let r = radius as i32;
        let mut expected = Vec::new();
        for p in 0i32..108 {
            let mut votes = Vec::new();
            for z in -r..=r {
                for y in -r..=r {
                    for x in -r..=r {
                        let i = (p / 36 + z).rem_euclid(3) * 36
                            + (p / 9 + y).rem_euclid(4) * 9
                            + (p + x).rem_euclid(9);
                        votes.push(data[i as usize]);
                    }
                }
            }
            votes.sort_unstable();
            expected.push(votes[votes.len() / 2]);
        }
        for len in [
            median_scratch_len_for(shape, radius).unwrap(),
            median_preferred_scratch_len::<u8>(shape, radius).unwrap(),
        ] {
            let mut out = [0u8; 108];
            median_with_boundary_with_workspace_into(
                src,
                radius,
                Boundary::Periodic,
                &mut vec![0; len],
                ViewMut::new(&mut out, shape).unwrap(),
            )
            .unwrap();
            assert_eq!(out.as_slice(), expected, "radius {radius}, scratch {len}");
        }
    }
}

#[test]
fn periodic_passes_match_across_split_rows_and_block_tails() {
    let shape = Shape::new([5, 4, 137]).unwrap();
    let data: Vec<f32> = (0..5 * 4 * 137)
        .map(|p| ((73 * p + 11) % 251) as f32 - 98.)
        .collect();
    let src = View::new(&data, shape).unwrap();
    let pieces = [(0, 33), (33, 137)].map(|(a, b)| {
        data.chunks(137)
            .flat_map(|row| row[a..b].iter().copied())
            .collect::<Vec<_>>()
    });
    let views = [
        View::new(&pieces[0], Shape::new([5, 4, 33]).unwrap()).unwrap(),
        View::new(&pieces[1], Shape::new([5, 4, 104]).unwrap())
            .unwrap()
            .at([0, 0, 33])
            .unwrap(),
    ];
    let window = Window::slabs(shape, 2, &views).unwrap();
    for options in [
        GaussianNumerics::COMPACT_F32,
        GaussianNumerics::FOUR_SIGMA_F64,
    ] {
        for sigma in [[1., 1., 1.], [0., 0., 1.], [0., 1., 0.], [1., 0., 0.]] {
            let g = Gaussian::with_options(sigma, Some([3, 5, 4]), options)
                .unwrap()
                .boundary(Boundary::Periodic);
            let mut work = vec![0.; g.required_workspace(shape).unwrap()];
            let mut dense = vec![0.; data.len()];
            let mut split = vec![0.; data.len()];
            g.convolve_with_workspace(src, &mut work, ViewMut::new(&mut dense, shape).unwrap())
                .unwrap();
            g.convolve_windowed(window, &mut work, ViewMut::new(&mut split, shape).unwrap())
                .unwrap();
            assert!(
                dense
                    .iter()
                    .zip(split)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{options:?} {sigma:?}"
            );
        }
    }
}

#[test]
fn periodic_split_preserves_negative_zero_after_underflow() {
    let shape = Shape::new([1, 1, 3]).unwrap();
    let data = [0f32, -f32::from_bits(1), -0.0];
    let views = [
        View::new(&data[..2], Shape::new([1, 1, 2]).unwrap()).unwrap(),
        View::new(&data[2..], Shape::new([1, 1, 1]).unwrap())
            .unwrap()
            .at([0, 0, 2])
            .unwrap(),
    ];
    let window = Window::slabs(shape, 2, &views).unwrap();
    let g = Gaussian::with_options([0., 0., 1.], Some([0, 0, 1]), GaussianNumerics::COMPACT_F32)
        .unwrap()
        .boundary(Boundary::Periodic);
    let mut dense = [0.; 3];
    let mut split = [0.; 3];
    g.convolve_with_workspace(
        View::new(&data, shape).unwrap(),
        &mut [],
        ViewMut::new(&mut dense, shape).unwrap(),
    )
    .unwrap();
    g.convolve_windowed(window, &mut [], ViewMut::new(&mut split, shape).unwrap())
        .unwrap();
    // The center rounds to -0. The final tap adds another -0.
    assert_eq!(dense[1].to_bits(), (-0f32).to_bits());
    assert_eq!(dense.map(f32::to_bits), split.map(f32::to_bits));
}

#[test]
fn first_partials_match_direct_pair_sums_across_edges_and_block_tails() {
    use chunkprocessing::derivatives::GaussianPartial;
    let tap = |d: i32| (-0.5 * (d * d) as f64).exp();
    let norm = (-4..=4).map(tap).sum::<f64>();
    for n in [1, 5, 8, 9, 10, 73, 137] {
        let data: Vec<u16> = (0..n).map(|p| ((73 * p + 11) % 251) as u16).collect();
        let floats: Vec<_> = data.iter().copied().map(f64::from).collect();
        for axis in 0..3 {
            let mut extent = [1; 3];
            extent[axis] = n as u64;
            let shape = Shape::new(extent).unwrap();
            let mut sigma = [0.; 3];
            sigma[axis] = 1.;
            let mut orders = [0; 3];
            orders[axis] = 1;
            for boundary in [Boundary::Reflect, Boundary::Nearest] {
                let p = GaussianPartial::new(sigma, orders)
                    .unwrap()
                    .boundary(boundary);
                let mut out = vec![0.; n];
                p.convolve_with_workspace(
                    View::new(&floats, shape).unwrap(),
                    &mut [],
                    ViewMut::new(&mut out, shape).unwrap(),
                )
                .unwrap();
                let mut work = vec![0.; p.required_integer_workspace(shape).unwrap()];
                let mut result = vec![0; n];
                p.convolve_integer_with_workspace(
                    View::new(&data, shape).unwrap(),
                    &mut work,
                    ViewMut::new(&mut result, shape).unwrap(),
                )
                .unwrap();
                let sample = |i: i32| {
                    let len = n as i32;
                    let k = if boundary == Boundary::Nearest {
                        i.clamp(0, len - 1)
                    } else {
                        let j = i.rem_euclid(2 * len);
                        j.min(2 * len - 1 - j)
                    };
                    floats[k as usize]
                };
                for i in 0..n {
                    let expected = (-4..=4)
                        .map(|d| d as f64 * tap(d) * sample(i as i32 + d))
                        .sum::<f64>()
                        / norm;
                    assert!((out[i] - expected).abs() < 1e-12);
                    assert_eq!(result[i], expected.round_ties_even() as u16);
                }
            }
        }
    }
}

#[test]
fn reflected_sobel_matches_tensor_product_at_every_face() {
    use chunkprocessing::derivatives::{sobel_magnitude_into, sobel_wide_into};
    for (rank, d) in [(2, 1), (3, 3)] {
        for w in [1, 2, 3, 69] {
            let h = 4;
            let shape = Shape::new([d as u64, h as u64, w as u64]).unwrap();
            let src: Vec<u16> = (0..d * h * w)
                .map(|i| ((i * 73 + 11) % 251) as u16)
                .collect();
            let floats: Vec<f32> = src.iter().copied().map(f32::from).collect();
            let mut actual = vec![0.; src.len()];
            let mut wide = actual.clone();
            sobel_magnitude_into(
                View::new(&floats, shape).unwrap(),
                rank,
                ViewMut::new(&mut actual, shape).unwrap(),
            )
            .unwrap();
            sobel_wide_into(
                View::new(&src, shape).unwrap(),
                rank,
                ViewMut::new(&mut wide, shape).unwrap(),
            )
            .unwrap();
            for i in 0..src.len() {
                let mut grad = [0i32; 3];
                for z in -1i32..=1 {
                    if rank == 2 && z != 0 {
                        continue;
                    }
                    for y in -1i32..=1 {
                        for x in -1i32..=1 {
                            let at = |q: usize, delta: i32, len: usize| {
                                (q as i32 + delta).clamp(0, len as i32 - 1) as usize
                            };
                            let v = i32::from(
                                src[(at(i / (h * w), z, d) * h + at(i / w % h, y, h)) * w
                                    + at(i % w, x, w)],
                            );
                            let smooth = |q: i32| 2 - q.abs();
                            let s = if rank == 2 { 1 } else { smooth(z) };
                            grad[0] += v * x * smooth(y) * s;
                            grad[1] += v * y * smooth(x) * s;
                            grad[2] += v * z * smooth(x) * smooth(y);
                        }
                    }
                }
                let square = grad.into_iter().map(|g| g * g).sum::<i32>();
                assert_eq!(wide[i], f64::from(square).sqrt() as f32);
                assert_eq!(actual[i], (square as f32).sqrt());
            }
        }
    }
}

#[test]
fn normalized_sobel_matches_three_predefined_kernels_on_exact_samples() {
    use chunkprocessing::{convolve_into, derivatives::sobel_into};

    // Small integers and dyadic weights make the directional sums exact
    // under both flattened and separable evaluation.
    let shape = Shape::new([4, 5, 17]).unwrap();
    let data: Vec<_> = (0..340).map(|p| ((73 * p + 11) % 251) as f32).collect();
    let src = View::new(&data, shape).unwrap();
    let mut actual = [0.; 340];
    sobel_into(src, ViewMut::new(&mut actual, shape).unwrap()).unwrap();
    let mut xyz = [[0.; 340]; 3];
    for (axis, dst) in xyz.iter_mut().enumerate() {
        let weights: [f32; 27] = std::array::from_fn(|i| {
            let xyz = [i % 3, i / 3 % 3, i / 9];
            (0..3)
                .map(|a| {
                    if a == axis {
                        [-1., 0., 1.][xyz[a]]
                    } else {
                        [0.25, 0.5, 0.25][xyz[a]]
                    }
                })
                .product()
        });
        let kernel = View::new(&weights, Shape::new([3; 3]).unwrap()).unwrap();
        convolve_into(src, kernel, ViewMut::new(dst, shape).unwrap()).unwrap();
    }
    for (i, &v) in actual.iter().enumerate() {
        let [x, y, z] = xyz.each_ref().map(|line| line[i]);
        assert_eq!(v, z.mul_add(z, y.mul_add(y, x * x)).sqrt());
    }
}

#[test]
fn gaussian_numerics_and_exterior_are_independent() -> Result<(), ImageError> {
    let shape = Shape::new([2, 1, 3])?;
    let pixels = [1f64, 2., 5., 8., 3., 7.];
    let input = View::new(&pixels, shape)?;
    // One-column slabs force the X kernel to cross owners.
    let parts = [[1., 8.], [2., 3.], [5., 7.]];
    let columns = std::array::from_fn::<_, 3, _>(|i| {
        View::new(&parts[i], Shape::new([2, 1, 1]).unwrap())
            .unwrap()
            .at([0, 0, i as u64])
            .unwrap()
    });
    let split = Window::slabs(shape, 2, &columns)?;
    let a = (-0.5f64).exp();
    let mix = |x: f64, y: f64, z: f64| (a * (x + z) + y) / (1. + 2. * a);
    for numerics in [
        GaussianNumerics::COMPACT_F32,
        GaussianNumerics::FOUR_SIGMA_F64,
    ] {
        let plan = Gaussian::with_options([1., 0., 1.], Some([1, 0, 1]), numerics)?
            .boundary(Boundary::Reflect);
        let mut reflected = [0.; 6];
        plan.convolve(input, ViewMut::new(&mut reflected, shape)?)?;
        let expected = mix(mix(1., 1., 2.), mix(1., 1., 2.), mix(8., 8., 3.));
        assert!((reflected[0] - expected).abs() < 2e-6);
        let n = plan.required_workspace(shape)?;
        let plan = plan.boundaries([
            Boundary::Periodic,
            Boundary::default(),
            Boundary::Constant(13.),
        ]);
        assert_eq!(plan.required_workspace(shape)?, n);
        let mut actual = [0.; 6];
        plan.convolve(input, ViewMut::new(&mut actual, shape)?)?;
        for (i, &value) in actual.iter().enumerate() {
            let at = |j: usize| mix(pixels[(j + 3) % 6], pixels[j], pixels[(j + 3) % 6]);
            let x = i % 3;
            // Each pass extends its own input with the configured constant.
            let expected = mix(
                if x == 0 { 13. } else { at(i - 1) },
                at(i),
                if x == 2 { 13. } else { at(i + 1) },
            );
            assert!((value - expected).abs() < 2e-6);
        }
        let mut other = [0f64; 6];
        plan.convolve_windowed(split, &mut vec![0.; n], ViewMut::new(&mut other, shape)?)?;
        assert_eq!(actual.map(f64::to_bits), other.map(f64::to_bits));
        let plan = plan.boundary(Boundary::Reflect);
        plan.convolve(input, ViewMut::new(&mut other, shape)?)?;
        assert_eq!(reflected, other);
    }
    assert!(matches!(
        Gaussian::new([1.; 3])?
            .boundary(Boundary::Constant(f64::NAN))
            .convolve(input, ViewMut::new(&mut [0.; 6], shape)?),
        Err(ImageError::Kernel)
    ));
    Ok(())
}

#[test]
fn gaussian_applies_each_fill_to_the_current_pass() -> Result<(), ImageError> {
    let shape = Shape::new([1; 3])?;
    let src = View::new(&[2f64], shape)?;
    // Radius two reaches outside on both sides for every pair of taps.
    let center = 1. / (1. + 2. * ((-0.5f64).exp() + (-2f64).exp()));
    let step = |v, fill| center * v + (1. - center) * fill;
    for (numerics, expected) in [
        (
            GaussianNumerics::COMPACT_F32,
            step(step(step(2., 0.), 7.), 7.),
        ),
        (
            GaussianNumerics::FOUR_SIGMA_F64,
            step(step(step(2., 7.), 7.), 0.),
        ),
    ] {
        let plan = Gaussian::with_options([1.; 3], Some([2; 3]), numerics)?.boundaries([
            Boundary::Constant(7.),
            Boundary::Constant(7.),
            Boundary::default(),
        ]);
        let mut dense = [0.];
        let mut window = [0.];
        plan.convolve(src, ViewMut::new(&mut dense, shape)?)?;
        plan.convolve_windowed(
            Window::whole(&[2f64], shape)?,
            &mut [0.; 2],
            ViewMut::new(&mut window, shape)?,
        )?;
        assert!((dense[0] - expected).abs() < 2e-6);
        assert_eq!(dense, window);
    }
    Ok(())
}
