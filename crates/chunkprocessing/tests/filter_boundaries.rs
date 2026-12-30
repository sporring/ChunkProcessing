use chunkprocessing::{
    convolution::{self, Axis},
    median::*,
    Boundary, Gaussian, ImageError, Kernel, Shape, View, ViewMut, Window,
};

#[test]
fn explicit_edges_and_default() -> Result<(), ImageError> {
    let shape = Shape::new([1, 1, 3])?;
    let src = View::new(&[1f32, 3., 6.], shape)?;
    let taps = [1f32, 2., 4.];
    for (rule, left, right) in [
        (Boundary::default(), 0., 0.),
        (Boundary::Nearest, 1., 6.),
        (Boundary::Reflect, 1., 6.),
        (Boundary::Periodic, 6., 1.),
        (Boundary::Mirror, 3., 3.),
        (Boundary::Constant(10.), 10., 10.),
    ] {
        let kernel = Kernel::axis(Axis::X, &taps)?.boundary(rule);
        let mut out = [0.; 3];
        kernel.convolve(src, ViewMut::new(&mut out, shape)?)?;
        assert_eq!(out, [5. + left * 4., 16., 24. + right]);
        kernel.correlate(src, ViewMut::new(&mut out, shape)?)?;
        assert_eq!(out, [14. + left, 31., 15. + 4. * right]);
        convolution::Box::new([0, 0, 1])?
            .boundary(rule)
            .convolve(src, ViewMut::new(&mut out, shape)?)?;
        assert!((out[0] - (4. + left) / 3.).abs() < 1e-5);
    }
    let one = Shape::new([1; 3])?;
    let mut dst = [1f32];
    Gaussian::new([1.; 3])?.convolve(View::new(&[1.], one)?, ViewMut::new(&mut dst, one)?)?;
    assert!((dst[0] - 0.39894347_f32.powi(3)).abs() < 1e-6);
    Ok(())
}

#[test]
fn all_rules_match_across_a_seam() -> Result<(), ImageError> {
    let shape = Shape::new([5, 2, 3])?;
    let plane = Shape::new([1, 2, 3])?;
    let data: Vec<_> = (0..30).map(|p| p as f32).collect();
    let parts: Vec<_> = data
        .chunks(6)
        .enumerate()
        .map(|(z, p)| View::new(p, plane)?.at([z as u64, 0, 0]))
        .collect::<Result<_, ImageError>>()?;
    let src = Window::slabs(shape, 0, &parts)?;
    let taps = [1., 2., -1.];
    let full: Vec<f32> = (0..27)
        .map(|p| taps[p / 9] * taps[p / 3 % 3] * taps[p % 3])
        .collect();
    for z in [
        Boundary::Periodic,
        Boundary::Reflect,
        Boundary::Nearest,
        Boundary::Mirror,
        Boundary::default(),
        Boundary::Constant(9.),
    ] {
        let rules = [z, Boundary::Mirror, Boundary::Periodic];
        let k = Kernel::new(View::new(&full, Shape::new([3; 3])?)?)?.boundaries(rules);
        let s = Kernel::separable([&taps; 3])?.boundaries(rules);
        let mut work = vec![0.; s.required_workspace(shape)?];
        for flip in [false, true] {
            let mut dense = [0.; 30];
            let mut out = [0.; 30];
            let input = View::new(&data, shape)?;
            let dst = ViewMut::new(&mut dense, shape)?;
            if flip {
                k.convolve(input, dst)?
            } else {
                k.correlate(input, dst)?
            };
            let dst = ViewMut::new(&mut out, shape)?;
            if flip {
                s.convolve_windowed(src, &mut work, dst)?
            } else {
                s.correlate_windowed(src, &mut work, dst)?
            };
            // A nonzero Z fill is applied after XY in the separable kernel.
            if z == Boundary::Constant(9.) {
                assert_eq!(out[6..24], dense[6..24]);
            } else {
                assert_eq!(out, dense);
            }
            for (p, slab) in out.chunks_mut(6).enumerate() {
                let dst = ViewMut::new(slab, plane)?.at([p as u64, 0, 0])?;
                if flip {
                    k.convolve_windowed(src, &mut [], dst)?
                } else {
                    k.correlate_windowed(src, &mut [], dst)?
                };
            }
            assert_eq!(out, dense);
        }
    }
    let window = Window::slabs(shape, 0, &parts[..2])?;
    let mut guard = [-1.; 6];
    let kernel = Kernel::axis(Axis::Z, &taps)?.boundary(Boundary::Periodic);
    assert_eq!(
        kernel.convolve_windowed(window, &mut [], ViewMut::new(&mut guard, plane)?),
        Err(ImageError::Coverage)
    );
    assert_eq!(guard, [-1.; 6]);
    Ok(())
}

#[test]
fn nonzero_rank_votes_are_typed() -> Result<(), ImageError> {
    let shape = Shape::new([6, 6, 6])?;
    macro_rules! check {
        ($t:ty,$v:expr) => {{
            let fill: $t = $v;
            for r in 1..=3 {
                let src = View::new(&[1 as $t; 216], shape)?;
                let mut out = [0 as $t; 216];
                let mut work = vec![0 as $t; median_preferred_scratch_len::<$t>(shape, r)?];
                median_with_boundary_with_workspace_into(
                    src,
                    r,
                    Boundary::Constant(fill),
                    &mut work,
                    ViewMut::new(&mut out, shape)?,
                )?;
                for (i, &sample) in out.iter().enumerate() {
                    let n = [i / 36, i / 6 % 6, i % 6]
                        .iter()
                        .map(|&x| (x + r + 1).min(6) - x.saturating_sub(r))
                        .product::<usize>();
                    assert_eq!(
                        sample,
                        if 2 * n < (2 * r + 1).pow(3) {
                            fill
                        } else {
                            1 as $t
                        }
                    );
                }
            }
        }};
    }
    check!(u16, 50177);
    check!(u8, 221);
    check!(f32, -7.5);
    check!(u64, u64::MAX);
    Ok(())
}

#[test]
fn different_constants_by_axis() -> Result<(), ImageError> {
    use chunkprocessing::GaussianNumerics;
    let shape = Shape::new([1; 3])?;
    let src = View::new(&[1f32], shape)?;
    let rules = [7., 4., 3.].map(Boundary::Constant);
    let mut dst = [0f32];
    let stencil = [1f32; 27];
    Kernel::new(View::new(&stencil, Shape::new([3; 3])?)?)?
        .boundaries(rules)
        .convolve(src, ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(dst[0], 18. * 7. + 6. * 4. + 2. * 3. + 1.);
    for (profile, fills) in [
        (GaussianNumerics::COMPACT_F32, [3., 4., 7.]),
        (GaussianNumerics::FOUR_SIGMA_F64, [7., 4., 3.]),
    ] {
        let g = Gaussian::with_options([1.; 3], Some([1; 3]), profile)?.boundaries(rules);
        let a = (-0.5f64).exp();
        let expected = fills
            .into_iter()
            .fold(1., |x, fill| (x + 2. * a * fill) / (1. + 2. * a));
        g.convolve(src, ViewMut::new(&mut dst, shape)?)?;
        assert!((dst[0] as f64 - expected).abs() < 1e-6);
        let mut work = vec![0f32; g.required_workspace(shape)?];
        g.convolve_windowed(
            Window::whole(&[1f32], shape)?,
            &mut work,
            ViewMut::new(&mut dst, shape)?,
        )?;
        assert!((dst[0] as f64 - expected).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn same_calls_for_uniform_and_custom_weights() -> Result<(), ImageError> {
    let shape = Shape::new([2, 3, 5])?;
    let pixels = std::array::from_fn::<_, 30, _>(|i| (7 * i) as u16);
    let src = View::new(&pixels, shape)?;
    let filter = convolution::Box::new([1; 3])?.boundary(Boundary::Mirror);
    let taps = [1f32 / 3.; 3];
    let custom = Kernel::separable([&taps; 3])?.boundary(Boundary::Mirror);
    let mut dst = [0; 30];
    let mut reference = [0; 30];
    custom.convolve(src, ViewMut::new(&mut reference, shape)?)?;
    filter.convolve(src, ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(dst, reference);
    let mut work = vec![0; filter.required_workspace(shape)?];
    dst.fill(0);
    filter.convolve_with_workspace(src, &mut work, ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(dst, reference);
    Ok(())
}
