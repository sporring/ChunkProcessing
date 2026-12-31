use chunkprocessing::{fft::*, resampling::*, Affine2, ImageError, Shape, View, ViewMut, Window};
#[path = "../../../tests/support/allocations.rs"]
mod allocations;
type R = Result<(), ImageError>;

#[test]
fn resize_and_crop_across_columns() -> R {
    let input = Shape::new([2, 3])?;
    let left = View::new(&[0., 4.], Shape::new([2, 1])?)?;
    let right = View::strided(&[2., 4., -1., 6., 8.], Shape::new([2, 2])?, [3, 1])?.at([0, 1])?;
    let parts = [left, right];
    let split = Window::slabs(input, 1, &parts)?;
    let output = Shape::new([3, 5])?;
    let mut data = [-1.; 16];
    let before = allocations::count();
    resize_windowed_into(
        split,
        output,
        Interpolation::Linear,
        ViewMut::new(&mut data, output)?,
    )?;
    assert_eq!(
        data,
        [0., 1., 2., 3., 4., 2., 3., 4., 5., 6., 4., 5., 6., 7., 8., -1.]
    );
    let roi = Shape::new([2, 2])?;
    crop_windowed_into(split, [0, 0], ViewMut::new(&mut data, roi)?)?;
    assert_eq!(data[..4], [0., 2., 4., 6.]);
    let src = View::new(&[0., 2., 4., 4., 6., 8.], input)?;
    crop_into(src, [0, 1], ViewMut::new(&mut data, roi)?)?;
    assert_eq!(data[..4], [2., 4., 6., 8.]);
    resize_windowed_into(
        split,
        output,
        Interpolation::Nearest,
        ViewMut::new(&mut data, roi)?.at([1, 1])?,
    )?;
    assert_eq!(data[..4], [6.; 4]);
    assert_eq!(
        resize_windowed_into(
            Window::singleton(input, right)?,
            output,
            Interpolation::Linear,
            ViewMut::new(&mut data, roi)?.at([1, 1])?
        ),
        Err(ImageError::Coverage)
    );
    assert_eq!(data[..4], [6.; 4]);
    resize_into(
        src,
        Interpolation::Linear,
        ViewMut::new(&mut data, Shape::new([1, 5])?)?,
    )?;
    assert_eq!(data[..5], [0., 1., 2., 3., 4.]);
    assert_eq!(before, allocations::count());
    Ok(())
}

#[test]
fn mapped_sampling_and_splines() -> R {
    let s = Shape::new([2, 3])?;
    let a = [0., 2., 4., 4., 6., 8.];
    let src = View::new(&a, s)?;
    let options = Options {
        interpolation: Interpolation::Linear,
        exterior: Exterior::Constant,
        fill: -1.,
    };
    let mut out = [9f64; 6];
    let before = allocations::count();
    resample_into(
        src,
        Affine2::translate([0.5, 0.]).into(),
        options,
        ViewMut::new(&mut out, s)?,
    )?;
    assert_eq!(out, [1., 3., -1., 5., 7., -1.]);
    let channel = [0., 9., 2., 9., 4., 9., 4., 9., 6., 9., 8.];
    resample_strided_into(
        &channel,
        s,
        [6, 2],
        Mapping::Points(None, &[0.5, 1.], &[0.5, 2.]),
        options,
        ViewMut::new(&mut out, Shape::new([1, 2])?)?,
    )?;
    assert_eq!(out[..2], [3., 8.]);
    for invalid in [
        Mapping::Points(Some(&[0.; 6]), &[0.; 6], &[0.; 6]),
        chunkprocessing::Affine3::translate([0., 0., 1.]).into(),
    ] {
        assert_eq!(
            resample_into(src, invalid, options, ViewMut::new(&mut out, s)?),
            Err(ImageError::Axis)
        );
        assert_eq!(out, [3., 8., -1., 5., 7., -1.]);
    }
    assert_eq!(before, allocations::count());
    let zoom = Mapping::Zoom { grid: false };
    let invalid = Spline {
        rank: 3,
        order: 3,
        exterior: Exterior::Constant,
        fill: 0.,
    };
    out.fill(77.);
    assert_eq!(
        invalid.resample_with_workspace_into(src, zoom, &mut [0.; 6], ViewMut::new(&mut out, s)?),
        Err(ImageError::Rank)
    );
    assert_eq!(out, [77.; 6]);
    for exterior in [
        Exterior::Constant,
        Exterior::Nearest,
        Exterior::GridConstant,
    ] {
        for order in 2..=5 {
            let spline = Spline {
                rank: 2,
                order,
                exterior,
                fill: -1.,
            };
            let n = spline.required_workspace(s)?;
            assert_eq!(
                n,
                if exterior == Exterior::Constant {
                    6
                } else {
                    26 * 27
                }
            );
            let mut work = vec![0.; n];
            out.fill(-7.);
            let before = allocations::count();
            assert_eq!(
                spline.resample_with_workspace_into(
                    src,
                    zoom,
                    &mut work[..n - 1],
                    ViewMut::new(&mut out, s)?
                ),
                Err(ImageError::Workspace)
            );
            assert_eq!(out, [-7.; 6]);
            spline.resample_strided_with_workspace_into(
                &channel,
                s,
                [6, 2],
                zoom,
                &mut work,
                ViewMut::new(&mut out, s)?,
            )?;
            assert_eq!(before, allocations::count());
            for (x, y) in out.iter().zip(a) {
                assert!((x - y).abs() < 1e-10);
            }
            spline.resample_into(src, zoom, ViewMut::new(&mut out, s)?)?;
            for (x, y) in out.iter().zip(a) {
                assert!((x - y).abs() < 1e-10);
            }
            assert_eq!(
                Spline { rank: 3, ..spline }.required_workspace(s),
                Err(ImageError::Rank)
            );
        }
    }
    Ok(())
}

#[test]
fn center_plane_spectrum() -> R {
    let s = Shape::new([2, 3])?;
    let x = [0., 1., 2., 3., 4., 5.].map(Complex32::from);
    let mut y = x;
    shift_into(View::new(&x, s)?, ViewMut::new(&mut y, s)?)?;
    assert_eq!(y.map(|v| v.re), [5., 3., 4., 2., 0., 1.]);
    Ok(())
}

#[cfg(feature = "fft")]
#[test]
fn planar_fft_against_direct_sums() -> R {
    for (h, w) in [(1, 5), (3, 1), (3, 4), (2, 5)] {
        let s = Shape::new([h as u64, w as u64])?;
        let k = w / 2 + 1;
        let half = Shape::new([h as u64, k as u64])?;
        let a: Vec<_> = (0..w * h).map(|i| (i % 7) as f32 - 2.).collect();
        let mut x = a.clone();
        let complex: Vec<_> = a.iter().copied().map(Complex32::from).collect();
        let mut full = complex.clone();
        let mut y = vec![Complex32::default(); h * k];
        forward_into(View::new(&complex, s)?, ViewMut::new(&mut full, s)?)?;
        forward_real_into(View::new(&a, s)?, ViewMut::new(&mut y, half)?)?;
        for (i, v) in full.iter().enumerate() {
            let mut exact = Complex64::default();
            for (j, &val) in a.iter().enumerate() {
                let phase = -std::f64::consts::TAU
                    * ((i / w * (j / w)) as f64 / h as f64 + (i % w * (j % w)) as f64 / w as f64);
                exact += Complex64::from_polar(val.into(), phase);
            }
            let check = |u: Complex32| {
                assert!((Complex64::new(u.re.into(), u.im.into()) - exact).norm() < 2e-5)
            };
            check(*v);
            if i % w < k {
                check(y[i / w * k + i % w]);
            }
        }
        let mut tmp = full.clone();
        inverse_into(View::new(&full, s)?, ViewMut::new(&mut tmp, s)?)?;
        for (&v, &expected) in tmp.iter().zip(&complex) {
            assert!((v - expected).norm() < 2e-5);
        }
        forward_in_place(ViewMut::new(&mut tmp, s)?)?;
        inverse_in_place(ViewMut::new(&mut tmp, s)?)?;
        for (&v, &expected) in tmp.iter().zip(&complex) {
            assert!((v - expected).norm() < 2e-5);
        }
        x.fill(77.);
        inverse_real_into(View::new(&y, half)?, ViewMut::new(&mut x, s)?)?;
        let verify = |x: &[f32]| {
            for (v, u) in x.iter().zip(&a) {
                assert!((v - u).abs() < 2e-5);
            }
        };
        verify(&x);
        let plan = Plan::real(s)?;
        let mut work = vec![Complex32::default(); plan.forward_work_len()];
        let mut row = vec![0.; w];
        let mut target = vec![Complex32::default(); h * k];
        let before = allocations::count();
        plan.forward_real_into(&a, &mut row, &mut work, &mut target)?;
        assert_eq!(allocations::count(), before);
        assert_eq!(target, y);
        x.copy_from_slice(&a);
        forward_real_destructive_into(ViewMut::new(&mut x, s)?, ViewMut::new(&mut target, half)?)?;
        assert_eq!(target, y);
        inverse_real_destructive_into(ViewMut::new(&mut target, half)?, ViewMut::new(&mut x, s)?)?;
        verify(&x);
        let wrong = Shape::new([1, 1])?;
        assert_eq!(
            forward_real_into(View::new(&a, s)?, ViewMut::new(&mut target, wrong)?),
            Err(ImageError::Layout)
        );
    }
    Ok(())
}

#[test]
fn spatial_operations_reject_unsupported_ranks_before_writes() -> R {
    let line = Shape::new([2])?;
    let src = View::new(&[1u8, 2], line)?;
    let mut dst = [99; 2];
    assert_eq!(
        resize_into(src, Interpolation::Linear, ViewMut::new(&mut dst, line)?),
        Err(ImageError::Rank)
    );
    assert_eq!(
        crop_into(src, [0], ViewMut::new(&mut dst, line)?),
        Err(ImageError::Rank)
    );
    assert_eq!(
        chunkprocessing::morphology::fill_holes(src, 1, 1, ViewMut::new(&mut dst, line)?),
        Err(ImageError::Rank)
    );
    assert_eq!(dst, [99; 2]);
    let stack = Shape::new([1, 1, 1, 2])?;
    let mut bins = [Complex32::from(5.); 2];
    assert_eq!(
        shift_into(
            View::new(&[Complex32::default(); 2], stack)?,
            ViewMut::new(&mut bins, stack)?
        ),
        Err(ImageError::Rank)
    );
    assert_eq!(bins, [Complex32::from(5.); 2]);
    Ok(())
}
