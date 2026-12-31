use chunkprocessing::{
    derivatives::*,
    geometry::{CriticalKind, CriticalPoint2},
    morphology::{Neighborhood, Rectangle},
    *,
};
#[path = "../../../tests/support/allocations.rs"]
mod allocations;
type R = Result<(), ImageError>;
fn near(a: f32, b: f32) {
    assert!((a - b).abs() <= 2e-5 * (1. + b.abs()), "{a} versus {b}");
}

#[test]
fn vectors_are_xy() -> R {
    let v = Vector2([[3., 0.], [4., -1.]]);
    let mut dst = Vector2([[0.; 2]; 2]);
    let mut out = [0.; 2];
    let a = allocations::count();
    v.as_slices().magnitude_into(&mut out)?;
    assert_eq!(out, [5., 1.]);
    v.as_slices().dot_into(Vector2([1., 2.]), &mut out)?;
    assert_eq!(out, [11., -2.]);
    v.as_slices()
        .project_into(Matrix2([[0., -1.], [1., 0.]]), dst.as_mut_slices())?;
    assert_eq!(dst.0, [[-4., 1.], [3., 0.]]);
    assert_eq!(allocations::count(), a);
    assert_eq!(
        Vector2([&[1.][..], &[2., 3.][..]]).magnitude_into(&mut out),
        Err(ImageError::Buffer)
    );
    assert_eq!(out, [11., -2.]);
    Ok(())
}

#[test]
fn filters_share_rank_without_z_votes() -> R {
    let s = Shape::new([5, 7])?;
    let a: [f32; 35] = std::array::from_fn(|i| i as f32);
    let src = View::new(&a, s)?;
    let mut out = [99.; 36];
    let k = View::new(&[1., 2., 3.], Shape::new([1, 3])?)?;
    convolve_into(src, k, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out[17], 100.);
    correlate_into(src, k, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out[17], 104.);
    let g = Gaussian::new([1., 1.])?;
    let b = convolution::Box::new([1, 1])?;
    let sep = Kernel::separable([&[1., 2., 3.][..], &[1.][..]])?;
    let fixed = Kernel::new(k)?;
    let mut tmp = [0.; 35];
    let ones = View::new(&[1.; 35], s)?;
    assert_eq!(g.required_workspace(s)?, 35);
    assert_eq!(sep.required_workspace(s)?, 35);
    let before = allocations::count();
    fixed.convolve_with_workspace(src, &mut [], ViewMut::new(&mut out, s)?)?;
    assert_eq!(out[17], 100.);
    sep.convolve_with_workspace(src, &mut tmp, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out[17], 100.);
    g.convolve_with_workspace(ones, &mut tmp, ViewMut::new(&mut out, s)?)?;
    // The radius-four support extends outside the 5x7 image even at its center.
    let mass = |r: i32| {
        (-r..=r)
            .map(|i| (-0.5 * f64::from(i * i)).exp())
            .sum::<f64>()
    };
    near(out[17], (mass(2) * mass(3) / mass(4).powi(2)) as f32);
    b.convolve_with_workspace(ones, &mut tmp, ViewMut::new(&mut out, s)?)?;
    near(out[17], 1.);
    median::median_with_workspace_into(src, 1, &mut tmp, ViewMut::new(&mut out, s)?)?;
    assert_eq!((out[0], out[17], out[35]), (0., 17., 99.));
    assert_eq!(before, allocations::count());
    maximum_into(src, [true; 2], ViewMut::new(&mut out, s)?)?;
    assert_eq!(out[17], 25.);
    minimum_into(src, [true; 2], ViewMut::new(&mut out, s)?)?;
    assert_eq!(out[17], 9.);
    let prev = out;
    assert!(Gaussian::new([1.; 3])?
        .convolve(src, ViewMut::new(&mut out, s)?)
        .is_err());
    assert!(convolve_axis_into(src, Axis::Z, &[1., 2., 1.], ViewMut::new(&mut out, s)?).is_err());
    assert_eq!(prev, out);
    Ok(())
}

#[test]
fn disk_rectangle_and_packed_masks() -> R {
    let s = Shape::new([5, 5])?;
    let mut impulse = [0u8; 25];
    impulse[12] = 1;
    let src = View::new(&impulse, s)?;
    let mut out = [4u8; 25];
    let ball = Ball::new(1)?;
    ball.dilate(src, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out.iter().sum::<u8>(), 5);
    ball.erode(View::new(&[1; 25], s)?, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out.iter().sum::<u8>(), 9);
    let rect = Rectangle {
        size: [3, 3],
        anchor: [1, 1],
        boundary: Boundary::Constant(0),
    };
    rect.dilate(src, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out.iter().sum::<u8>(), 9);
    let fp = Neighborhood {
        offsets: &[[0, 0], [0, 1]],
        boundary: Boundary::Nearest,
    };
    fp.dilate(src, ViewMut::new(&mut out, s)?)?;
    assert_eq!(&out[11..15], &[0, 1, 1, 0]);
    let mut packed = [0; 5];
    ball.apply_packed(
        BinaryView::packed(&[0, 0, 4, 0, 0], s)?,
        BinaryFilter::Dilate,
        BinaryViewMut::packed(&mut packed, s)?,
    )?;
    assert_eq!(packed, [0, 4, 14, 4, 0]);
    Ok(())
}

#[test]
fn derivatives_respect_rank_and_tiling() -> R {
    let s = Shape::new([7, 9])?;
    let a: [f32; 63] = std::array::from_fn(|i| {
        let x = (i % 9) as f32;
        let y = (i / 9) as f32;
        x * x + 3. * x * y + 2. * y * y
    });
    let src = View::new(&a, s)?;
    let mut out = [0.; 63];
    let mut fields = [[0.; 63]; 3];
    let [x, y, _] = fields.each_mut().map(|d| ViewMut::new(d, s));
    gradient_into(src, Boundary::Nearest, Vector2([x?, y?]))?;
    assert_eq!([fields[0][31], fields[1][31]], [17., 24.]);
    let [xx, xy, yy] = fields.each_mut().map(|d| ViewMut::new(d, s));
    hessian_into(
        src,
        Boundary::Nearest,
        SymmetricMatrix2::from_array([xx?, xy?, yy?]),
    )?;
    assert_eq!(fields.map(|v| v[31]), [2., 3., 4.]);
    laplacian_into(src, Boundary::Nearest, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out[31], 6.);
    let parts = [
        View::new(&a[..27], Shape::new([3, 9])?)?,
        View::new(&a[27..], Shape::new([4, 9])?)?.at([3, 0])?,
    ];
    let window = Window::slabs(s, 0, &parts)?;
    let mut tiled = [0.; 63];
    laplacian_windowed_into(window, Boundary::Nearest, ViewMut::new(&mut tiled, s)?)?;
    assert_eq!(out, tiled);
    let mut guard = [-1.; 63];
    assert_eq!(
        laplacian_windowed_into(
            Window::singleton(s, parts[0])?,
            Boundary::Nearest,
            ViewMut::new(&mut guard, s)?
        ),
        Err(ImageError::Coverage)
    );
    assert_eq!(guard, [-1.; 63]);
    partial_into(src, 1, 1, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out[31], 17.);
    assert_eq!(
        partial_into(src, 2, 1, ViewMut::new(&mut out, s)?),
        Err(ImageError::Axis)
    );
    let ramp: [f32; 63] = std::array::from_fn(|i| (i % 9) as f32);
    let src = View::new(&ramp, s)?;
    sobel_into(src, ViewMut::new(&mut out, s)?)?;
    near(out[31], 2.);
    GaussianPartial::new([1.; 2], [0, 1])?
        .with_radius([1; 2])
        .convolve(src, ViewMut::new(&mut out, s)?)?;
    near(out[31], 2. * (-0.5f32).exp() / (1. + 2. * (-0.5f32).exp()));
    Ok(())
}

#[test]
fn tensor_and_responses_are_planar() -> R {
    let s = Shape::new([11, 13])?;
    let a: [f32; 143] = std::array::from_fn(|i| (2 * (i % 13) + 3 * (i / 13)) as f32);
    let mut dst = [[0.; 143]; 3];
    for option in [None, Some((1., 1))] {
        let [xx, xy, yy] = dst.each_mut().map(|d| ViewMut::new(d, s));
        structure_tensor_into(
            View::new(&a, s)?,
            option,
            option,
            SymmetricMatrix2::from_array([xx?, xy?, yy?]),
        )?;
        for (v, t) in dst.iter().zip([4., 6., 9.]) {
            near(v[71], t);
        }
    }
    let m = SymmetricMatrix2::from_array([[3., 0.], [1., 0.], [2., 0.]]);
    let mut scores = [0.; 2];
    harris_response2_into(m.as_slices(), 0.04, &mut scores)?;
    assert_eq!(scores, [4., 0.]);
    forstner_response2_into(m.as_slices(), &mut scores)?;
    assert_eq!(scores, [1., 0.]);
    Ok(())
}

#[test]
fn subpixel_stationary_points_and_batches() -> R {
    let shape = Shape::new([7, 8])?;
    for (x, y) in [(2.25, 3.75), (2.75, 3.25), (2.5, 3.5), (2., 3.), (6., 5.)] {
        for (ax, ay, kind) in [
            (1., 2., CriticalKind::Minimum),
            (-1., -2., CriticalKind::Maximum),
            (1., -2., CriticalKind::Saddle),
        ] {
            let data: [f64; 56] = std::array::from_fn(|i| {
                ax * ((i % 8) as f64 - x).powi(2) + ay * ((i / 8) as f64 - y).powi(2)
            });
            let src = View::new(&data, shape)?;
            let hits = src.extrema()?;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].kind, kind);
            assert!((hits[0].position.x - x).hypot(hits[0].position.y - y) < 1e-11);
            assert_eq!(
                src.hessian_at(Point2 { x, y })?.into_array(),
                [2. * ax, 0., 2. * ay]
            );
            let mut result = [CriticalPoint2::default(); 2];
            let before = allocations::count();
            let batch = src.extrema_into(0, &mut result)?;
            assert_eq!(batch.written, 1);
            assert_eq!(result[0], hits[0]);
            assert_eq!(allocations::count(), before);
        }
    }
    assert!(View::new(&[0.; 56], shape)?.extrema()?.is_empty());
    Ok(())
}

#[test]
fn planar_strict_and_scale_extrema() -> R {
    let s = Shape::new([5, 7])?;
    let mut data = [0f32; 35];
    data[9] = 5.;
    data[25] = -6.;
    let src = View::new(&data, s)?;
    let hits = src.fast_extrema(CriticalKind::Unknown, 5.)?;
    assert_eq!(hits, [Point2 { x: 2, y: 1 }, Point2 { x: 4, y: 3 }]);
    let mut buf = [Point2 { x: 9, y: 9 }];
    let first = src.fast_extrema_into(CriticalKind::Unknown, 5., 0, &mut buf)?;
    assert_eq!(buf[0], hits[0]);
    src.fast_extrema_into(
        CriticalKind::Unknown,
        5.,
        first.next_cell.unwrap(),
        &mut buf,
    )?;
    assert_eq!(buf[0], hits[1]);
    let mut upper = [0.; 35];
    upper[10] = 5.;
    assert_eq!(
        src.scale_extrema(None, Some(View::new(&upper, s)?), 1.)?,
        hits[1..]
    );
    assert!(src.scale_extrema(None, None, 0.).is_err());
    Ok(())
}

#[test]
fn tensor_grid_agrees_with_independent_separable_passes() -> R {
    let s = Shape::new([11, 13])?;
    let data: [f32; 143] = std::array::from_fn(|i| ((17 * i + 5 * i * i) % 101) as f32);
    let src = View::new(&data, s)?;
    let mut tiles = vec![];
    for y in [0, 6] {
        for x in [0, 7] {
            let mut pixels = vec![];
            for j in y..(y + 6).min(11) {
                pixels.extend_from_slice(&data[j * 13 + x..j * 13 + (x + 7).min(13)]);
            }
            tiles.push((pixels, [y as u64, x as u64]));
        }
    }
    let views = tiles
        .iter()
        .map(|(buf, [y, x])| {
            View::new(buf, Shape::new([(11 - y).min(6), (13 - x).min(7)])?)?.at([*y, *x])
        })
        .collect::<Result<Vec<_>, ImageError>>()?;
    let grid = Window::grid(s, Shape::new([6, 7])?, &views)?;
    for (ra, rb) in [(0, 0), (2, 0), (0, 3), (1, 2), (12, 14)] {
        let option = |r| (r != 0).then_some((1.3, r));
        let plan = StructureTensor::new(option(ra), option(rb))?;
        let smooth = |a: &[f32], r| -> Result<[f32; 143], ImageError> {
            let mut out = [0.; 143];
            Gaussian::with_options(
                [if r == 0 { 0. } else { 1.3 }; 2],
                Some([r; 2]),
                GaussianNumerics::COMPACT_F32,
            )?
            .convolve(View::new(a, s)?, ViewMut::new(&mut out, s)?)?;
            Ok(out)
        };
        let a = smooth(&data, ra)?;
        let mut g = [[0.; 143]; 2];
        for (axis, d) in g.iter_mut().enumerate() {
            partial_into(View::new(&a, s)?, 1 - axis, 1, ViewMut::new(d, s)?)?;
        }
        let mut reference = [[0.; 143]; 3];
        for (d, (i, j)) in reference.iter_mut().zip([(0, 0), (0, 1), (1, 1)]) {
            *d = smooth(&std::array::from_fn::<_, 143, _>(|k| g[i][k] * g[j][k]), rb)?;
        }
        let mut all = [[0.; 143]; 3];
        let [a, b, c] = all.each_mut().map(|v| ViewMut::new(v, s));
        plan.apply(src, SymmetricMatrix2::from_array([a?, b?, c?]))?;
        for (x, y) in all.iter().flatten().zip(reference.iter().flatten()) {
            near(*x, *y);
        }
        for (origin, size) in [([0, 0], [11, 13]), ([4, 3], [6, 9]), ([10, 12], [1, 1])] {
            let shape = Shape::new(size)?;
            let region = Region::new(origin, shape)?;
            let n = plan.required_workspace(s, region)?;
            let mut work = vec![0.; n];
            let mut tile = [[123.; 143]; 3];
            for valid in [false, true] {
                let [a, b, c] = tile.each_mut().map(|v| ViewMut::new(v, shape)?.at(origin));
                let before = allocations::count();
                let result = plan.apply_windowed(
                    grid,
                    &mut work[..if valid { n } else { n - 1 }],
                    SymmetricMatrix2::from_array([a?, b?, c?]),
                );
                assert_eq!(allocations::count(), before);
                if !valid {
                    assert_eq!(result, Err(ImageError::Workspace));
                    assert_eq!(tile, [[123.; 143]; 3]);
                    continue;
                }
                result?;
                for (expected, actual) in all.iter().zip(tile) {
                    for i in 0..size[0] {
                        for j in 0..size[1] {
                            assert_eq!(
                                expected[((origin[0] + i) * 13 + origin[1] + j) as usize],
                                actual[(i * size[1] + j) as usize]
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn planar_filters_reject_missing_support_and_do_not_mix_depth() -> R {
    let s = Shape::new([3, 5])?;
    let src = View::new(&[1.; 15], s)?;
    let mut dst = [9.; 15];
    let g = Gaussian::new([1., 1.])?.boundary(Boundary::Nearest);
    convolution::gaussian_lines_into(src, &g, [1, 0], ViewMut::new(&mut dst, s)?)?;
    near(dst[0], 1.);
    let p = GaussianPartial::new([1.; 2], [0; 2])?.boundary(Boundary::Nearest);
    convolution::gaussian_propagate_into(src, &p, ViewMut::new(&mut dst, s)?)?;
    near(dst[0], 1.);
    laplacian_into(src, Boundary::Nearest, ViewMut::new(&mut dst, s)?)?;
    assert_eq!(dst, [0.; 15]);
    let volume = Shape::new([1, 3, 5])?;
    laplacian_into(
        View::new(&[1.; 15], volume)?,
        Boundary::Nearest,
        ViewMut::new(&mut dst, volume)?,
    )?;
    assert_eq!(dst, [-2.; 15]);
    let mut mask = [0; 15];
    Ball::new(1)?.erode(
        View::new(&[1u8; 15], volume)?,
        ViewMut::new(&mut mask, volume)?,
    )?;
    assert_eq!(mask, [0; 15]);
    let plan = GaussianPartial::new([0., 1.], [0, 1])?
        .axis_order([1, 0])?
        .with_radius([0, 1]);
    let mut work = vec![0.; plan.required_integer_workspace(s)?];
    let mut out = [0i16; 15];
    let edge = View::new(&[9i16, 6, 3, 0, -3, 9, 6, 3, 0, -3, 9, 6, 3, 0, -3], s)?;
    plan.convolve_integer_with_workspace(edge, &mut work, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out[7], -2);
    Ok(())
}

#[test]
fn padded_xy_and_seam_stencils() -> R {
    let s = Shape::new([4, 5])?;
    let mut pixels = [-1000.; 28];
    for y in 0..4 {
        for x in 0..5 {
            pixels[y * 7 + x] = (y * 5 + x) as f32;
        }
    }
    let src = View::strided(&pixels, s, [7, 1])?;
    let k = View::strided(
        &[1., 2., 3., 100., 4., 5., 6., 100., 7., 8., 9.],
        Shape::new([3, 3])?,
        [4, 1],
    )?;
    let mut out = [-20.; 28];
    convolve_into(src, k, ViewMut::strided(&mut out, s, [7, 1])?)?;
    assert_eq!(
        out[8],
        1. * 12. + 2. * 11. + 3. * 10. + 4. * 7. + 5. * 6. + 6. * 5. + 7. * 2. + 8.
    );
    for row in out.as_chunks::<7>().0 {
        assert_eq!(&row[5..], &[-20., -20.]);
    }
    let parts = [
        View::strided(&pixels, Shape::new([4, 2])?, [7, 1])?,
        View::strided(&pixels[2..], Shape::new([4, 3])?, [7, 1])?.at([0, 2])?,
    ];
    let window = Window::slabs(s, 1, &parts)?;
    for boundary in [
        Boundary::Periodic,
        Boundary::Reflect,
        Boundary::Mirror,
        Boundary::Nearest,
        Boundary::Constant(-2.),
    ] {
        let mut xx = [0.; 20];
        let mut xy = [0.; 20];
        let mut yy = [0.; 20];
        hessian_windowed_into(
            window,
            boundary,
            SymmetricMatrix2::from_array([
                ViewMut::new(&mut xx, s)?,
                ViewMut::new(&mut xy, s)?,
                ViewMut::new(&mut yy, s)?,
            ]),
        )?;
        let get = |y: i128, x: i128| {
            boundary
                .map(y, 4)
                .zip(boundary.map(x, 5))
                .map_or(-2., |(y, x)| (y * 5 + x) as f32)
        };
        for i in 0..20 {
            let x = (i % 5) as i128;
            let y = (i / 5) as i128;
            assert_eq!(xx[i], get(y, x - 1) - 2. * get(y, x) + get(y, x + 1));
            assert_eq!(yy[i], get(y - 1, x) - 2. * get(y, x) + get(y + 1, x));
            assert_eq!(
                xy[i],
                (get(y + 1, x + 1) - get(y + 1, x - 1) - get(y - 1, x + 1) + get(y - 1, x - 1))
                    / 4.
            );
        }
    }
    let mut sobel = [0.; 20];
    sobel_windowed_into(window, ViewMut::new(&mut sobel, s)?)?;
    near(sobel[7], 104f32.sqrt());
    Ok(())
}

#[test]
fn planar_masks_across_word_boundaries_and_compound_filters() -> R {
    let s = Shape::new([9, 65])?;
    let data: [u8; 585] = std::array::from_fn(|i| u8::from((i * 37 + i / 6) % 13 < 7));
    let mut bits = [0; 18];
    BinaryView::bytes(&data, s)?.copy_into(BinaryViewMut::packed(&mut bits, s)?)?;
    for b in [Ball::new(1)?, Ball::new(2)?.approximate()] {
        let mut bytes = [0; 585];
        let mut packed = [0; 18];
        b.close(View::new(&data, s)?, ViewMut::new(&mut bytes, s)?)?;
        let mut work = vec![0; b.packed_workspace_len(BinaryFilter::Close, s)?];
        let before = allocations::count();
        b.apply_packed_with_workspace(
            BinaryView::packed(&bits, s)?,
            BinaryFilter::Close,
            &mut work,
            BinaryViewMut::packed(&mut packed, s)?,
        )?;
        assert_eq!(before, allocations::count());
        let mut decoded = [0; 585];
        BinaryView::packed(&packed, s)?.copy_into(BinaryViewMut::bytes(&mut decoded, s)?)?;
        assert_eq!(bytes, decoded);
        for row in packed.chunks(2) {
            assert!(row[1] <= 1);
        }
    }
    let s = Shape::new([1, 4])?;
    let src = View::new(&[2u8, 7, 1, 5], s)?;
    let mut dst = [0; 4];
    let fp = Neighborhood {
        offsets: &[[0, -1], [0, 0], [0, 1]],
        boundary: Boundary::Nearest,
    };
    fp.median(src, ViewMut::new(&mut dst, s)?)?;
    assert_eq!(dst, [2, 2, 5, 5]);
    fp.structured(
        src,
        morphology::Operation::Minimum,
        &[0., 0., 1.],
        ViewMut::new(&mut dst, s)?,
    )?;
    assert_eq!(dst, [2, 0, 1, 1]);
    Ok(())
}

#[test]
fn invalid_rank_and_nonfinite_subpixel_input() -> R {
    let s = Shape::new([6, 7])?;
    let mut data = [0.; 42];
    data[18] = f64::NAN;
    let src = View::new(&data, s)?;
    assert_eq!(src.extrema(), Err(ImageError::Kernel));
    assert_eq!(
        src.extrema_into(0, &mut [CriticalPoint2::default()]),
        Err(ImageError::Buffer)
    );
    assert_eq!(
        src.hessian_at(Point2 { x: 0., y: 1. }),
        Err(ImageError::Bounds)
    );
    assert!(Gaussian::new([1.; 4]).is_err());
    assert!(convolution::Box::new([1; 1]).is_err());
    let mut out = [77.; 42];
    let dst = ViewMut::new(&mut out, s)?;
    assert_eq!(
        Partial::new(Axis::Z, 2)?.convolve(View::new(&[0.; 42], s)?, dst),
        Err(ImageError::Axis)
    );
    assert_eq!(out, [77.; 42]);
    Ok(())
}

#[test]
fn tensor_storage_stabilizes_with_height_and_checks_clipped_support() -> R {
    let plan = StructureTensor::new(Some((1., 2)), Some((1., 3)))?;
    for height in [10, 100, 1000000] {
        let shape = Shape::new([height, 64])?;
        assert_eq!(
            plan.required_workspace(shape, Region::new([0, 0], shape)?)?,
            (5 + 3 + 1 + 3 * 7) * 64
        );
    }
    let s = Shape::new([20, 22])?;
    let data = [1.; 440];
    let needed = Shape::new([14, 15])?;
    let tile = Shape::new([2, 3])?;
    let origin = [8, 9];
    let mut work = vec![0.; plan.required_workspace(s, Region::new(origin, tile)?)?];
    for valid in [false, true] {
        let available = if valid { needed } else { Shape::new([14, 14])? };
        let src = Window::singleton(s, View::new(&data, available)?.at([2, 3])?)?;
        let mut out = [[17.; 6]; 3];
        let [a, b, c] = out.each_mut().map(|v| ViewMut::new(v, tile)?.at(origin));
        let result =
            plan.apply_windowed(src, &mut work, SymmetricMatrix2::from_array([a?, b?, c?]));
        if valid {
            result?;
            assert_eq!(out, [[0.; 6]; 3]);
        } else {
            assert_eq!(result, Err(ImageError::Coverage));
            assert_eq!(out, [[17.; 6]; 3]);
        }
    }
    Ok(())
}
