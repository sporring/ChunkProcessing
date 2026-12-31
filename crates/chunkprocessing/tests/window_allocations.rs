//! Dedicated test binary so counting allocations never affects library callers.
#[path = "../../../tests/support/fft_reference.rs"]
mod fft_reference;
use chunkprocessing::*;
use fft_reference::FftPlan;
#[path = "../../../tests/support/allocations.rs"]
mod allocations;
use allocations::count;

#[path = "../../../tests/support/views.rs"]
mod views;
use views::{line, line_mut};
#[test]
fn no_heap_in_constructor_or_kernel_loops() {
    let plan = Gaussian::with_options([1.; 3], None, GaussianNumerics::COMPACT_F32)
        .unwrap()
        .boundary(Boundary::default());
    let input = std::hint::black_box([3u16; 24]);
    let mut dst = [0; 24];
    let mut mask = [0; 24];
    let mut work = [0; 32];
    let mut filtered = [0.; 24];
    let mut word_histogram = vec![0u16; 65536];
    let mut byte_histogram = vec![0u8; 16384];
    let mut byte_out = [0u8; 8];
    let before = count();
    for r in 1..=3 {
        median::median_plane_into(
            PlaneWindow::new(Shape::new([3, 2, 4]).unwrap(), 0, &[&[1.25f32; 8][..]; 3]).unwrap(),
            1,
            r,
            &mut [0.; 343],
            ViewMut::new(&mut filtered[..8], Shape::new([2, 4]).unwrap()).unwrap(),
        )
        .unwrap();
        median::median_plane_into(
            PlaneWindow::new(Shape::new([3, 2, 4]).unwrap(), 0, &[&input[..8]; 3]).unwrap(),
            1,
            r,
            &mut word_histogram,
            ViewMut::new(&mut dst[..8], Shape::new([2, 4]).unwrap()).unwrap(),
        )
        .unwrap();
        median::median_plane_into(
            PlaneWindow::new(Shape::new([3, 2, 4]).unwrap(), 0, &[&[7u8; 8][..]; 3]).unwrap(),
            1,
            r,
            &mut byte_histogram,
            ViewMut::new(&mut byte_out, Shape::new([2, 4]).unwrap()).unwrap(),
        )
        .unwrap();
    }
    let s = [3, 2, 4];
    let parts = std::array::from_fn::<_, 3, _>(|i| {
        View::new(&input[i * 8..], Shape::new([1, 2, 4]).unwrap())
            .unwrap()
            .at([i as u64, 0, 0])
            .unwrap()
    });
    let slabs = Window::slabs(Shape::new(s).unwrap(), 0, &parts).unwrap();
    maximum_windowed_into(
        slabs,
        [true; 3],
        ViewMut::new(&mut dst, Shape::new(s).unwrap()).unwrap(),
    )
    .unwrap();
    minimum_windowed_into(
        slabs,
        [true; 3],
        ViewMut::new(&mut dst, Shape::new(s).unwrap()).unwrap(),
    )
    .unwrap();
    slabs
        .compare_into(
            2,
            Comparison::GreaterOrEqual,
            ViewMut::new(&mut mask, Shape::new(s).unwrap()).unwrap(),
        )
        .unwrap();
    resampling::crop_windowed_into(
        slabs,
        [0; 3],
        ViewMut::new(&mut dst, Shape::new(s).unwrap()).unwrap(),
    )
    .unwrap();
    for mode in [
        resampling::Interpolation::Nearest,
        resampling::Interpolation::Linear,
    ] {
        resampling::resize_windowed_into(
            slabs,
            Shape::new([4, 3, 5]).unwrap(),
            mode,
            ViewMut::new(&mut dst, Shape::new(s).unwrap()).unwrap(),
        )
        .unwrap();
    }
    plan.convolve_windowed::<u16>(
        slabs,
        &mut work,
        ViewMut::new(&mut dst, Shape::new(s).unwrap()).unwrap(),
    )
    .unwrap();
    resampling::affine_windowed_into(
        Window::whole(&[1f32; 24], Shape::new(s).unwrap()).unwrap(),
        [[1., 0., 0., 0.5], [0., 1., 0., 0.25], [0., 0., 1., 0.5]],
        0.,
        ViewMut::new(&mut filtered, Shape::new(s).unwrap()).unwrap(),
    )
    .unwrap();
    let grid = Window::grid(
        Shape::new(s).unwrap(),
        Shape::new([1, 2, 4]).unwrap(),
        &parts,
    )
    .unwrap();
    maximum_windowed_into(
        grid,
        [true; 3],
        ViewMut::new(&mut dst, Shape::new(s).unwrap()).unwrap(),
    )
    .unwrap();
    grid.compare_into(
        2,
        Comparison::Greater,
        ViewMut::new(&mut mask, Shape::new(s).unwrap()).unwrap(),
    )
    .unwrap();
    plan.convolve_windowed::<u16>(
        grid,
        &mut work,
        ViewMut::new(&mut dst, Shape::new(s).unwrap()).unwrap(),
    )
    .unwrap();
    convolve_plane_into(
        PlaneWindow::new(
            Shape::new([3, 2, 4]).unwrap(),
            0,
            &[&input[..8], &input[8..16], &input[16..]],
        )
        .unwrap(),
        1,
        View::new(&[0.25; 27], Shape::new([3; 3]).unwrap()).unwrap(),
        &mut dst[..8],
    )
    .unwrap();
    convolve_windowed_into(
        Window::whole(&[1.; 24], Shape::new(s).unwrap()).unwrap(),
        View::new(&[1.; 27], Shape::new([3; 3]).unwrap()).unwrap(),
        ViewMut::new(&mut filtered, Shape::new(s).unwrap()).unwrap(),
    )
    .unwrap();
    std::hint::black_box((&dst, &mask, &filtered));
    assert_eq!(count() - before, 0);
}

#[test]
fn axis_and_reduction_passes_use_caller_storage() {
    use chunkprocessing::statistics::*;
    let input = std::hint::black_box([3f32; 131]);
    let mut dst = [0.; 131];
    let mut counts = [0; 256];
    let mut state = Moments3::default();
    let mut rows = [0.; 9];
    let before = count();
    for axis in [Axis::X, Axis::Y, Axis::Z] {
        convolve_axis_plane_into(
            PlaneWindow::new(Shape::new([1, 1, 131]).unwrap(), 0, &[&input]).unwrap(),
            0,
            axis,
            &[0.25; 63],
            &mut dst,
        )
        .unwrap();
        state.update(Vector3([&input, &input, &dst])).unwrap();
        accumulate_projection(&input, Projection::Square, &mut dst).unwrap();
        let mut stats = Statistics::of(&input);
        let mut converted = [0u16; 131];
        let cast_shape = Shape::new([converted.len() as u64]).unwrap();
        View::new(&input, cast_shape)
            .unwrap()
            .saturating_cast_into(ViewMut::new(&mut converted, cast_shape).unwrap())
            .unwrap();
        let src = View::new(&input, cast_shape).unwrap();
        src.clamp_into([0., 1.], ViewMut::new(&mut dst, cast_shape).unwrap())
            .unwrap();
        src.stretch_into(
            [0., 5.],
            [1., 2.],
            ViewMut::new(&mut dst, cast_shape).unwrap(),
        )
        .unwrap();
        src.stretch_into(
            [0., 5.],
            [1., 2.],
            ViewMut::new(&mut converted, cast_shape).unwrap(),
        )
        .unwrap();
        let mask = BinaryView::packed(&[1, 2, 4], cast_shape).unwrap();
        mask.stretch_into(
            [0., 1.],
            [2., 1.],
            ViewMut::new(&mut dst, cast_shape).unwrap(),
        )
        .unwrap();
        let mut wide = [0u32; 131];
        View::new(&converted, cast_shape)
            .unwrap()
            .stretch_into(
                [0., 5.],
                [1., 2.],
                ViewMut::new(&mut wide, cast_shape).unwrap(),
            )
            .unwrap();
        std::hint::black_box(&wide);
        line(&converted)
            .accumulate_binned_into(&[0., 2.], &mut counts[..2])
            .unwrap();
        std::hint::black_box(Statistics::of(&converted));
        stats.merge(Statistics::of(&dst)).unwrap();
        line(&[1u8, 2, 3]).histogram_into(&mut counts).unwrap();
        merge_counts_into(&[1; 256], &mut counts).unwrap();
        std::hint::black_box((stats, &counts, &dst));
    }
    state.covariance_into(&mut rows).unwrap();
    std::hint::black_box(&rows);
    assert_eq!(count() - before, 0);
}

#[test]
fn planned_operations_do_not_allocate_in_the_kernel() {
    use chunkprocessing::{
        color::map_rgb_into, convolution, derivatives::sobel_windowed_into, linear_algebra::*,
        morphology::*,
    };
    let shape = Shape::new([3, 2, 4]).unwrap();
    let a = std::hint::black_box([1f32; 24]);
    let mask = [1u8; 24];
    let mut dst = [0.; 24];
    let mut components = [[0.; 24]; 6];
    let mut image = [0; 24];
    let mut labels = [0; 24];
    let mut fft = FftPlan::new(Shape::new([3, 2, 4]).unwrap(), 2).unwrap();
    let mut spectrum = [[0.; 2]; 24];
    let mut samples = [fft::Complex32::default(); 24];
    let mut distance = DistanceWorkspace::new(shape, 3, 2).unwrap();
    let tensor = StructureTensor::new(Some((1., 1)), Some((1., 1))).unwrap();
    let src = Window::whole(&a, shape).unwrap();
    let mut work = vec![0.; tensor.required_workspace(shape, src.region()).unwrap()];
    let mut pca = Pca::new(3).unwrap();
    let mut values = [0.; 3];
    let mut rows = [0.; 9];
    let plan = convolution::Box::new([1; 3]).unwrap();
    let before = count();
    for _ in 0..3 {
        types::complex_from_cartesian_into(&[1.; 24], &[0.; 24], &mut samples).unwrap();
        types::complex_from_polar_into(&[1.; 24], &[0.; 24], &mut samples).unwrap();
        fft::component_into(&samples, fft::Component::Magnitude, &mut dst).unwrap();
        for (op, line) in Ball::new(5)
            .unwrap()
            .approximate()
            .passes(BinaryFilter::Close)
        {
            let planes = [&mask[..8]; 3];
            let src = BinaryPlaneWindow::bytes(Shape::new([3, 2, 4]).unwrap(), 0, &planes).unwrap();
            line.apply(
                src,
                op,
                1,
                BinaryViewMut::bytes(&mut image[..8], Shape::new([2, 4]).unwrap()).unwrap(),
            )
            .unwrap();
        }
        let u = Window::whole(&mask, shape).unwrap();
        map_rgb_into(&mask, [&[0; 256]; 3], &mut image).unwrap();
        map_rgb_into(&mask, [&[0; 256], &[1; 256], &[2; 256]], &mut image).unwrap();
        Vector3::<&[f32]>([&a; 3]).magnitude_into(&mut dst).unwrap();
        Vector3::<&[f32]>([&a; 3])
            .squared_magnitude_into(&mut dst)
            .unwrap();
        outer_product3_into(
            Vector3([&a; 3]),
            SymmetricMatrix3::from_array(components.each_mut().map(|a| &mut a[..])),
        )
        .unwrap();
        let t = SymmetricMatrix3::from_array(components.each_ref().map(|p| &p[..]));
        derivatives::harris_response3_into(t, 0.005, &mut dst).unwrap();
        std::hint::black_box(&dst);
        derivatives::forstner_response3_into(t, &mut dst).unwrap();
        std::hint::black_box(&dst);
        derivatives::hessian_response3_into(t, derivatives::HessianResponse::Blob, 1., &mut dst)
            .unwrap();
        std::hint::black_box(&dst);
        std::hint::black_box(&components);
        let [x, y, z, ..] = &mut components;
        Vector3::<&[f32]>([&a; 3])
            .project_into(Matrix3([[1., 2., 3.]; 3]), Vector3([x, y, z]))
            .unwrap();
        let bytes = View::new(&mask, shape).unwrap();
        bytes
            .bitwise_into(
                bytes,
                types::Logic::Difference,
                ViewMut::new(&mut image, shape).unwrap(),
            )
            .unwrap();
        let binary = BinaryView::bytes(&mask, shape).unwrap();
        binary
            .not_into(BinaryViewMut::bytes(&mut image, shape).unwrap())
            .unwrap();
        let input = View::new(&a, shape).unwrap();
        input
            .arithmetic_into(
                2.,
                types::Arithmetic::Multiply,
                ViewMut::new(&mut dst, shape).unwrap(),
            )
            .unwrap();
        input
            .unary_into(types::Unary::Square, ViewMut::new(&mut dst, shape).unwrap())
            .unwrap();
        let mut packed = [0; 6];
        input
            .range_into([0., 1.], BinaryViewMut::packed(&mut packed, shape).unwrap())
            .unwrap();
        input
            .mask_into(
                BinaryView::packed(&packed, shape).unwrap(),
                0.,
                ViewMut::new(&mut dst, shape).unwrap(),
            )
            .unwrap();
        std::hint::black_box((&dst, &image, &components));
        sobel_windowed_into(src, ViewMut::new(&mut dst, shape).unwrap()).unwrap();
        median::median_windowed_into(
            src,
            1,
            &mut [0.; 27],
            ViewMut::new(&mut dst, shape).unwrap(),
        )
        .unwrap();
        plan.convolve_windowed::<f32>(src, &mut work, ViewMut::new(&mut dst, shape).unwrap())
            .unwrap();
        tensor
            .apply_windowed(
                src,
                &mut work,
                SymmetricMatrix3::from_array(
                    components
                        .each_mut()
                        .map(|slice| ViewMut::new(slice, shape).unwrap()),
                ),
            )
            .unwrap();
        pca.update(&[&a[..]; 3]).unwrap();
        pca.solve_with_workspace_into(&mut [0.; 9], (&mut values, &mut rows))
            .unwrap();
        connected_components_windowed_into(
            u,
            &mut [0; 13],
            ViewMut::new(&mut labels, u.shape()).unwrap(),
        )
        .unwrap();
        distance
            .signed_windowed_into(u, ViewMut::new(&mut dst, shape).unwrap())
            .unwrap();
        fft.forward_into(&a, &mut spectrum).unwrap();
        fft.inverse_into(&mut spectrum, &mut dst).unwrap();
        std::hint::black_box((&dst, &image, &rows, &components, &labels));
    }
    assert_eq!(count() - before, 0);
}

#[test]
fn zero_sigma_needs_no_heap_even_during_planning() {
    let before = count();
    for (mode, edge) in [
        (GaussianNumerics::COMPACT_F32, Boundary::default()),
        (GaussianNumerics::FOUR_SIGMA_F64, Boundary::Reflect),
    ] {
        let plan = Gaussian::with_options([0.; 3], Some([100; 3]), mode)
            .unwrap()
            .boundary(edge);
        let mut dst = [0; 3];
        plan.convolve_windowed::<u16>(
            Window::whole(&[4, 5, 6], Shape::new([1, 1, 3]).unwrap()).unwrap(),
            &mut [],
            ViewMut::new(&mut dst, Shape::new([1, 1, 3]).unwrap()).unwrap(),
        )
        .unwrap();
        std::hint::black_box(dst);
    }
    GaussianPass::new(1., None)
        .unwrap()
        .write_taps(&mut [0.; 3])
        .unwrap();
    assert_eq!(count() - before, 0);
}

#[test]
fn reflected_passes_cross_uneven_x_seams_without_allocating() {
    let shape = Shape::new([3, 5, 137]).unwrap();
    let data: Vec<_> = (0..3 * 5 * 137).map(|i| (i * 19391) as u16).collect();
    let dense = Window::whole(&data, shape).unwrap();
    let mut views = Vec::new();
    for (x, width) in [(0, 3), (3, 66), (69, 68)] {
        views.push(
            View::strided(
                &data[x..],
                Shape::new([3, 5, width]).unwrap(),
                [685, 137, 1],
            )
            .unwrap()
            .at([0, 0, x as u64])
            .unwrap(),
        );
    }
    let split = Window::slabs(shape, 2, &views).unwrap();
    let mut expected = vec![0; data.len()];
    let mut out = vec![0; data.len()];
    for sigma in [[0., 0., 2.5], [0., 1., 1.], [1., 1., 1.]] {
        let plan = Gaussian::with_options(sigma, None, GaussianNumerics::FOUR_SIGMA_F64).unwrap();
        let mut work = vec![0; plan.required_workspace(shape).unwrap()];
        let before = count();
        for (src, dst) in [(dense, &mut expected), (split, &mut out)] {
            plan.convolve_windowed::<u16>(src, &mut work, ViewMut::new(dst, shape).unwrap())
                .unwrap();
        }
        assert_eq!(count(), before);
        assert_eq!(out, expected);
    }
}

#[test]
fn typed_volume_loops_do_not_allocate() {
    let plan = Gaussian::with_options([1.; 3], None, GaussianNumerics::FOUR_SIGMA_F64).unwrap();
    let input = std::hint::black_box([3f64; 24]);
    let mut out = [0.; 24];
    let mut work = [0.; 27];
    let s = Shape::new([3, 2, 4]).unwrap();
    let before = count();
    let src = Window::whole(&input, s).unwrap();
    plan.convolve_windowed(src, &mut work, ViewMut::new(&mut out, s).unwrap())
        .unwrap();
    correlate_wide_windowed_into(
        src,
        View::new(&[0.25f64; 27], Shape::new([3; 3]).unwrap()).unwrap(),
        ViewMut::new(&mut out, s).unwrap(),
    )
    .unwrap();
    median::median_windowed_into(src, 1, &mut work, ViewMut::new(&mut out, s).unwrap()).unwrap();
    resampling::resize_windowed_into(
        src,
        s,
        resampling::Interpolation::Linear,
        ViewMut::new(&mut out, s).unwrap(),
    )
    .unwrap();
    assert_eq!(count(), before);
}

#[test]
fn plane_primitives_reuse_all_pixel_storage() {
    let input = std::hint::black_box([3f32; 24]);
    let planes = [&input[..8], &input[8..16], &input[16..]];
    let mut dst = [[0f32; 8]; 6];
    let mut field = [0f64; 24];
    let mut line = [0f64; 12];
    let mut bins = [0u64; 256];
    let before = count();
    let s = Shape::new([2, 4]).unwrap();
    resampling::resize_pair_into(
        [
            View::new(planes[0], s).unwrap(),
            View::new(planes[1], s).unwrap(),
        ],
        [1., 1.],
        0.5,
        resampling::Interpolation::Linear,
        ViewMut::new(&mut dst[0], s).unwrap(),
    )
    .unwrap();
    derivatives::hessian_plane_into(
        PlaneWindow::new(Shape::new([3, 2, 4]).unwrap(), 0, &planes).unwrap(),
        1,
        SymmetricMatrix3::from_array(dst.each_mut().map(|d| &mut d[..])),
    )
    .unwrap();
    morphology::signed_distance_slab_into(
        &[&[0; 8], &[1; 8], &[0; 8]],
        Shape::new([3, 2, 4]).unwrap(),
        2,
        1,
        &mut field,
        &mut line,
        &mut [&mut dst[0]],
    )
    .unwrap();
    views::line(&[0u8, 255, 1])
        .accumulate_histogram_into(&mut bins)
        .unwrap();
    assert_eq!(count(), before);
}

#[test]
fn large_plane_windows_use_only_caller_storage() {
    // All three axes are active. A radius-32 cube needs 65^3 votes,
    // including the physical XY exterior. It exceeds the median row cache.
    let planes: Vec<_> = (0..65).map(|z| vec![z + 1i32; 6]).collect();
    let mut scratch = vec![99; 65usize.pow(3) + 1];
    let mut out = [77; 6];
    let before = count();
    let src = PlaneWindow::from_owners(Shape::new([65, 2, 3]).unwrap(), 0, &planes).unwrap();
    assert_eq!(
        median::median_plane_into(
            src,
            32,
            32,
            &mut scratch[..274624],
            ViewMut::new(&mut out, Shape::new([2, 3]).unwrap()).unwrap()
        ),
        Err(ImageError::Workspace)
    );
    assert_eq!(out, [77; 6]);
    assert!(scratch.iter().all(|&x| x == 99));
    median::median_plane_into(
        src,
        32,
        32,
        &mut scratch,
        ViewMut::new(&mut out, Shape::new([2, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(out, [0; 6]);
    assert_eq!(scratch[274625], 99);
    for z in [0, 32, 64] {
        let needed = convolution::required_z_planes(65, z, Axis::Z, 65).unwrap();
        let sum = needed.clone().map(|k| k as i32 + 1).sum::<i32>();
        convolve_axis_plane_into(
            PlaneWindow::from_owners(
                Shape::new([65, 2, 3]).unwrap(),
                needed.start,
                &planes[needed.clone()],
            )
            .unwrap(),
            z,
            Axis::Z,
            &[1.; 65],
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [sum; 6]);
        out.fill(-1);
        convolve_plane_into(
            src,
            z,
            View::new(&[1.; 65], Shape::new([65, 1, 1]).unwrap()).unwrap(),
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [sum; 6]);
    }
    assert_eq!(count(), before);
}

#[test]
fn replay_and_counter_noise_use_only_caller_storage() {
    use chunkprocessing::{noise::RandomGenerator, statistics::HistogramView};
    let (mut p, mut r) = ([0; 257], [0; 256]);
    let counts = [1; 256];
    let x = std::hint::black_box([2u8; 123]);
    let mut y = [0; 123];
    let keys = std::array::from_fn::<_, 256, _>(|i| i as u8);
    let edges = keys.map(f64::from);
    let before = count();
    let h = HistogramView::dense::<u8>(&counts).unwrap();
    h.prepare_equalization(&mut p, &mut r).unwrap();
    h.equalize_dense_into(line(&x), &p, &mut r, line_mut(&mut y))
        .unwrap();
    statistics::HistogramView::explicit(&keys, &counts)
        .and_then(|hist| hist.equalize_keys_into(line(&x), &p, &mut r, line_mut(&mut y)))
        .unwrap();
    statistics::HistogramView::explicit(&edges, &counts)
        .and_then(|hist| hist.equalize_bins_into(line(&x), &p, &mut r, line_mut(&mut y)))
        .unwrap();
    let mut rng = RandomGenerator::seeded(45);
    rng.add_normal_into(&x, 0., 1., &mut y).unwrap();
    rng.add_poisson_into(&x, 2., &mut y).unwrap();
    rng.add_poisson_into(&x, 500., &mut y).unwrap();
    rng.salt_and_pepper_into(&x, 0.5, 0., 10., &mut y).unwrap();
    std::hint::black_box(&y);
    assert_eq!(count(), before);
}

#[test]
#[cfg(feature = "fft")]
fn fft_execution_uses_only_caller_storage() {
    use fft::{Complex32, Plan};
    let real = Plan::real(Shape::new([3, 5, 97]).unwrap()).unwrap();
    let z = Plan::complex_1d(3).unwrap();
    let c = Plan::complex(Shape::new([3, 5, 49]).unwrap()).unwrap();
    let n = [&real, &z, &c]
        .into_iter()
        .map(|p| p.forward_work_len().max(p.inverse_work_len()))
        .max()
        .unwrap();
    let mut work = vec![Complex32::default(); n];
    let mut f = vec![Complex32::default(); 3 * 5 * 49];
    let mut row = [0.; 97];
    let mut output = [0.; 3 * 5 * 97];
    let before = count();
    real.forward_real_into(&[1.; 3 * 5 * 97], &mut row, &mut work, &mut f)
        .unwrap();
    let mut disposable = [1.; 3 * 5 * 97];
    real.forward_real_destructive_into(&mut disposable, &mut work, &mut f)
        .unwrap();
    let (a, b) = f.split_at_mut(5 * 49);
    let mut planes = [a, b];
    z.forward_1d_in_place(&mut planes, 5 * 49, &mut work)
        .unwrap();
    z.inverse_1d_in_place(&mut planes, 5 * 49, &mut work)
        .unwrap();
    c.forward_in_place(&mut f, &mut work).unwrap();
    c.inverse_in_place(&mut f, &mut work).unwrap();
    real.inverse_real_destructive_into(&mut f, &mut work, &mut output)
        .unwrap();
    assert_eq!(count(), before);
    assert!(output.iter().all(|v| (v - 1.).abs() < 1e-5));
}

#[test]
fn batched_matrix_and_prepared_replay_allocations() {
    use statistics::HistogramView;
    let src = [
        [2., 1., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [3., 1., 0.],
        [1., 1., 0.],
        [-1., 1., 0.],
    ];
    let a = SymmetricMatrix3::from_array(src.each_ref().map(|x| &x[..]));
    let mut out = [[0f32; 3]; 12];
    let mut part = [[0f32; 3]; 3];
    let mut prefix = [0; 257];
    let mut rank = [0; 256];
    let mut y = [0u8; 3];
    let before = count();
    HistogramView::dense::<u8>(&[1; 256])
        .unwrap()
        .prepare_equalization(&mut prefix, &mut rank)
        .unwrap();
    HistogramView::equalize_prepared_dense_into(
        line(&[0u8, 1, 255]),
        &prefix,
        &mut rank,
        line_mut(&mut y),
    )
    .unwrap();
    let mut measurements = [0.; 3];
    a.trace_into(&mut measurements).unwrap();
    Matrix3::from(a)
        .determinant_into(&mut measurements)
        .unwrap();
    a.eigen_into(out.each_mut().map(|x| &mut x[..])).unwrap();
    a.eigenvalues_into(part.each_mut().map(|x| &mut x[..]))
        .unwrap();
    assert_eq!(part, out[..3]);
    for i in 0..3 {
        a.eigenvector_into(i, Vector3(part.each_mut().map(|x| &mut x[..])))
            .unwrap();
        assert_eq!(part, out[3 + i * 3..6 + i * 3]);
    }
    assert_eq!(count(), before);
    assert!(a
        .eigenvector_into(3, Vector3(part.each_mut().map(|x| &mut x[..])))
        .is_err());
    assert!(a
        .eigenvalues_into(part.each_mut().map(|x| &mut x[..2]))
        .is_err());
    assert!(SymmetricMatrix3::<&[f32]>::from_array([&[]; 6])
        .eigen_into(std::array::from_fn(|_| &mut [][..]))
        .is_ok());
}

#[test]
fn integer64_uses_only_borrowed_storage() {
    use resampling::Interpolation;
    use resampling::{Exterior, Mapping, Options};
    let src = std::hint::black_box([0, u64::MAX, 1, 1, 0, 2, 3, 4]);
    let shape = Shape::new([2, 2, 2]).unwrap();
    let mut dst = [0; 8];
    let mut votes = [0; 27];
    let mut rank = [0; 2];
    let mut labels = [0u32; 8];
    let mut distances = [0.; 8];
    let before = count();
    let window = Window::whole(&src, shape).unwrap();
    maximum_windowed_into(window, [true; 3], ViewMut::new(&mut dst, shape).unwrap()).unwrap();
    median::median_windowed_into(
        window,
        1,
        &mut votes,
        ViewMut::new(&mut dst, shape).unwrap(),
    )
    .unwrap();
    morphology::label_windowed_into(
        window,
        1,
        &mut [0; 5],
        ViewMut::new(&mut labels, window.shape()).unwrap(),
    )
    .unwrap();
    morphology::edt_with_workspace_into(
        View::new(&src, shape).unwrap(),
        &mut [[0.; 3]; 2],
        ViewMut::new(&mut distances, shape).unwrap(),
    )
    .unwrap();
    morphology::bounding_boxes_into(
        View::new(&labels, shape).unwrap(),
        &mut [[0; 3]; 8],
        &mut [[0; 3]; 8],
        &mut [0; 8],
    )
    .unwrap();
    morphology::bounding_boxes_into(
        View::new(&labels, Shape::new([2, 4]).unwrap()).unwrap(),
        &mut [[0; 2]; 8],
        &mut [[0; 2]; 8],
        &mut [0; 8],
    )
    .unwrap();
    let x = [f64::from_bits(1), 0.5, 0.3];
    resampling::resample_into(
        View::new(&src, shape).unwrap(),
        Mapping::Points(Some(&x), &x, &x),
        Options {
            interpolation: Interpolation::Linear,
            exterior: Exterior::Constant,
            fill: 0.,
        },
        ViewMut::new(&mut dst[..3], Shape::new([1, 1, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    std::hint::black_box(&dst);
    statistics::HistogramView::explicit(&[0, u64::MAX], &[u64::MAX - 1, 1])
        .and_then(|hist| {
            hist.equalize_keys_into(
                line(&src),
                &[0, u64::MAX - 1, u64::MAX],
                &mut rank,
                line_mut(&mut dst),
            )
        })
        .unwrap();
    std::hint::black_box((&dst, &labels, &distances, &rank));
    assert_eq!(count() - before, 0);
}

#[test]
fn integer_derivative_and_channel_sampling_need_no_heap() {
    use derivatives::GaussianPartial;
    use resampling::{resample_strided_into, Exterior, Mapping, Options};
    let params = GaussianPartial::new([1.; 3], [1, 0, 0])
        .unwrap()
        .with_radius([1; 3])
        .boundaries([Boundary::Nearest, Boundary::Mirror, Boundary::Periodic]);
    let input = std::hint::black_box(std::array::from_fn::<_, 42, _>(|i| {
        if i < 21 {
            0u16
        } else {
            40
        }
    }));
    let mut dst = [77; 42];
    let mut scratch = [11.; 31];
    let shape = [2, 3, 7];
    let mut samples = [0; 2];
    let before = count();
    assert_eq!(
        params
            .required_integer_workspace(Shape::new(shape.map(|n| n as u64)).unwrap())
            .unwrap(),
        30
    );
    assert_eq!(
        params.convolve_integer_with_workspace(
            View::new(&input, Shape::new(shape.map(|v| v as u64)).unwrap()).unwrap(),
            &mut scratch[..29],
            ViewMut::new(&mut dst, Shape::new(shape.map(|v| v as u64)).unwrap()).unwrap()
        ),
        Err(ImageError::Workspace)
    );
    assert_eq!(dst, [77; 42]);
    params
        .convolve_integer_with_workspace(
            View::new(&input, Shape::new(shape.map(|v| v as u64)).unwrap()).unwrap(),
            &mut scratch,
            ViewMut::new(&mut dst, Shape::new(shape.map(|v| v as u64)).unwrap()).unwrap(),
        )
        .unwrap();
    assert_eq!(dst, [11; 42]);
    assert_eq!(scratch[30], 11.);
    resample_strided_into(
        &input,
        Shape::new([2, 3, 3]).unwrap(),
        [21, 7, 2],
        Mapping::Points(Some(&[0., 0.75]), &[0., 1.], &[0., 1.]),
        Options {
            interpolation: resampling::Interpolation::Linear,
            exterior: Exterior::Nearest,
            fill: 0.,
        },
        ViewMut::new(&mut samples, Shape::new([1, 1, 2]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(samples, [0, 30]);
    assert_eq!(count(), before);
}

#[test]
fn generic_convolution_allocates_no_pixel_storage() {
    let before = count();
    macro_rules! check {
        ($t:ty,$k:ty) => {{
            let src = std::hint::black_box([3 as $t; 131]);
            let mut dst = [0 as $t; 131];
            let taps = [1 as $k; 3];
            convolve_windowed_into(
                Window::whole(&src, Shape::new([1, 1, 131]).unwrap()).unwrap(),
                View::new(&taps, Shape::new([1, 1, 3]).unwrap()).unwrap(),
                ViewMut::new(&mut dst, Shape::new([1, 1, 131]).unwrap()).unwrap(),
            )
            .unwrap();
            std::hint::black_box(&dst);
            convolve_plane_into(
                PlaneWindow::new(Shape::new([1, 1, 131]).unwrap(), 0, &[&src]).unwrap(),
                0,
                View::new(&taps, Shape::new([1, 1, 3]).unwrap()).unwrap(),
                &mut dst,
            )
            .unwrap();
            std::hint::black_box(&dst);
            convolve_axis_plane_into(
                PlaneWindow::new(Shape::new([1, 1, 131]).unwrap(), 0, &[&src]).unwrap(),
                0,
                Axis::X,
                &taps,
                &mut dst,
            )
            .unwrap();
            std::hint::black_box(&dst);
        }};
    }
    check!(u16, f32);
    check!(u32, f32);
    check!(i32, f32);
    check!(f64, f64);
    assert_eq!(before, count());
}

#[test]
fn integer_and_vector_blocks_use_no_heap() {
    use std::hint::black_box;
    let input = vec![257u16; 32771];
    let mut bytes = vec![0u8; input.len()];
    let x = vec![1.0; input.len()];
    let mut planes = [(); 3].map(|_| vec![99.; input.len()]);
    let before = count();
    let cast_shape = Shape::new([bytes.len() as u64]).unwrap();
    View::new(black_box(&input), cast_shape)
        .unwrap()
        .saturating_cast_into(ViewMut::new(&mut bytes, cast_shape).unwrap())
        .unwrap();
    let s = statistics::Statistics::of(&bytes);
    Vector3::<&[f32]>([&x; 3])
        .project_into(
            Matrix3([[1., 2., 3.]; 3]),
            Vector3(planes.each_mut().map(Vec::as_mut_slice)),
        )
        .unwrap();
    black_box(&planes);
    Vector3::<&[f32]>([&x; 3])
        .cross_into(
            Vector3([1., 2., 3.]),
            Vector3(planes.each_mut().map(Vec::as_mut_slice)),
        )
        .unwrap();
    black_box((&planes, s));
    assert_eq!(count() - before, 0);
    assert_eq!(s.sum, 255. * input.len() as f64);
    assert!(planes
        .iter()
        .zip([1., -2., 1.])
        .all(|(p, v)| p.iter().all(|&x| x == v)));
}

#[test]
#[cfg(target_pointer_width = "64")]
fn unequal_pair_table_and_masses() {
    let a = std::hint::black_box([Point3::from([1.; 3]); 17]);
    let b = std::hint::black_box([Point3::from([2.; 3]); 29]);
    let before = allocations::bytes();
    let score = registration::matching_distance(&a, &b).unwrap();
    let bytes = allocations::bytes() - before;
    assert!((score - 3f64.sqrt()).abs() < 1e-14);
    assert_eq!(bytes, 16 * 17 * 29 + 8 * (17 + 29));
}

#[test]
fn sparse_working_storage() {
    use morphology::{Neighborhood, Operation};
    let shape = [1, 21, 129];
    let src = [42u16; 21 * 129];
    let mut dst = [0u16; 21 * 129];
    let mut floats = [0f32; 21 * 129];
    let offsets = std::array::from_fn::<_, 17, _>(|i| [0, i as i32 - 8, 0]);
    let plan = Neighborhood {
        offsets: &offsets,
        boundary: Boundary::Periodic,
    };
    let before = count();
    let input = View::new(&src, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap();
    plan.rank_with_workspace(
        input,
        Operation::Maximum,
        &mut [],
        ViewMut::new(&mut floats, input.shape()).unwrap(),
    )
    .unwrap();
    assert_eq!(count(), before);
    assert_eq!(floats, [42.; 21 * 129]);
    for (op, words) in [(Operation::Opening, 1), (Operation::Median, 2)] {
        let mut work = vec![0; plan.required_workspace(op, input.shape()).unwrap()];
        let before = allocations::bytes();
        plan.apply_with_workspace(
            input,
            op,
            &mut work,
            ViewMut::new(&mut dst, input.shape()).unwrap(),
        )
        .unwrap();
        let bytes = allocations::bytes() - before;
        assert!(
            bytes <= words * size_of::<usize>() * offsets.len(),
            "{bytes}"
        );
        assert_eq!(dst, src);
    }
}

#[test]
fn sparse_metadata_allocations_follow_active_table_size() {
    use morphology::{Neighborhood, Operation};
    // Alternating rows remain periodic across the wrap seam. Any opening
    // with at least two consecutive votes returns the low row everywhere.
    let dims = Shape::new([1, 130, 3]).unwrap();
    let src: [u16; 390] = std::array::from_fn(|i| (10 + i % 3 + 2 * (i / 3 % 2)) as u16);
    let input = View::new(&src, dims).unwrap();
    let mut dst = [99u16; 390];
    for n in [7, 33, 125, 128, 129, 130] {
        let offsets: Vec<_> = (0..n).map(|y| [0, y as i32, 0]).collect();
        let plan = Neighborhood {
            offsets: &offsets,
            boundary: Boundary::Periodic,
        };
        let slots = n.min(129);
        let mut work = vec![0u16; slots * 3];
        let mut wide = vec![0i64; slots * 3];
        let heights = vec![1.; n];
        let wide_heights = vec![1; n];
        for _ in 0..2 {
            for (method, entries, words) in [(0, n, 1), (1, slots, 1), (2, slots, 2), (3, slots, 2)]
            {
                dst.fill(99);
                let out = ViewMut::new(&mut dst, dims).unwrap();
                let before = (count(), allocations::bytes());
                match method {
                    0 => plan.apply_with_workspace(input, Operation::Median, &mut work, out),
                    1 => plan.apply_with_workspace(input, Operation::Opening, &mut work, out),
                    2 => plan.structured_with_workspace(
                        input,
                        Operation::Opening,
                        &heights,
                        &mut work,
                        out,
                    ),
                    _ => plan.structured_wide_with_workspace(
                        input,
                        Operation::Opening,
                        &wide_heights,
                        &mut wide,
                        out,
                    ),
                }
                .unwrap();
                let calls = count() - before.0;
                let bytes = allocations::bytes() - before.1;
                let heap = usize::from(entries > 128);
                assert_eq!(
                    (calls, bytes),
                    (heap, heap * entries * words * size_of::<usize>()),
                    "method {method}, votes {n}"
                );
                for (i, &v) in dst.iter().enumerate() {
                    let high = method == 0 && (n % 2 == 0 || i / 3 % 2 == 1);
                    assert_eq!(v, (10 + i % 3 + 2 * usize::from(high)) as u16);
                }
            }
        }
    }
}

#[test]
fn many_offsets_can_share_a_small_row_cache() {
    use morphology::{Neighborhood, Operation};
    let offsets = std::array::from_fn::<_, 129, _>(|i| [0, 0, i as i32 - 64]);
    let plan = Neighborhood {
        offsets: &offsets,
        boundary: Boundary::Periodic,
    };
    let src = View::new(&[1u16, 2, 3, 4], Shape::new([1, 2, 2]).unwrap()).unwrap();
    let mut dst = [99; 4];
    let before = count();
    plan.apply_with_workspace(
        src,
        Operation::Opening,
        &mut [0; 2],
        ViewMut::new(&mut dst, Shape::new([1, 2, 2]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [1, 1, 3, 3]);
    dst.fill(99);
    plan.structured_wide_with_workspace(
        src,
        Operation::Opening,
        &[0; 129],
        &mut [0; 2],
        ViewMut::new(&mut dst, Shape::new([1, 2, 2]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(count(), before);
    assert_eq!(dst, [1, 1, 3, 3]);
}

#[test]
fn typed_dispatch_uses_no_heap_or_conversion_image() {
    use resampling::{
        float_bounds, resample_into, resample_strided_into, Exterior, Mapping, Options,
    };
    let mut counts = vec![0; 65536];
    counts[0] = 2;
    let mut replay = statistics::HistogramView::dense::<i16>(&counts)
        .unwrap()
        .equalizer([-10., 10.])
        .unwrap();
    let source = Shape::new([1, 1, 2]).unwrap();
    let target = Shape::new([1, 1, 3]).unwrap();
    let points = Mapping::Points(None, &[0.; 3], &[0., 0.5, 1.]);
    let opts = Options {
        exterior: Exterior::Constant,
        interpolation: resampling::Interpolation::Linear,
        fill: 0.,
    };
    let mut signed = [42i64; 3];
    let mut unsigned = [0u64; 3];
    let mut bounds = [1f32; 17];
    bounds[3] = f32::INFINITY;
    bounds[16] = -0.;
    let before = count();
    let mut d = [77i16; 3];
    replay
        .apply(line(&[i16::MIN]), line_mut(&mut d[..1]))
        .unwrap();
    assert!(replay
        .apply(line(&[i16::MIN]), line_mut(&mut d[1..]))
        .is_err());
    let mut wrong = [55i8];
    assert!(replay
        .apply(line(&[i8::MIN]), line_mut(&mut wrong))
        .is_err());
    assert_eq!((wrong, d), ([55], [-5, 77, 77]));
    replay
        .apply(line(&[i16::MIN; 2]), line_mut(&mut d[1..]))
        .unwrap();
    assert_eq!(d, [-5, 5, -5]);
    assert_eq!(float_bounds(&bounds).unwrap(), (0., 1., true, true));
    assert_eq!(
        float_bounds(&[-1e300, f64::NAN, 1e300]).unwrap(),
        (-1e300, 1e300, true, false)
    );
    assert!(float_bounds::<f64>(&[]).is_err());
    let a = [i64::MIN, 17, i64::MAX];
    for (mapping, options) in [
        (Mapping::Zoom { grid: false }, opts),
        (points, Options { fill: 1., ..opts }),
        (
            points,
            Options {
                exterior: Exterior::GridConstant,
                ..opts
            },
        ),
    ] {
        assert_eq!(
            resample_strided_into(
                &a,
                source,
                [4, 4, 2],
                mapping,
                options,
                ViewMut::new(&mut signed, target).unwrap()
            ),
            Err(ImageError::Kernel)
        );
        assert_eq!(signed, [42; 3]);
    }
    resample_strided_into(
        &a,
        source,
        [4, 4, 2],
        points,
        opts,
        ViewMut::new(&mut signed, target).unwrap(),
    )
    .unwrap();
    resample_into(
        View::new(&[u64::MAX - 1, u64::MAX], source).unwrap(),
        points,
        opts,
        ViewMut::new(&mut unsigned, target).unwrap(),
    )
    .unwrap();
    assert_eq!(signed, [i64::MIN, -1, i64::MAX]);
    assert_eq!(unsigned, [u64::MAX - 1, u64::MAX, u64::MAX]);
    assert_eq!(count(), before);
}

#[test]
fn managed_volume_gaussian_only_allocates_active_f64_taps() {
    // Match the GaussianZyxInto plan created by the volume ABI on every call.
    let x = [1u16; 24];
    let mut dst = [0; 24];
    let mut work = [0; 24];
    for (sigma, radii, taps) in [
        ([0., 1., 2.], None, 26),
        ([0., 0., 0.], Some([5, 6, 7]), 0),
        ([1., 0., 2.], Some([0, 100, 4]), 10),
    ] {
        let start = allocations::bytes();
        let plan = Gaussian::with_options(sigma, radii, GaussianNumerics::FOUR_SIGMA_F64).unwrap();
        assert_eq!(allocations::bytes() - start, 8 * taps);
        let before = count();
        plan.convolve_windowed(
            Window::whole(&x, Shape::new([2, 3, 4]).unwrap()).unwrap(),
            &mut work,
            ViewMut::new(&mut dst, Shape::new([2, 3, 4]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(count(), before);
    }
}

#[test]
fn named_footprint_calls_borrow_storage() {
    use morphology::{Operation, Rectangle};
    let rect = Rectangle {
        size: [1, 3, 5],
        anchor: [0, 1, 2],
        boundary: Boundary::Nearest,
    };
    let dims = Shape::new([1, 4, 7]).unwrap();
    let input = View::new(&[5u16; 28], dims).unwrap();
    let mut output = [0; 28];
    let mut work = [0; 42];
    let before = count();
    assert_eq!(
        rect.required_workspace(Operation::Dilation, input.shape()),
        Ok(work.len())
    );
    rect.apply_with_workspace(
        input,
        morphology::Operation::Dilation,
        &mut work,
        ViewMut::new(&mut output, dims).unwrap(),
    )
    .unwrap();
    rect.apply_with_workspace(
        input,
        Operation::Opening,
        &mut work,
        ViewMut::new(&mut output, dims).unwrap(),
    )
    .unwrap();
    assert_eq!(count(), before);
    assert_eq!(output, [5; 28]);
}

#[test]
fn reusable_windows_cover_pitched_planes_and_mixed_owners() {
    use median::median_windowed_into;
    let shape = Shape::new([9, 3, 5]).unwrap();
    // Global planes 2..7, padding between planes, then between rows.
    let data: [f32; 100] = std::array::from_fn(|i| (i * 43 % 101) as f32);
    let whole = View::strided(&data, Shape::new([5, 3, 5]).unwrap(), [20, 5, 1])
        .unwrap()
        .at([2, 0, 0])
        .unwrap();
    let one = [whole];
    let first = View::strided(&data, Shape::new([3, 3, 5]).unwrap(), [20, 5, 1])
        .unwrap()
        .at([2, 0, 0])
        .unwrap();
    let mut padded = [f32::NAN; 40];
    for z in 0..2 {
        for y in 0..3 {
            let at = z * 20 + y * 6;
            let i = (z + 3) * 20 + y * 5;
            padded[at..at + 5].copy_from_slice(&data[i..i + 5]);
        }
    }
    let split = [
        first,
        View::strided(&padded, Shape::new([2, 3, 5]).unwrap(), [20, 6, 1])
            .unwrap()
            .at([5, 0, 0])
            .unwrap(),
    ];
    let taps = View::new(&[1., 2., 3.], Shape::new([3, 1, 1]).unwrap()).unwrap();
    let mut scratch = [0f32; 27];
    let mut out = [99.; 46];
    let before = count();
    for window in [
        Window::singleton(shape, whole).unwrap(),
        Window::slabs(shape, 0, &one).unwrap(),
        Window::slabs(shape, 0, &split).unwrap(),
    ] {
        for median in [false, true] {
            for group in [3, 1] {
                out.fill(99.);
                for (i, dst) in out[..45].chunks_exact_mut(group * 15).enumerate() {
                    let target = ViewMut::new(dst, Shape::new([group as u64, 3, 5]).unwrap())
                        .unwrap()
                        .at([(3 + i * group) as u64, 0, 0])
                        .unwrap();
                    if median {
                        median_windowed_into(window, 1, &mut scratch, target).unwrap();
                    } else {
                        convolve_windowed_into(window, taps, target).unwrap();
                    }
                }
                for (i, &v) in out[..45].iter().enumerate() {
                    let z = i / 15;
                    let k = z * 20 + i % 15;
                    if median {
                        let mut votes = [0.; 27];
                        let mut n = 0;
                        for plane in z..=z + 2 {
                            for y in (i / 5 % 3).saturating_sub(1)..=(i / 5 % 3 + 1).min(2) {
                                for x in (i % 5).saturating_sub(1)..=(i % 5 + 1).min(4) {
                                    votes[n] = data[plane * 20 + y * 5 + x];
                                    n += 1;
                                }
                            }
                        }
                        votes.sort_unstable_by(f32::total_cmp);
                        assert_eq!(v, votes[13]);
                    } else {
                        assert_eq!(v, 3. * data[k] + 2. * data[k + 20] + data[k + 40]);
                    }
                }
                assert_eq!(out[45], 99.);
            }
        }
        let original = out;
        let dst = ViewMut::new(&mut out[..15], Shape::new([1, 3, 5]).unwrap())
            .unwrap()
            .at([6, 0, 0])
            .unwrap();
        assert_eq!(
            convolve_windowed_into(window, taps, dst),
            Err(ImageError::Coverage)
        );
        assert_eq!(out, original);
    }
    assert_eq!(count(), before);
}

#[test]
fn borrowed_factors_and_reconfigured_gaussian_use_caller_storage() {
    let shape = Shape::new([4, 3, 7]).unwrap();
    let input = [13u16; 84];
    let mut dst = [0; 84];
    let mut work = [0; 84];
    let g = Gaussian::new([1.; 3]).unwrap();
    let src = View::new(&input, shape).unwrap();
    let taps = [0.25f32, 0.5, 0.25];
    let before = count();
    let c = Kernel::separable([&taps; 3]).unwrap();
    c.convolve_with_workspace(src, &mut work, ViewMut::new(&mut dst, shape).unwrap())
        .unwrap();
    let fixed = Kernel::new(View::new(&taps, Shape::new([1, 1, 3]).unwrap()).unwrap()).unwrap();
    fixed
        .convolve_with_workspace(src, &mut [], ViewMut::new(&mut dst, shape).unwrap())
        .unwrap();
    let g = g.boundary(Boundary::default());
    g.convolve_with_workspace(src, &mut work, ViewMut::new(&mut dst, shape).unwrap())
        .unwrap();
    assert_eq!(count(), before);
}

#[test]
#[cfg(feature = "fft")]
fn batched_fft_plan_reuses_all_storage() {
    use fft::{Complex32 as C, Plan};
    for [d, h] in [[64, 32], [512, 4], [256, 121]] {
        let p = Plan::real(Shape::new([d as u64, h as u64, 33]).unwrap()).unwrap();
        let mut work = vec![C::default(); p.forward_work_len().max(p.inverse_work_len())];
        let mut f = vec![C::default(); d * h * 17];
        let mut tmp = f.clone();
        let x = vec![1.; d * h * 33];
        let mut out = vec![0.; x.len()];
        let before = count();
        p.forward_real_into(&x, &mut [0.; 33], &mut work, &mut f)
            .unwrap();
        p.inverse_real_into(&f, &mut tmp, &mut work, &mut out)
            .unwrap();
        assert_eq!(count(), before);
        assert!(out.iter().all(|v| (v - 1.).abs() < 1e-5));
    }

    let p = Plan::complex_1d(512).unwrap();
    let mut work = vec![C::default(); p.forward_work_len().max(p.inverse_work_len())];
    let mut planes = vec![vec![C::new(1., -1.); 2051]; 512];
    let before = count();
    for inverse in [false, true] {
        if inverse {
            p.inverse_1d_in_place(&mut planes, 2051, &mut work)
        } else {
            p.forward_1d_in_place(&mut planes, 2051, &mut work)
        }
        .unwrap();
    }
    assert_eq!(count(), before);
    assert!(planes.iter().flatten().all(|v| *v == C::new(1., -1.)));
}

#[test]
fn wide_image_dispatch_uses_only_borrowed_storage() {
    for w in [511, 512, 513, 1024] {
        let planes = [vec![2u16; w], vec![7; w], vec![5; w]];
        let views = std::array::from_fn::<_, 3, _>(|z| {
            View::new(&planes[z], Shape::new([1, 1, w as u64]).unwrap())
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        });
        let dims = Shape::new([3, 1, w as u64]).unwrap();
        let src = Window::slabs(dims, 0, &views).unwrap();
        let mut maximum = vec![0u16; 3 * w];
        let input = vec![1f32; w];
        let mut axis = vec![0f32; w];
        let before = count();
        maximum_windowed_into(src, [true; 3], ViewMut::new(&mut maximum, dims).unwrap()).unwrap();
        convolve_axis_plane_into(
            PlaneWindow::new(
                Shape::new([1, 1, w as u64]).unwrap(),
                0,
                &[input.as_slice()],
            )
            .unwrap(),
            0,
            Axis::X,
            &[1.; 5],
            &mut axis,
        )
        .unwrap();
        assert_eq!(count(), before);
        assert!(maximum.iter().all(|&x| x == 7));
        assert_eq!((axis[0], axis[2], axis[w - 1]), (3., 5., 3.));
    }
}

#[test]
fn tensor_directions_share_workspace_and_match_the_diagonal_solution() {
    use derivatives::{Kind, Method, Operator};
    let shape = Shape::new([7; 3]).unwrap();
    let data: [f64; 343] = std::array::from_fn(|i| {
        let [x, y, z] = [i % 7, i / 7 % 7, i / 49].map(|v| v as f64 - 3.);
        x * x + 2. * y * y + 3. * z * z
    });
    let src = View::new(&data, shape).unwrap();
    let plan = |kind| Operator::new(kind, Method::Centered, 0., 0.5).unwrap();
    let full = plan(Kind::Full);
    let mut work = vec![0.; full.required_workspace(shape).unwrap()];
    let mut all = [[0.; 343]; 12];
    let before = count();
    full.apply_with_workspace(src, &mut work, &mut all.each_mut().map(|a| &mut a[..]))
        .unwrap();
    assert_eq!(count(), before);

    // At the center the gradients are (2x, 4y, 6z) throughout the radius-two
    // support. Symmetry cancels mixed products in the Gaussian average.
    let [a, b] = [-2.0_f64, -8.].map(f64::exp);
    let moment = 2. * (a + 4. * b) / (1. + 2. * (a + b));
    for (j, kind) in [Kind::Largest, Kind::Middle, Kind::Smallest]
        .into_iter()
        .enumerate()
    {
        let op = plan(kind);
        assert_eq!(op.required_workspace(shape).unwrap(), work.len());
        let mut single = [[17.; 343]; 6];
        let mut outputs = single.each_mut().map(|a| &mut a[..]);
        assert!(op
            .apply_with_workspace(src, &mut work, &mut outputs[..5])
            .is_err());
        assert!(outputs.iter().all(|o| o.iter().all(|&x| x == 17.)));
        let before = count();
        op.apply_with_workspace(src, &mut work, &mut outputs)
            .unwrap();
        assert_eq!(count(), before);
        assert_eq!(single[..3], all[..3]);
        assert_eq!(single[3..], all[3 + 3 * j..6 + 3 * j]);
        assert!((single[j][171] - [36., 16., 4.][j] * moment).abs() < 1e-12);
        assert!((single[5 - j][171].abs() - 1.).abs() < 1e-12);
    }
}

#[test]
fn extrema_allocate_only_for_returned_coordinates() {
    use geometry::*;
    let src = View::new(&[0.; 60], Shape::new([3, 4, 5]).unwrap()).unwrap();
    let mut out = [-1; 6];
    let p = [&[0_f32; 20][..]; 3];
    let shape = Shape::new([4, 5]).unwrap();
    let before = count();
    let mut dst = [Point3::default(); 1];
    let mut faces = [Triangle::default(); 12];
    let mut lines = [Line::default(); 2];
    let mut points = [Point2::default(); 1];
    src.fast_extrema_into(CriticalKind::Unknown, 0., 0, &mut dst)
        .unwrap();
    src.scale_extrema_into(None, Some(src), 0., 0, &mut dst)
        .unwrap();
    src.zero_surface_into(0, &mut faces).unwrap();
    src.marching_tetrahedra_padded_into(0., 0, &mut faces)
        .unwrap();
    src.surface_caps_into(0., 0, &mut faces).unwrap();
    View::new(p[0], shape)
        .unwrap()
        .zero_lines_into(0, &mut lines)
        .unwrap();
    intersect_lines_into(&lines, &lines, 0, &mut points).unwrap();
    assert!(src
        .fast_extrema(CriticalKind::Unknown, 0.)
        .unwrap()
        .is_empty());
    assert!(src.scale_extrema(None, Some(src), 0.).unwrap().is_empty());
    for kind in [
        CriticalKind::Maximum,
        CriticalKind::Minimum,
        CriticalKind::Unknown,
    ] {
        assert_eq!(
            fast_extrema_plane_into(p, shape, kind, 0., &mut out).unwrap(),
            0
        );
    }
    assert_eq!(
        scale_extrema_plane_into(None, p, Some(p), shape, 0., &mut out).unwrap(),
        0
    );
    assert_eq!(count(), before);
}

#[test]
fn streamed_geometry_uses_only_the_supplied_triangle_batch() {
    use geometry::*;
    let src = View::new(&[1u16; 16], Shape::new([4, 4]).unwrap()).unwrap();
    let origin = Point3 {
        x: 0.,
        y: 0.,
        z: 0.,
    };
    let mut dst = [Triangle::default(); 12];
    let mut cursor = 0;
    let before = count();
    let mut area = 0.;
    loop {
        let batch = marching_tetrahedra_padded_plane_into(
            [Some(src), None],
            [origin, Point3 { z: 1., ..origin }],
            0.5,
            cursor,
            &mut dst,
        )
        .unwrap();
        area += dst[..batch.written].surface_area([1.; 3]).unwrap();
        let Some(next) = batch.next_cell else { break };
        cursor = next;
    }
    assert!(area > 0.);
    assert_eq!(before, count());
}

#[test]
fn streamed_contours_caps_and_intersections_use_no_heap() {
    use geometry::*;
    use linear_algebra::Transform;
    let a = [-1., 3., -1., 3.];
    let plane = View::new(&a, Shape::new([2, 2]).unwrap()).unwrap();
    let mut faces = [Triangle::default(); 12];
    let mut caps = [Triangle::default(); 4];
    let mut dst = [Line::default(); 2];
    let before = count();
    let n = zero_lines_rows_into([&a[..2], &a[2..]], Point2::default(), &mut dst).unwrap();
    assert_eq!(intersect_curves(&dst[..n], &dst).count(), 0);
    let b = zero_surface_plane_into([plane; 2], Point3::default(), 0, &mut faces).unwrap();
    let c = surface_caps_plane_into(
        [plane; 2],
        Point3::default(),
        0.,
        SurfaceFace::MinZ,
        0,
        &mut caps,
    )
    .unwrap();
    let mut lines = intersect_surfaces(&faces[..b.written], &caps[..c.written]);
    let mut l = lines.next().unwrap();
    l.transform_in_place([[1., 0., 0., 1.], [0., 1., 0., 0.], [0., 0., 1., 0.]]);
    assert_eq!(l.a.x, 1.25);
    assert_eq!(before, count());
}

#[test]
fn stationary_stream_needs_no_heap() {
    use geometry::*;
    let data: [f32; 64] = std::array::from_fn(|i| {
        [i % 4, i / 4 % 4, i / 16]
            .map(|x| (x as f32 - 1.5).powi(2))
            .iter()
            .sum()
    });
    let planes: [&[f32]; 4] = std::array::from_fn(|z| &data[16 * z..16 * z + 16]);
    let w = PlaneWindow::new(Shape::new([4; 3]).unwrap(), 0, &planes).unwrap();
    let mut dst = [CriticalPoint::default(); 6];
    let before = count();
    assert_eq!(w.extrema_plane_into(1, 0, &mut dst).unwrap().written, 1);
    assert_eq!(w.hessian_plane_at(dst[0].position).unwrap().xx, 2.);
    assert_eq!(before, count());
}

#[test]
fn drawing_uses_only_caller_storage() {
    use geometry::Draw;
    let mut dst = [0u32; 120];
    let shape = Shape::new([4, 5, 6]).unwrap();
    let a = Point3 {
        x: 0.,
        y: 0.,
        z: 0.,
    };
    let b = Point3 {
        x: 3.,
        y: 4.,
        z: 3.,
    };
    let c = Point3 {
        x: 4.,
        y: 0.,
        z: 0.,
    };
    use geometry::ZOrder;
    let mut triangles = [Triangle { a, b, c }; 2];
    let mut points = [b, c, a];
    let before = count();
    points.sort_by_z_in_place().unwrap();
    triangles.sort_by_z_in_place().unwrap();
    triangles
        .draw_into(1, ViewMut::new(&mut dst, shape).unwrap())
        .unwrap();
    Line { a, b }
        .draw_into(2, ViewMut::new(&mut dst, shape).unwrap())
        .unwrap();
    a.draw_into(3, ViewMut::new(&mut dst, shape).unwrap())
        .unwrap();
    assert_eq!(dst[0], 3);
    assert_eq!(count(), before);
}

#[test]
fn physical_measures_borrow_geometry_and_packed_masks() {
    use geometry::{Length, SurfaceArea};
    let a = Point3 {
        x: 0.,
        y: 0.,
        z: 0.,
    };
    let b = Point3 { x: 1., ..a };
    let c = Point3 { y: 1., ..a };
    let shape = Shape::new([1, 1, 3]).unwrap();
    let lines = std::hint::black_box([Line { a, b }; 16]);
    let faces = std::hint::black_box([Triangle { a, b, c }; 16]);
    let before = count();
    assert_eq!(lines.length([2., 3., 5.]).unwrap(), 32.);
    assert_eq!(faces.surface_area([2., 3., 5.]).unwrap(), 48.);
    assert_eq!(
        BinaryView::packed(&[7], shape)
            .unwrap()
            .volume([2., 3., 5.])
            .unwrap(),
        90.
    );
    assert_eq!(count(), before);
}

#[test]
fn resident_pca_reuses_the_square_product_buffer() {
    let a = [1f32; 1024];
    let b = [2f32; 1024];
    let mut values = [0.; 2];
    let mut rows = [0.; 4];
    for n in [2, 1024] {
        let before = allocations::bytes();
        linear_algebra::pca_into(&[&a[..n], &b[..n]], (&mut values, &mut rows)).unwrap();
        assert_eq!(
            allocations::bytes() - before,
            (2 + 4) * std::mem::size_of::<f64>()
        );
    }
}
