use chunkprocessing::Vector3;
use chunkprocessing::{
    derivatives, median, morphology,
    resampling::{self, Interpolation::*},
    *,
};
#[path = "../../../tests/support/allocations.rs"]
mod allocations;

#[test]
fn resize_endpoints_and_pitched_storage() {
    let a = [0u16, 10, 99, 20, 30, 99];
    let src = View::strided(&a, Shape::new([1, 2, 2]).unwrap(), [6, 3, 1]).unwrap();
    let mut b = [66; 24];
    let dims = Shape::new([2, 3, 3]).unwrap();
    for (mode, expected) in [
        (Linear, [0, 5, 10, 66, 10, 15, 20, 66, 20, 25, 30, 66]),
        (Nearest, [0, 10, 10, 66, 20, 30, 30, 66, 20, 30, 30, 66]),
    ] {
        let before = allocations::count();
        resampling::resize_into(
            src,
            mode,
            ViewMut::strided(&mut b, dims, [12, 4, 1]).unwrap(),
        )
        .unwrap();
        assert_eq!(before, allocations::count());
        assert_eq!(b[..12], expected);
        assert_eq!(b[12..], expected);
        let mut full = [66; 24];
        let parts = [src];
        resampling::resize_windowed_into(
            Window::slabs(src.shape(), 0, &parts).unwrap(),
            dims,
            mode,
            ViewMut::strided(&mut full, dims, [12, 4, 1]).unwrap(),
        )
        .unwrap();
        assert_eq!(b, full);
    }
    let old = b;
    let shifted = src.at([2, 0, 0]).unwrap();
    assert_eq!(
        resampling::resize_into(shifted, Linear, ViewMut::new(&mut b, dims).unwrap()),
        Err(ImageError::Bounds)
    );
    assert_eq!(
        resampling::resize_into(
            src,
            Linear,
            ViewMut::new(&mut b, dims).unwrap().at([0, 1, 0]).unwrap()
        ),
        Err(ImageError::Bounds)
    );
    assert_eq!(b, old);
}

#[test]
fn late_bridge_scratch_and_guards() {
    let dims = Shape::new([2, 1, 5]).unwrap();
    let src = View::strided(&[255u8, 0, 1, 0, 0, 77, 1, 1, 1, 0, 7], dims, [6, 5, 1]).unwrap();
    let mut parents = [91; 7];
    let mut labels = [82; 12];
    assert_eq!(morphology::label_workspace_len(src.shape()), Ok(6));
    let before = allocations::count();
    for (bad, expected) in [
        (
            ViewMut::new(&mut [0u32; 10], Shape::new([1, 2, 5]).unwrap()).unwrap(),
            ImageError::Layout,
        ),
        (
            ViewMut::strided(&mut [0u32; 11], dims, [6, 5, 1]).unwrap(),
            ImageError::Layout,
        ),
        (
            ViewMut::new(&mut [0u32; 10], dims)
                .unwrap()
                .at([0, 1, 0])
                .unwrap(),
            ImageError::Bounds,
        ),
    ] {
        assert_eq!(
            morphology::connected_components_with_workspace_into(src, &mut parents, bad),
            Err(expected)
        );
    }
    assert_eq!(
        morphology::connected_components_with_workspace_into(
            src,
            &mut parents[..5],
            ViewMut::new(&mut labels, dims).unwrap()
        ),
        Err(ImageError::Workspace)
    );
    assert_eq!(parents, [91; 7]);
    assert_eq!(labels, [82; 12]);
    let n = morphology::connected_components_with_workspace_into(
        src,
        &mut parents,
        ViewMut::new(&mut labels[1..], dims).unwrap(),
    )
    .unwrap();
    assert_eq!(n, 2);
    assert_eq!(labels, [82, 1, 0, 1, 0, 0, 1, 1, 1, 0, 2, 82]);
    assert_eq!(parents[6], 91);
    let mut edited = [99; 11];
    morphology::remove_small_objects_with_workspace_into(
        src,
        1,
        &mut labels[1..11],
        &mut parents,
        &mut [0; 6],
        ViewMut::new(&mut edited, dims).unwrap(),
    )
    .unwrap();
    assert_eq!(edited, [255, 0, 1, 0, 0, 1, 1, 1, 0, 0, 99]);
    for (k, n) in [(1, 3), (2, 2), (3, 1)] {
        let mut data = [0u64; 24];
        data[0] = 1u64 << 63;
        data[5] = 1;
        data[22] = 1;
        let mut wide = [0u64; 24];
        let dims = Shape::new([2, 3, 4]).unwrap();
        assert_eq!(
            morphology::label_with_workspace_into(
                View::new(&data, dims).unwrap(),
                k,
                &mut [0u64; 13],
                ViewMut::new(&mut wide, dims).unwrap()
            ),
            Ok(n)
        );
        assert_eq!(
            [wide[0], wide[5], wide[22]],
            [1, if k == 1 { 2 } else { 1 }, n as u64]
        );
    }
    assert_eq!(allocations::count(), before);
}

#[test]
fn generic_rank_destination_selects_output_type() -> Result<(), ImageError> {
    fn maximum<U: RankOutput<u32>>(dst: &mut [U]) -> Result<(), ImageError> {
        let shape = Shape::new([2, 2])?;
        let src = View::new(&[1, 16_777_217, 16_777_216, 0], shape)?;
        extrema_output_into::<2, false, _, _>(src, [true; 2], ViewMut::new(dst, shape)?)
    }
    let mut exact = [0u32; 4];
    let mut rounded = [0f32; 4];
    let mut widened = [0f64; 4];
    let before = allocations::count();
    maximum(&mut exact)?;
    maximum(&mut rounded)?;
    maximum(&mut widened)?;
    assert_eq!(allocations::count(), before);
    assert_eq!(exact, [16_777_217; 4]);
    assert_eq!(rounded, [16_777_216.; 4]);
    assert_eq!(widened, [16_777_217.; 4]);
    Ok(())
}

#[test]
fn ranks_convolution_and_transforms() {
    let dims = Shape::new([3, 3, 5]).unwrap();
    let a: [f32; 45] = std::array::from_fn(|i| (i % 5 + 10 * (i / 5 % 3) + 100 * (i / 15)) as f32);
    let src = View::new(&a, dims).unwrap();
    let mut out = [99.; 46];
    fn dest(a: &mut [f32]) -> ViewMut<'_, f32, 3> {
        ViewMut::new(a, Shape::new([3, 3, 5]).unwrap()).unwrap()
    }
    let mut bits = [77; 45];
    let mut work = [0.; 27];
    let before = allocations::count();
    src.compare_into(
        112.,
        Comparison::Greater,
        ViewMut::new(&mut bits, dims).unwrap(),
    )
    .unwrap();
    assert_eq!(&bits[21..24], &[0, 0, 1]);
    minimum_into(src, [true; 3], dest(&mut out)).unwrap();
    assert_eq!(out[22], 1.);
    maximum_into(src, [true; 3], dest(&mut out)).unwrap();
    assert_eq!(out[22], 223.);
    extrema_output_into::<3, true, _, _>(src, [false, true, false], dest(&mut out)).unwrap();
    assert_eq!(out[22], 102.);
    median::median_with_workspace_into(src, 1, &mut work, dest(&mut out)).unwrap();
    assert_eq!(out[22], 112.);
    assert_eq!(out[0], 0.);
    median::median_with_boundary_with_workspace_into(
        src,
        1,
        Boundary::Reflect,
        &mut work,
        dest(&mut out),
    )
    .unwrap();
    assert_eq!(out[0], 10.);
    median::median_output_with_workspace_into(
        src,
        1,
        Boundary::default(),
        &mut work,
        dest(&mut out),
    )
    .unwrap();
    assert_eq!(out[22], 112.);
    let k = View::new(&[1., 2., 3.], Shape::new([3, 1, 1]).unwrap()).unwrap();
    convolve_into(src, k, dest(&mut out)).unwrap();
    assert_eq!(out[22], 472.);
    let expected = out;
    correlate_into(src, k, dest(&mut out)).unwrap();
    assert_eq!(out[22], 872.);
    let correlation = out;
    correlate_wide_into(src, k, dest(&mut out)).unwrap();
    assert_eq!(out, correlation);
    convolve_axis_into(src, Axis::Z, &[1., 2., 3.], dest(&mut out)).unwrap();
    assert_eq!(out, expected);
    derivatives::partial_into(src, 0, 1, dest(&mut out)).unwrap();
    assert_eq!(out[22], 100.);
    derivatives::sobel_into(src, dest(&mut out)).unwrap();
    let mut sobel = [0.; 45];
    derivatives::sobel_windowed_into(Window::whole(&a, dims).unwrap(), dest(&mut sobel)).unwrap();
    assert_eq!(out[..45], sobel);
    resampling::crop_into(
        src,
        [1, 1, 2],
        ViewMut::new(&mut out, Shape::new([1, 1, 2]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(out[..2], [112., 113.]);
    resampling::affine_into(
        src,
        [[1., 0., 0., 1.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
        -1.,
        dest(&mut out),
    )
    .unwrap();
    assert_eq!([out[22], out[24], out[45]], [113., -1., 99.]);
    assert_eq!(allocations::count(), before);
}

fn fields<const N: usize>(a: &mut [[f32; 28]; N]) -> [ViewMut<'_, f32, 3>; N] {
    a.each_mut()
        .map(|x| ViewMut::new(x, Shape::new([3; 3]).unwrap()).unwrap())
}

#[test]
fn convolution_automatic_workspace_is_bounded_and_matches_borrowed_storage() {
    let shape = Shape::new([8, 2, 3]).unwrap();
    let data: [u16; 48] = std::array::from_fn(|i| (3 * i + 1) as u16);
    let src = View::new(&data, shape).unwrap();
    let taps = [0.25f32, 0.5, 0.25];
    let fixed = Kernel::new(View::new(&taps, Shape::new([1, 1, 3]).unwrap()).unwrap()).unwrap();
    let separable = Kernel::separable([&[0.5], &[2.], &taps]).unwrap();
    for (kernel, n) in [(fixed, 0), (separable, 24)] {
        assert_eq!(kernel.required_workspace(shape), Ok(n));
        let mut work = [0; 24];
        let mut expected = [99; 49];
        let mut actual = [99; 49];
        let before = allocations::count();
        kernel
            .convolve_with_workspace(
                src,
                &mut work[..n],
                ViewMut::new(&mut expected, shape).unwrap(),
            )
            .unwrap();
        assert_eq!(allocations::count(), before);
        let bytes = allocations::bytes();
        kernel
            .convolve(src, ViewMut::new(&mut actual, shape).unwrap())
            .unwrap();
        assert_eq!(allocations::count() - before, usize::from(n != 0));
        assert_eq!(allocations::bytes() - bytes, n * size_of::<u16>());
        assert_eq!(actual, expected);
        assert_eq!(actual[48], 99);

        let mut wrong = [77; 6];
        let dst = ViewMut::new(&mut wrong, Shape::new([1, 2, 3]).unwrap()).unwrap();
        let before = allocations::count();
        assert_eq!(kernel.convolve(src, dst), Err(ImageError::Layout));
        assert_eq!(allocations::count(), before);
        assert_eq!(wrong, [77; 6]);
    }
}

#[test]
fn stencils_and_prepared_plans() {
    let a: [f32; 27] = std::array::from_fn(|i| {
        let (x, y, z) = (i % 3, i / 3 % 3, i / 9);
        (x * x + 2 * y * y + 3 * z * z + x * y + 2 * x * z + 3 * y * z) as f32
    });
    let src = View::new(&a, Shape::new([3; 3]).unwrap()).unwrap();
    let mut g = [[99.; 28]; 3];
    let mut h = [[99.; 28]; 6];
    let mut lap = [99.; 28];
    let mode = GaussianNumerics::COMPACT_F32;
    let edge = Boundary::default();
    let gaussian = Gaussian::with_options([1.; 3], Some([1; 3]), mode)
        .unwrap()
        .boundary(edge);
    let mut work = vec![0.; gaussian.required_workspace(src.shape()).unwrap()];
    let tensor = StructureTensor::new(None, None).unwrap();
    let mut tmp = vec![
        0.;
        tensor
            .required_workspace(src.shape(), src.region())
            .unwrap()
    ];
    let before = allocations::count();
    let mut bad = fields(&mut g);
    bad[2] = ViewMut::new(&mut lap, Shape::new([1, 3, 3]).unwrap()).unwrap();
    assert_eq!(
        derivatives::gradient_into(src, Boundary::default(), Vector3(bad)),
        Err(ImageError::Layout)
    );
    assert_eq!(g, [[99.; 28]; 3]);
    let planes = [&a[..9], &a[9..18], &a[18..]];
    let win = PlaneWindow::new(Shape::new([3; 3]).unwrap(), 0, &planes).unwrap();
    for b in [Boundary::default(), Boundary::Nearest] {
        derivatives::gradient_into(src, b, Vector3(fields(&mut g))).unwrap();
        derivatives::hessian_into(src, b, SymmetricMatrix3::from_array(fields(&mut h))).unwrap();
        derivatives::laplacian_into(
            src,
            b,
            ViewMut::new(&mut lap, Shape::new([3; 3]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(g.map(|x| x[13]), [5., 8., 11.]);
        assert_eq!(h.map(|x| x[13]), [2., 1., 2., 4., 3., 6.]);
        assert_eq!(lap[13], 12.);
        for z in 0..3 {
            let mut reference = [[0.; 9]; 3];
            derivatives::gradient_plane_with_boundary_into(
                win,
                z,
                b,
                Vector3(reference.each_mut().map(|x| &mut x[..])),
            )
            .unwrap();
            for (dst, r) in g.iter().zip(reference) {
                assert_eq!(dst[z * 9..z * 9 + 9], r);
            }
        }
    }
    assert_eq!(lap[27], 99.);
    assert_eq!(
        tensor.apply_with_workspace(src, &mut [], SymmetricMatrix3::from_array(fields(&mut h))),
        Err(ImageError::Workspace)
    );
    tensor
        .apply_with_workspace(src, &mut tmp, SymmetricMatrix3::from_array(fields(&mut h)))
        .unwrap();
    assert_eq!(h.map(|x| x[13]), [25., 40., 55., 64., 88., 121.]);
    gaussian
        .convolve_with_workspace(
            src,
            &mut work,
            ViewMut::new(&mut lap, Shape::new([3; 3]).unwrap()).unwrap(),
        )
        .unwrap();
    assert_eq!(allocations::count(), before);
    let mut other = [[99.; 28]; 6];
    let mut automatic = [99.; 28];
    let bytes = allocations::bytes();
    gaussian
        .convolve(src, ViewMut::new(&mut automatic, src.shape()).unwrap())
        .unwrap();
    assert_eq!(allocations::bytes() - bytes, work.len() * size_of::<f32>());
    assert_eq!(automatic.map(f32::to_bits), lap.map(f32::to_bits));
    let bytes = allocations::bytes();
    tensor
        .apply(src, SymmetricMatrix3::from_array(fields(&mut other)))
        .unwrap();
    assert_eq!(allocations::bytes() - bytes, tmp.len() * size_of::<f32>());
    assert_eq!(
        other.map(|a| a.map(f32::to_bits)),
        h.map(|a| a.map(f32::to_bits))
    );
    other.fill([99.; 28]);
    structure_tensor_into(
        src,
        None,
        None,
        SymmetricMatrix3::from_array(fields(&mut other)),
    )
    .unwrap();
    assert_eq!(other, h);
    gaussian_into(
        src,
        [1.; 3],
        Some([1; 3]),
        mode,
        edge,
        ViewMut::new(&mut other[0], Shape::new([3; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(other[0], lap);
}

#[test]
fn signed_distance_uses_loaned_storage() {
    let mut mask = [0; 27];
    mask[13] = 1;
    let src = View::new(&mask, Shape::new([3; 3]).unwrap()).unwrap();
    let (n, l) = morphology::distance_scratch_for(src.shape(), 3, 2).unwrap();
    let mut field = vec![0.; n];
    let mut line = vec![0.; l];
    let mut plan = morphology::DistanceWorkspace::new(src.shape(), 3, 2).unwrap();
    let mut a = [99.; 28];
    let mut b = a;
    let before = allocations::count();
    assert_eq!(
        morphology::signed_distance_with_workspace_into(
            src,
            2,
            &mut field[..n - 1],
            &mut line,
            ViewMut::new(&mut a, Shape::new([3; 3]).unwrap()).unwrap()
        ),
        Err(ImageError::Workspace)
    );
    assert_eq!(a, b);
    morphology::signed_distance_with_workspace_into(
        src,
        2,
        &mut field,
        &mut line,
        ViewMut::new(&mut a, Shape::new([3; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    plan.signed_into(
        src,
        ViewMut::new(&mut b, Shape::new([3; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(allocations::count(), before);
    assert_eq!(a, b);
    assert_eq!([a[0], a[12], a[13], a[27]], [3f32.sqrt(), 1., -1., 99.]);
}

#[test]
fn gaussian_default_view_and_windowed_seam() {
    let shape = [3, 1, 1];
    let input = [0.0f32, 1.0, 0.0];
    let src = View::new(&input, Shape::new(shape).unwrap()).unwrap();
    let parts = [
        View::new(&input[..1], Shape::new([1; 3]).unwrap()).unwrap(),
        View::new(&input[1..], Shape::new([2, 1, 1]).unwrap())
            .unwrap()
            .at([1, 0, 0])
            .unwrap(),
    ];
    let window = Window::slabs(src.shape(), 0, &parts).unwrap();
    let g = Gaussian::with_options(
        [1., 0., 0.],
        Some([1, 0, 0]),
        GaussianNumerics::FOUR_SIGMA_F64,
    )
    .unwrap();
    let mut work = vec![0.; g.required_workspace(src.shape()).unwrap()];
    let mut all = [0.; 3];
    let mut seam = [0.; 1];
    let before = allocations::count();
    g.convolve_with_workspace(
        src,
        &mut work,
        ViewMut::new(&mut all, Shape::new(shape).unwrap()).unwrap(),
    )
    .unwrap();
    g.convolve_windowed(
        window,
        &mut work,
        ViewMut::new(&mut seam, Shape::new([1; 3]).unwrap())
            .unwrap()
            .at([1, 0, 0])
            .unwrap(),
    )
    .unwrap();
    assert_eq!(before, allocations::count());
    assert_eq!(all[1], seam[0]);
    assert!(all[1] > all[0] && all[0] > 0.);
}
