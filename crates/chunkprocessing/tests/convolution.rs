use chunkprocessing::{convolve_plane_into, ImageError};
use chunkprocessing::{PlaneWindow, Shape, View};
use serde_json::{from_str, from_value, Value};

#[test]
fn fractional_rows_preserve_each_rounding_and_clipped_tap() {
    use chunkprocessing::{convolve_windowed_into, View, ViewMut, Window};
    for w in [
        1, 2, 3, 4, 7, 8, 11, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257,
    ] {
        let data: Vec<f32> = (0..9 * w)
            .map(|i| ((i * 103) % 137) as f32 / 23. - 2.)
            .collect();
        let planes: Vec<_> = data.chunks_exact(3 * w).collect();
        for k in [1, 3, 5, 7, 9, 11, 13, 17] {
            let taps: Vec<_> = (0..9 * k)
                .map(|i| ((i * 7) % 29) as f32 / 31. - 0.3)
                .collect();
            let mut out = vec![-99.; 3 * w + 2];
            let mut other = out.clone();
            convolve_plane_into::<f32>(
                PlaneWindow::new(Shape::new([3, 3, w as u64]).unwrap(), 0, &planes).unwrap(),
                1,
                View::new(&taps, Shape::new([3, 3, k as u64]).unwrap()).unwrap(),
                &mut out[1..=3 * w],
            )
            .unwrap();
            let src = Window::whole(&data, Shape::new([3, 3, w as u64]).unwrap()).unwrap();
            let kernel = View::new(&taps, Shape::new([3, 3, k as u64]).unwrap()).unwrap();
            let dst = ViewMut::new(&mut other[1..], Shape::new([1, 3, w as u64]).unwrap())
                .unwrap()
                .at([1, 0, 0])
                .unwrap();
            convolve_windowed_into(src, kernel, dst).unwrap();
            assert_eq!(out[0], -99.);
            assert_eq!(out[3 * w + 1], -99.);
            assert_eq!(out, other);
            for y in 0..3 {
                for x in 0..w {
                    let mut sum = 0.0f32;
                    for (i, &tap) in taps.iter().rev().enumerate() {
                        let yy = y + (i / k) % 3;
                        let xx = x + i % k;
                        if (1..=3).contains(&yy) && (k / 2..w + k / 2).contains(&xx) {
                            sum =
                                planes[i / (3 * k)][(yy - 1) * w + (xx - k / 2)].mul_add(tap, sum);
                        }
                    }
                    assert_eq!(
                        out[1 + y * w + x].to_bits(),
                        sum.to_bits(),
                        "w={w}, k={k}, ({y},{x})"
                    );
                }
            }
        }
    }
}

#[test]
fn float_windows_match_the_reference() {
    let cases: Vec<Value> =
        from_str(include_str!("../../../tests/fixtures/convolution-3d.json")).unwrap();
    for case in cases {
        if case["dtype"] != "float32" && case["id"] != "orientation" {
            continue;
        }
        let shape: [usize; 3] = from_value(case["shape_zyx"].clone()).unwrap();
        let k: [usize; 3] = from_value(case["kernel_shape_zyx"].clone()).unwrap();
        let src: Vec<f32> = from_value(case["input"].clone()).unwrap();
        let expected: Vec<f32> = from_value(case["convolution"].clone()).unwrap();
        let weights: Vec<f32> = from_value(case["weights"].clone()).unwrap();
        let size = shape[1] * shape[2];
        let planes: Vec<_> = src.chunks_exact(size).map(<[f32]>::to_vec).collect();
        for z in 0..shape[0] {
            let start = z.saturating_sub(k[0] / 2);
            let stop = (z + 1 + k[0] / 2).min(shape[0]);
            let window: Vec<_> = planes[start..stop].iter().map(Vec::as_slice).collect();
            let mut out = vec![-99.; size + 2];
            convolve_plane_into::<f32>(
                PlaneWindow::new(Shape::new(shape.map(|n| n as u64)).unwrap(), start, &window)
                    .unwrap(),
                z,
                View::new(&weights, Shape::new(k.map(|n| n as u64)).unwrap()).unwrap(),
                &mut out[1..=size],
            )
            .unwrap();
            assert_eq!(out[1..=size], expected[z * size..(z + 1) * size]);
            assert_eq!((out[0], out[size + 1]), (-99., -99.));
        }
    }
}

#[test]
fn singleton_clips_a_kernel_wider_than_the_image() {
    let mut dst = [0.];
    let mut taps = [1.; 125];
    taps[62] = 3.;
    convolve_plane_into::<f32>(
        PlaneWindow::new(Shape::new([1; 3]).unwrap(), 0, &[&[4.]]).unwrap(),
        0,
        View::new(&taps, Shape::new([5; 3]).unwrap()).unwrap(),
        &mut dst,
    )
    .unwrap();
    assert_eq!(dst, [12.]);
}

#[test]
fn invalid_requests_leave_destination_untouched() {
    let p: &[f32] = &[1., 2.];
    let mut dst = [99.; 2];
    assert_eq!(
        PlaneWindow::new(Shape::new([3, 1, 2]).unwrap(), 0, &[&p[..1]]).unwrap_err(),
        chunkprocessing::ImageError::Buffer
    );
    assert_eq!(
        PlaneWindow::new(
            Shape::new([1, usize::MAX, 2].map(|n| n as u64)).unwrap(),
            0,
            &[p]
        )
        .unwrap_err(),
        chunkprocessing::ImageError::Overflow
    );
    let mut check =
        |shape: [usize; 3], z, views: &[&[f32]], k: [usize; 3], weights: &[f32], error| {
            assert_eq!(
                convolve_plane_into::<f32>(
                    PlaneWindow::new(Shape::new(shape.map(|n| n as u64)).unwrap(), 0, views)
                        .unwrap(),
                    z,
                    View::new(weights, Shape::new(k.map(|n| n as u64)).unwrap()).unwrap(),
                    &mut dst
                ),
                Err(error)
            );
            assert_eq!(dst, [99.; 2]);
        };
    use ImageError::{Coverage, Kernel};
    let shape = [3, 1, 2];
    check(shape, 1, &[p, p], [3, 1, 1], &[1.; 3], Coverage);
    check(shape, 0, &[p], [2, 1, 1], &[1.; 2], Kernel);

    check(shape, 0, &[p], [1; 3], &[f32::NAN], Kernel);
    check(shape, 3, &[p], [1; 3], &[1.], ImageError::Bounds);
    // A short buffer or an overflowing extent is rejected when borrowing the kernel.
    assert!(View::new(&[1f32], Shape::new([3; 3]).unwrap()).is_err());
    assert!(View::<f32, 3>::new(&[], Shape::new([usize::MAX as u64, 3, 1]).unwrap()).is_err());
    assert_eq!(dst, [99.; 2]);
}

#[test]
fn u16_fixtures_use_independent_clipped_planes() {
    let cases: Vec<Value> =
        from_str(include_str!("../../../tests/fixtures/convolution-3d.json")).unwrap();
    for case in cases {
        let shape: [usize; 3] = from_value(case["shape_zyx"].clone()).unwrap();
        let k: [usize; 3] = from_value(case["kernel_shape_zyx"].clone()).unwrap();
        let src: Vec<u16> = from_value(case["input"].clone()).unwrap();
        let expected: Vec<f32> = from_value(case["convolution"].clone()).unwrap();
        let weights: Vec<f32> = from_value(case["weights"].clone()).unwrap();
        let area = shape[1] * shape[2];
        let planes: Vec<_> = src.chunks_exact(area).map(<[u16]>::to_vec).collect();
        for z in 0..shape[0] {
            let lo = z.saturating_sub(k[0] / 2);
            let hi = (z + 1 + k[0] / 2).min(shape[0]);
            let rows: Vec<_> = planes[lo..hi].iter().map(Vec::as_slice).collect();
            let mut output = vec![47; area + 2];
            convolve_plane_into::<u16>(
                PlaneWindow::new(Shape::new(shape.map(|n| n as u64)).unwrap(), lo, &rows).unwrap(),
                z,
                View::new(&weights, Shape::new(k.map(|n| n as u64)).unwrap()).unwrap(),
                &mut output[1..=area],
            )
            .unwrap();
            for i in 0..area {
                assert_eq!(
                    output[i + 1],
                    expected[z * area + i].round_ties_even() as u16
                );
            }
            assert_eq!((output[0], output[area + 1]), (47, 47));
        }
    }
}

#[test]
fn u16_contracts_before_rounding_and_saturates_once() {
    for w in [3, 127, 128, 129, 263] {
        let mut src = vec![7; w];
        let mut dst = vec![42; w];
        for i in (0..w).step_by(2) {
            src[i] = 1;
        }
        convolve_plane_into::<u16>(
            PlaneWindow::new(Shape::new([1, 1, w as u64]).unwrap(), 0, &[&src]).unwrap(),
            0,
            View::new(&[0., 1. / 7., -0.5], Shape::new([1, 1, 3]).unwrap()).unwrap(),
            &mut dst,
        )
        .unwrap();
        for i in (1..w).step_by(2) {
            assert_eq!(dst[i], 1);
        }
    }
    let mut dst = [99; 3];
    for (taps, expected) in [
        ([0., 1., -0.5], [1, 65534, 0]),
        ([0., f32::MAX, 0.], [65535; 3]),
        ([0., -f32::MAX, 0.], [0; 3]),
    ] {
        convolve_plane_into::<u16>(
            PlaneWindow::new(Shape::new([1, 1, 3]).unwrap(), 0, &[&[1, 65535, 1]]).unwrap(),
            0,
            View::new(&taps, Shape::new([1, 1, 3]).unwrap()).unwrap(),
            &mut dst,
        )
        .unwrap();
        assert_eq!(dst, expected);
    }
    for taps in [&[f32::NAN][..], &[f32::INFINITY], &[1., 2.]] {
        assert_eq!(
            convolve_plane_into::<u16>(
                PlaneWindow::new(Shape::new([1, 1, 3]).unwrap(), 0, &[&[1, 2, 3]]).unwrap(),
                0,
                View::new(taps, Shape::new([1, 1, taps.len() as u64]).unwrap()).unwrap(),
                &mut dst
            ),
            Err(ImageError::Kernel)
        );
    }
    assert_eq!(
        convolve_plane_into::<u16>(
            PlaneWindow::new(Shape::new([3, 1, 3]).unwrap(), 0, &[&[1, 2, 3]]).unwrap(),
            1,
            View::new(&[1.; 3], Shape::new([3, 1, 1]).unwrap()).unwrap(),
            &mut dst
        ),
        Err(ImageError::Coverage)
    );
    assert_eq!(dst, [0; 3]);
}

// StackProcessing 05a9e98d working tree, AxisProbe.fsx, Random(42),
// 31x17x11. The first failing Y6 and Z6 supports in source f32 bits.
// Keep the legacy split results to expose accidental changes in contraction.
#[test]
fn sixth_difference_axis_rounding_witnesses() {
    let taps = [1., -6., 15., -20., 15., -6., 1.];
    for (axis, samples, split, fused) in [
        (
            1,
            [
                3194116517, 1050135299, 3210632473, 3209836153, 1035193195, 1055597504, 3186852698,
            ],
            3190268557,
            3190268669,
        ),
        (
            0,
            [
                1064278207, 1064394048, 3202258977, 3212239764, 3208445090, 3200954225, 1065159915,
            ],
            1051464446,
            1051464508,
        ),
    ] {
        let line = samples.map(f32::from_bits);
        let reference = line.iter().zip(taps).fold(0., |s, (&x, w)| x.mul_add(w, s));
        assert_eq!(reference.to_bits(), fused);
        let mut shape = [1; 3];
        shape[axis] = 7;
        let planes: Vec<_> = line.chunks(shape[1]).collect();
        let mut dst = [0.; 7];
        convolve_plane_into::<f32>(
            PlaneWindow::new(Shape::new(shape.map(|n| n as u64)).unwrap(), 0, &planes).unwrap(),
            shape[0] / 2,
            View::new(&taps, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap(),
            &mut dst[..shape[1]],
        )
        .unwrap();
        let center = dst[shape[1] / 2];
        let legacy = line.iter().zip(taps).fold(0., |s, (&x, w)| s + x * w);
        assert_eq!(legacy.to_bits(), split);
        assert!((legacy - reference).abs() > 1e-6 + 1e-6 * reference.abs());
        assert_eq!(center.to_bits(), fused);

        // Repeat on X, width-one Y and Z, including a seam through the support.
        use chunkprocessing::{derivatives::partial_windowed_into, Shape, View, ViewMut, Window};
        for direction in 0..3 {
            let mut extent = [1; 3];
            extent[direction] = 7;
            let mut a = extent;
            a[direction] = 2;
            let mut b = extent;
            b[direction] = 5;
            let mut origin = [0; 3];
            origin[direction] = 2;
            let parts = [
                View::new(&line[..2], Shape::new(a).unwrap()).unwrap(),
                View::new(&line[2..], Shape::new(b).unwrap())
                    .unwrap()
                    .at(origin)
                    .unwrap(),
            ];
            let src = Window::slabs(Shape::new(extent).unwrap(), direction, &parts).unwrap();
            let mut result = [0.; 7];
            partial_windowed_into(
                src,
                direction,
                6,
                ViewMut::new(&mut result, Shape::new(extent).unwrap()).unwrap(),
            )
            .unwrap();
            assert_eq!(result[3].to_bits(), fused);
        }

        // Retain the original multi-column axis case.
        use chunkprocessing::{convolve_axis_plane_into, Axis};
        let rows: Vec<_> = line.iter().flat_map(|&x| [x, 0.]).collect();
        let height = shape[1];
        let inputs: Vec<_> = rows.chunks(2 * height).collect();
        let mut output = [0.; 14];
        convolve_axis_plane_into(
            PlaneWindow::new(
                Shape::new([shape[0], height, 2].map(|n| n as u64)).unwrap(),
                0,
                &inputs,
            )
            .unwrap(),
            shape[0] / 2,
            if axis == 1 { Axis::Y } else { Axis::Z },
            &taps,
            &mut output[..2 * height],
        )
        .unwrap();
        assert_eq!(output[2 * (height / 2)].to_bits(), fused);
    }
}

#[test]
fn fixed_float_planes_preserve_fused_cancellation_at_edges_and_interior() {
    use chunkprocessing::{convolve_into, correlate_into, ViewMut};

    // 4097² = 16785409. Separately rounding the product or visiting
    // the center before the previous row would lose the final unit.
    let mut input = [-16_785_408f32; 2 * 67];
    input[67..].fill(4097.);
    let shape = Shape::new([2, 67]).unwrap();
    let src = View::new(&input, shape).unwrap();
    for width in [3, 5] {
        let mut taps = vec![0f32; 3 * width];
        taps[width / 2] = 1.;
        taps[width + width / 2] = 4097.;
        let dims = Shape::new([3, width as u64]).unwrap();
        for flip in [false, true] {
            let mut out = [f32::NAN; 2 * 67];
            let dst = ViewMut::new(&mut out, shape).unwrap();
            let kernel = View::new(&taps, dims).unwrap();
            if flip {
                convolve_into(src, kernel, dst).unwrap();
            } else {
                correlate_into(src, kernel, dst).unwrap();
            }
            assert_eq!(out[..67], [-16_785_408f32 * 4097.; 67]);
            assert_eq!(out[67..], [1.; 67]);
            taps.reverse();
        }
    }
}
