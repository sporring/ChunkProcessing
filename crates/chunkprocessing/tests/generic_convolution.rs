use chunkprocessing::*;
use std::fmt::Debug;

// Tiny integer products make every partial sum exact in both precisions.
// The nonzero taps include opposing corners and a diagonal across XY seams.
fn layouts<T: ConvolutionSample + PartialEq + Debug + TryFrom<u8>>(weights: [T::Weight; 27]) {
    // All fixtures and exact sums fit in 0..=111, independently of kernel rounding.
    let sample = |n: u8| T::try_from(n).ok().unwrap();
    const W: usize = 131;
    const H: usize = 3;
    const A: usize = H * W;
    let shape = Shape::new([3, H as u64, W as u64]).unwrap();
    let src: Vec<_> = (0..3 * A)
        .map(|i| sample(((i * 19 + 3) % 11) as u8))
        .collect();
    let mut expected = Vec::new();
    for z in 0..3i32 {
        for y in 0..H as i32 {
            for x in 0..W as i32 {
                let read = |z: i32, y: i32, x: i32| {
                    if (0..3).contains(&z)
                        && (0..H as i32).contains(&y)
                        && (0..W as i32).contains(&x)
                    {
                        src[z as usize * A + y as usize * W + x as usize].into() as i32
                    } else {
                        0
                    }
                };
                let n = read(z + 1, y + 1, x + 1)
                    + 2 * read(z, y, x)
                    + 3 * read(z, y - 1, x + 1)
                    + 4 * read(z - 1, y - 1, x - 1);
                expected.push(sample(u8::try_from(n).unwrap()));
            }
        }
    }
    let owners: Vec<_> = src.chunks(A).map(<[_]>::to_vec).collect();
    let planes: Vec<_> = owners
        .iter()
        .enumerate()
        .map(|(z, p)| {
            View::new(p, Shape::new([1, H as u64, W as u64]).unwrap())
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let mut cells = Vec::new();
    for (z, p) in owners.iter().enumerate() {
        for (y, r) in p.chunks(W).enumerate() {
            for (i, c) in r.chunks(13).enumerate() {
                cells.push(
                    View::new(c, Shape::new([1, 1, c.len() as u64]).unwrap())
                        .unwrap()
                        .at([z as u64, y as u64, (13 * i) as u64])
                        .unwrap(),
                );
            }
        }
    }
    let dense = Window::whole(&src, shape).unwrap();
    let singleton = [View::new(&src, shape).unwrap()];
    for window in [
        dense,
        Window::slabs(shape, 0, &singleton).unwrap(),
        Window::slabs(shape, 0, &planes).unwrap(),
        Window::grid(shape, Shape::new([1, 1, 13]).unwrap(), &cells).unwrap(),
    ] {
        let guard = sample(111);
        let mut dst = vec![guard; src.len() + 1];
        convolve_windowed_into(
            window,
            View::new(&weights, Shape::new([3; 3]).unwrap()).unwrap(),
            ViewMut::new(&mut dst, shape).unwrap(),
        )
        .unwrap();
        assert_eq!(&dst[..src.len()], expected);
        assert_eq!(dst[src.len()], guard);
        let mut part = vec![guard; H * (W + 2)];
        let view = ViewMut::strided(
            &mut part,
            Shape::new([1, H as u64, (W - 2) as u64]).unwrap(),
            [H * (W + 2), W + 2, 1],
        )
        .unwrap()
        .at([1, 0, 1])
        .unwrap();
        convolve_windowed_into(
            window,
            View::new(&weights, Shape::new([3; 3]).unwrap())
                .unwrap()
                .at([7; 3])
                .unwrap(),
            view,
        )
        .unwrap();
        for (i, row) in part.chunks(W + 2).enumerate() {
            assert_eq!(&row[..W - 2], &expected[A + i * W + 1..A + (i + 1) * W - 1]);
            assert_eq!(row[W - 2..], [guard; 4]);
        }
    }
    for z in 0usize..3 {
        let mut dst = vec![T::default(); A];
        convolve_plane_into(
            PlaneWindow::from_owners(
                Shape::new([3, H as u64, W as u64]).unwrap(),
                z.saturating_sub(1),
                &owners[z.saturating_sub(1)..(z + 2).min(3)],
            )
            .unwrap(),
            z,
            View::new(&weights, Shape::new([3; 3]).unwrap()).unwrap(),
            &mut dst,
        )
        .unwrap();
        assert_eq!(dst, expected[z * A..(z + 1) * A]);
    }
}

#[test]
fn convolution_and_correlation_have_opposite_offsets() -> Result<(), ImageError> {
    for dims in [[1, 1, 3], [1, 3, 1], [3, 1, 1]] {
        let shape = Shape::new(dims)?;
        let src = View::new(&[10f32, 20., 30.], shape)?;
        let weights = [1., 2., 3.];
        let k = View::new(&weights, shape)?;
        let mut out = [0.; 3];
        convolve_into(src, k, ViewMut::new(&mut out, shape)?)?;
        assert_eq!(out, [40., 100., 120.]);
        correlate_into(src, k, ViewMut::new(&mut out, shape)?)?;
        assert_eq!(out, [80., 140., 80.]);
        assert_eq!(weights, [1., 2., 3.]);
    }
    Ok(())
}

#[test]
fn asymmetric_volume_all_types_and_partitions() {
    let mut w = [0f32; 27];
    w[0] = 1.;
    w[13] = 2.;
    w[15] = 3.;
    w[26] = 4.;
    layouts::<u8>(w);
    layouts::<i8>(w);
    layouts::<u16>(w);
    layouts::<i16>(w);
    layouts::<f32>(w);
    layouts::<i32>(w);
    layouts::<u32>(w);
    layouts::<f64>(w.map(f64::from));
}

#[test]
fn wide_precision_across_axis_plane_and_window() {
    macro_rules! difference {
        ($src:expr,$w:expr,$expected:expr) => {{
            let src = $src;
            let weights = $w;
            for (axis, dims) in [
                (Axis::X, [1, 1, 3]),
                (Axis::Y, [1, 3, 1]),
                (Axis::Z, [3, 1, 1]),
            ] {
                let shape = dims.map(|n| n as u64);
                let mut out = src;
                convolve_windowed_into(
                    Window::whole(&src, Shape::new(shape).unwrap()).unwrap(),
                    View::new(&weights, Shape::new(shape).unwrap()).unwrap(),
                    ViewMut::new(&mut out, Shape::new(shape).unwrap()).unwrap(),
                )
                .unwrap();
                assert_eq!(out[1], $expected);
                let z = usize::from(axis == Axis::Z);
                let n = 3 / dims[0];
                let p: Vec<_> = src.chunks_exact(n).collect();
                for fixed in [false, true] {
                    let mut dst = src;
                    if fixed {
                        convolve_plane_into(
                            PlaneWindow::new(Shape::new(dims.map(|n| n as u64)).unwrap(), 0, &p)
                                .unwrap(),
                            z,
                            View::new(&weights, Shape::new(dims.map(|n| n as u64)).unwrap())
                                .unwrap(),
                            &mut dst[..n],
                        )
                        .unwrap();
                    } else {
                        convolve_axis_plane_into(
                            PlaneWindow::new(Shape::new(dims.map(|n| n as u64)).unwrap(), 0, &p)
                                .unwrap(),
                            z,
                            axis,
                            &weights,
                            &mut dst[..n],
                        )
                        .unwrap();
                    }
                    assert_eq!(&dst[..n], &out[z * n..(z + 1) * n]);
                }
            }
        }};
    }
    difference!([16_777_217i32, 1, -16_777_216], [1f32; 3], 2);
    difference!([u32::MAX, 1, u32::MAX - 1], [-1f32, 1., 1.], 2);
    difference!([1f64, 1., 1.], [1f64, f64::EPSILON, -1.], f64::EPSILON);
    difference!([1u32, 3, 5], [0f32, 0.5, 0.], 2);
}

#[test]
fn explicit_wide_profile_and_errors() {
    let src = Window::whole(&[5u8], Shape::new([1; 3]).unwrap()).unwrap();
    let k = View::new(&[0.1f32], Shape::new([1; 3]).unwrap()).unwrap();
    let mut dst = [77u8];
    convolve_windowed_into(
        src,
        k,
        ViewMut::new(&mut dst, Shape::new([1; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [0]);
    correlate_windowed_into(
        src,
        k,
        ViewMut::new(&mut dst, Shape::new([1; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [0]);
    correlate_wide_windowed_into(
        src,
        k,
        ViewMut::new(&mut dst, Shape::new([1; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [1]);
    let incomplete = Window::singleton(
        Shape::new([2, 1, 1]).unwrap(),
        View::new(&[5u8], Shape::new([1; 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        convolve_windowed_into(
            incomplete,
            View::new(&[1.; 3], Shape::new([3, 1, 1]).unwrap()).unwrap(),
            ViewMut::new(&mut dst, Shape::new([1; 3]).unwrap()).unwrap()
        ),
        Err(ImageError::Coverage)
    );
    assert_eq!(dst, [1]);
    let mut d = [42f64];
    assert_eq!(
        convolve_plane_into(
            PlaneWindow::from_owners(Shape::new([1; 3]).unwrap(), 0, &[[0.]]).unwrap(),
            0,
            View::new(&[f64::NAN], Shape::new([1; 3]).unwrap()).unwrap(),
            &mut d
        ),
        Err(ImageError::Kernel)
    );
    assert_eq!(
        convolve_axis_plane_into(
            PlaneWindow::from_owners(Shape::new([1; 3]).unwrap(), 0, &[[0.]]).unwrap(),
            0,
            Axis::X,
            &[f64::INFINITY],
            &mut d
        ),
        Err(ImageError::Kernel)
    );
    assert_eq!(d, [42.]);
}

#[test]
fn short_taps_and_fallback_preserve_high_bits_across_block_edges() {
    // All products and partial sums fit in 36 significant bits. Use signed
    // integer arithmetic as an independent oracle for cancellation and clipping.
    for width in [1, 2, 3, 4, 5, 63, 64, 65, 66, 127, 129, 130] {
        let line: Vec<u32> = (0..width)
            .map(|i| u32::MAX - (i as u32 * 37) % 109)
            .collect();
        let shape = [1, 1, width];
        let dims = shape.map(|n| n as u64);
        for n in [3, 5, 7] {
            let weights = [-1f32, 2., -1., 1., -1., 3., -4.];
            let w = &weights[..n];
            let expected: Vec<_> = (0..width)
                .map(|x| {
                    let mut sum = 0i64;
                    for (i, &k) in w.iter().rev().enumerate() {
                        if let Some(&v) = line.get((x + i).wrapping_sub(n / 2)) {
                            sum += i64::from(v) * k as i64;
                        }
                    }
                    sum.clamp(0, i64::from(u32::MAX)) as u32
                })
                .collect();
            let mut out = vec![42u32; width];
            convolve_plane_into(
                PlaneWindow::new(Shape::new(shape.map(|n| n as u64)).unwrap(), 0, &[&line])
                    .unwrap(),
                0,
                View::new(w, Shape::new([1, 1, n as u64]).unwrap()).unwrap(),
                &mut out,
            )
            .unwrap();
            assert_eq!(out, expected);
            out.fill(42);
            convolve_axis_plane_into(
                PlaneWindow::new(Shape::new(shape.map(|n| n as u64)).unwrap(), 0, &[&line])
                    .unwrap(),
                0,
                Axis::X,
                w,
                &mut out,
            )
            .unwrap();
            assert_eq!(out, expected);
            let kernel = View::new(w, Shape::new([1, 1, n as u64]).unwrap()).unwrap();
            let src = Window::whole(&line, Shape::new(dims).unwrap()).unwrap();
            for (x, &want) in expected.iter().enumerate() {
                let mut one = [42u32];
                let dst = ViewMut::new(&mut one, Shape::new([1; 3]).unwrap())
                    .unwrap()
                    .at([0, 0, x as u64])
                    .unwrap();
                convolve_windowed_into(src, kernel, dst).unwrap();
                assert_eq!(one[0], want);
            }
        }
    }
}
