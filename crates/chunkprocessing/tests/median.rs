use chunkprocessing::{filters::median_into, ImageError, ImageView, ImageViewMut, Shape, Window};

fn center(a: &[f32]) -> u32 {
    let mut dst = [99.];
    let out = ImageViewMut::new(&mut dst, [1; 3])
        .unwrap()
        .at([1; 3])
        .unwrap();
    median_into(Window::whole(a, [3; 3]).unwrap(), 1, out, &mut [0.; 27]).unwrap();
    dst[0].to_bits()
}

#[test]
fn float_order_is_independent_of_position() {
    for (nan, want) in [(0x7fc00007, 2f32), (0xffc00007, 1f32)] {
        for i in 0..27 {
            let mut a = vec![1.; 13];
            a.extend([2.; 13]);
            a.insert(i, f32::from_bits(nan));
            assert_eq!(center(&a), want.to_bits(), "position {i}");
        }
    }
    let mut a = [f32::NEG_INFINITY; 27];
    a[14..].fill(f32::INFINITY);
    a[12..15].copy_from_slice(&[0., -0., -0.]);
    assert_eq!(center(&a), (-0f32).to_bits());
    a[14] = 0.;
    assert_eq!(center(&a), 0);
    for (i, x) in a.iter_mut().enumerate() {
        *x = f32::from_bits(0x7fc00000 + (26 - i) as u32);
    }
    assert_eq!(center(&a), 0x7fc0000d);
}

// Independent full sort, including every zero outside the domain.
fn oracle(a: &[i32], [d, h, w]: [usize; 3], r: usize) -> Vec<i32> {
    let mut output = vec![];
    let r = r as isize;
    for z in 0..d as isize {
        for y in 0..h as isize {
            for x in 0..w as isize {
                let mut values = vec![];
                for k in z - r..=z + r {
                    for j in y - r..=y + r {
                        for i in x - r..=x + r {
                            values.push(
                                if (k as usize) < d && (j as usize) < h && (i as usize) < w {
                                    a[(k as usize * h + j as usize) * w + i as usize]
                                } else {
                                    0
                                },
                            );
                        }
                    }
                }
                values.sort();
                output.push(values[values.len() / 2]);
            }
        }
    }
    output
}

#[test]
fn borrowed_rows_and_fragmented_grid_match_sorted_cube() {
    let dims = [5, 4, 11];
    let shape = Shape::new(dims).unwrap();
    let a: Vec<_> = (0..220)
        .map(|i| match i % 29 {
            0 => i32::MIN,
            1 => i32::MAX,
            _ => i * 41 % 37 - 18,
        })
        .collect();
    let owners: Vec<_> = a.chunks(88).map(<[_]>::to_vec).collect();
    let views: Vec<_> = owners
        .iter()
        .enumerate()
        .map(|(i, p)| {
            ImageView::new(p, [(p.len() / 44) as u64, 4, 11])
                .unwrap()
                .at([i as u64 * 2, 0, 0])
                .unwrap()
        })
        .collect();
    let cells: Vec<_> = a
        .iter()
        .enumerate()
        .map(|(i, v)| {
            ImageView::new(std::slice::from_ref(v), [1; 3])
                .unwrap()
                .at([(i / 44) as u64, (i / 11 % 4) as u64, (i % 11) as u64])
                .unwrap()
        })
        .collect();
    let mut padded = vec![999; 260];
    for (i, p) in a.chunks(11).enumerate() {
        padded[i * 13..i * 13 + 11].copy_from_slice(p);
    }
    let single = [ImageView::strided(&padded, dims, [52, 13, 1]).unwrap()];
    for r in [0usize, 1, 2, 3, 4, 8] {
        let expected = oracle(&a, [5, 4, 11], r);
        let n = (2 * r + 1).pow(3);
        let mut scratch = vec![42; n + 1];
        for src in [
            Window::whole(&a, dims).unwrap(),
            Window::slabs(shape, 0, &single).unwrap(),
            Window::slabs(shape, 0, &views).unwrap(),
            Window::grid(shape, [1; 3], &cells).unwrap(),
        ] {
            let mut actual = [99; 221];
            for (i, out) in actual[..220].chunks_mut(132).enumerate() {
                let dst = ImageViewMut::new(out, [(out.len() / 44) as u64, 4, 11])
                    .unwrap()
                    .at([3 * i as u64, 0, 0])
                    .unwrap();
                median_into(src, r, dst, &mut scratch).unwrap();
            }
            assert_eq!(&actual[..220], expected);
            assert_eq!((actual[220], scratch[n]), (99, 42));
            let mut tile = [99; 16];
            let dst = ImageViewMut::strided(&mut tile, [1, 2, 6], [16, 8, 1])
                .unwrap()
                .at([2, 1, 3])
                .unwrap();
            median_into(src, r, dst, &mut scratch).unwrap();
            assert_eq!(tile[..6], expected[102..108]);
            assert_eq!(tile[8..14], expected[113..119]);
            assert_eq!([tile[6], tile[7], tile[14], tile[15]], [99; 4]);
        }
    }
}

#[test]
fn missing_halo_and_overflow_leave_storage_untouched() {
    let src = Window::dense(
        Shape::new([3; 3]).unwrap(),
        ImageView::new(&[1u16; 9], [1, 3, 3])
            .unwrap()
            .at([1, 0, 0])
            .unwrap(),
    )
    .unwrap();
    let mut scratch = [17; 27];
    let mut dst = [23; 9];
    for (r, err) in [
        (1, ImageError::Coverage),
        (usize::MAX, ImageError::Overflow),
    ] {
        let out = ImageViewMut::new(&mut dst, [1, 3, 3])
            .unwrap()
            .at([1, 0, 0])
            .unwrap();
        assert_eq!(median_into(src, r, out, &mut scratch), Err(err));
        assert_eq!(dst, [23; 9]);
        assert_eq!(scratch, [17; 27]);
    }
}

#[test]
fn wide_support_exceeds_the_row_table_without_changing_the_median() {
    let data: Vec<u16> = (1..=2197).rev().collect();
    let input = Window::whole(&data, [13; 3]).unwrap();
    let mut dst = [0];
    let out = ImageViewMut::new(&mut dst, [1; 3])
        .unwrap()
        .at([6; 3])
        .unwrap();
    median_into(input, 6, out, &mut [0; 2197]).unwrap();
    assert_eq!(dst, [1099]);
    // The Rust window API has no foreign descriptor cap.
    let out = ImageViewMut::new(&mut dst, [1; 3]).unwrap();
    median_into(input, 32, out, &mut vec![0; 65usize.pow(3)]).unwrap();
    assert_eq!(dst, [0]);
}

#[test]
fn cube_size_and_high_coordinates() {
    use chunkprocessing::filters::median_scratch_len;
    assert_eq!(median_scratch_len(0), Ok(1));
    assert_eq!(median_scratch_len(31), Ok(250047));
    assert_eq!(
        median_scratch_len(usize::MAX / 2),
        Err(ImageError::Overflow)
    );
    let origin = [u64::MAX - 3; 3];
    let a: Vec<_> = (1u8..=27).collect();
    let src = Window::dense(
        Shape::new([u64::MAX; 3]).unwrap(),
        ImageView::new(&a, [3; 3]).unwrap().at(origin).unwrap(),
    )
    .unwrap();
    let mut dst = [99; 2];
    let out = ImageViewMut::new(&mut dst, [1, 1, 2])
        .unwrap()
        .at([u64::MAX - 2; 3])
        .unwrap();
    median_into(src, 1, out, &mut [0; 27]).unwrap();
    assert_eq!(dst, [14, 8]);
}

#[test]
fn singleton_axes_use_logical_extents_and_exact_scratch() {
    use chunkprocessing::filters::{median_scratch_len_for, median_with_boundary_into};
    use chunkprocessing::Boundary;
    let a = [7u16, 1, 6, 9, 2];
    for dims in [[5, 1, 1], [1, 5, 1], [1, 1, 5]] {
        let domain = Shape::new(dims).unwrap();
        let axis = dims.iter().position(|&n| n == 5).unwrap();
        let parts: Vec<_> = a
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let mut start = [0; 3];
                start[axis] = i as u64;
                ImageView::new(std::slice::from_ref(x), [1; 3])
                    .unwrap()
                    .at(start)
                    .unwrap()
            })
            .collect();
        let single = [ImageView::new(&a, dims).unwrap()];
        for input in [
            Window::whole(&a, dims).unwrap(),
            Window::slabs(domain, axis, &single).unwrap(),
            Window::slabs(domain, axis, &parts).unwrap(),
        ] {
            assert_eq!(median_scratch_len_for(domain, 1), Ok(3));
            let mut scratch = [77; 4];
            let mut out = [99; 5];
            median_into(
                input,
                1,
                ImageViewMut::new(&mut out, dims).unwrap(),
                &mut scratch,
            )
            .unwrap();
            assert_eq!(out, [1, 6, 6, 6, 2]);
            median_with_boundary_into(
                input,
                1,
                Boundary::Reflect,
                ImageViewMut::new(&mut out, dims).unwrap(),
                &mut scratch,
            )
            .unwrap();
            assert_eq!(out, [7, 6, 6, 6, 2]);
            assert_eq!(scratch[3], 77);
        }
    }
    for dims in [[1, 3, 3], [3, 1, 3], [3, 3, 1]] {
        let src = Window::whole(&[1, 2, 3, 4, 5, 6, 7, 8, 9], dims).unwrap();
        let mut out = [99; 9];
        let mut scratch = [77; 9];
        assert_eq!(median_scratch_len_for(src.shape(), 1), Ok(9));
        assert_eq!(
            median_into(
                src,
                1,
                ImageViewMut::new(&mut out, dims).unwrap(),
                &mut scratch[..8]
            ),
            Err(ImageError::Workspace)
        );
        assert_eq!((out, scratch), ([99; 9], [77; 9]));
        median_into(
            src,
            1,
            ImageViewMut::new(&mut out, dims).unwrap(),
            &mut scratch,
        )
        .unwrap();
        assert_eq!(out, [0, 2, 0, 2, 5, 3, 0, 5, 0]);
    }
    for bits in [0x80000000, 0x7fa12345, 0xffc54321] {
        let a = [f32::from_bits(bits)];
        let mut out = [99.];
        let input = Window::whole(&a, [1; 3]).unwrap();
        assert_eq!(median_scratch_len_for(input.shape(), 31), Ok(1));
        median_into(
            input,
            31,
            ImageViewMut::new(&mut out, [1; 3]).unwrap(),
            &mut [0.],
        )
        .unwrap();
        assert_eq!(out[0].to_bits(), bits);
    }
}
