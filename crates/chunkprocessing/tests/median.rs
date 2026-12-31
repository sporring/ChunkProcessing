use chunkprocessing::{median::median_windowed_into, ImageError, Shape, View, ViewMut, Window};

fn center(a: &[f32]) -> u32 {
    let mut dst = [99.];
    let out = ViewMut::new(&mut dst, Shape::new([1; 3]).unwrap())
        .unwrap()
        .at([1; 3])
        .unwrap();
    median_windowed_into(
        Window::whole(a, Shape::new([3; 3]).unwrap()).unwrap(),
        1,
        &mut [0.; 27],
        out,
    )
    .unwrap();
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
    let shape = Shape::new([5, 4, 11]).unwrap();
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
            View::new(p, Shape::new([(p.len() / 44) as u64, 4, 11]).unwrap())
                .unwrap()
                .at([i as u64 * 2, 0, 0])
                .unwrap()
        })
        .collect();
    let cells: Vec<_> = a
        .iter()
        .enumerate()
        .map(|(i, v)| {
            View::new(std::slice::from_ref(v), Shape::new([1; 3]).unwrap())
                .unwrap()
                .at([(i / 44) as u64, (i / 11 % 4) as u64, (i % 11) as u64])
                .unwrap()
        })
        .collect();
    let mut padded = vec![999; 260];
    for (i, p) in a.chunks(11).enumerate() {
        padded[i * 13..i * 13 + 11].copy_from_slice(p);
    }
    let single = [View::strided(&padded, shape, [52, 13, 1]).unwrap()];
    for r in [0usize, 1, 2, 3, 4, 8] {
        let expected = oracle(&a, [5, 4, 11], r);
        let n = (2 * r + 1).pow(3);
        let mut scratch = vec![42; n + 1];
        for src in [
            Window::whole(&a, shape).unwrap(),
            Window::slabs(shape, 0, &single).unwrap(),
            Window::slabs(shape, 0, &views).unwrap(),
            Window::grid(shape, Shape::new([1; 3]).unwrap(), &cells).unwrap(),
        ] {
            let mut actual = [99; 221];
            for (i, out) in actual[..220].chunks_mut(132).enumerate() {
                let dst = ViewMut::new(out, Shape::new([(out.len() / 44) as u64, 4, 11]).unwrap())
                    .unwrap()
                    .at([3 * i as u64, 0, 0])
                    .unwrap();
                median_windowed_into(src, r, &mut scratch, dst).unwrap();
            }
            assert_eq!(&actual[..220], expected);
            assert_eq!((actual[220], scratch[n]), (99, 42));
            let mut tile = [99; 16];
            let dst = ViewMut::strided(&mut tile, Shape::new([1, 2, 6]).unwrap(), [16, 8, 1])
                .unwrap()
                .at([2, 1, 3])
                .unwrap();
            median_windowed_into(src, r, &mut scratch, dst).unwrap();
            assert_eq!(tile[..6], expected[102..108]);
            assert_eq!(tile[8..14], expected[113..119]);
            assert_eq!([tile[6], tile[7], tile[14], tile[15]], [99; 4]);
        }
    }
}

#[test]
fn missing_halo_and_overflow_leave_storage_untouched() {
    let src = Window::singleton(
        Shape::new([3; 3]).unwrap(),
        View::new(&[1u16; 9], Shape::new([1, 3, 3]).unwrap())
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
        let out = ViewMut::new(&mut dst, Shape::new([1, 3, 3]).unwrap())
            .unwrap()
            .at([1, 0, 0])
            .unwrap();
        assert_eq!(median_windowed_into(src, r, &mut scratch, out), Err(err));
        assert_eq!(dst, [23; 9]);
        assert_eq!(scratch, [17; 27]);
    }
}

#[test]
fn wide_support_exceeds_the_row_table_without_changing_the_median() {
    let data: Vec<u16> = (1..=2197).rev().collect();
    let input = Window::whole(&data, Shape::new([13; 3]).unwrap()).unwrap();
    let mut dst = [0];
    let out = ViewMut::new(&mut dst, Shape::new([1; 3]).unwrap())
        .unwrap()
        .at([6; 3])
        .unwrap();
    median_windowed_into(input, 6, &mut [0; 2197], out).unwrap();
    assert_eq!(dst, [1099]);
    // The Rust window API has no foreign descriptor cap.
    let out = ViewMut::new(&mut dst, Shape::new([1; 3]).unwrap()).unwrap();
    median_windowed_into(input, 32, &mut vec![0; 65usize.pow(3)], out).unwrap();
    assert_eq!(dst, [0]);
}

#[test]
fn cube_size_and_high_coordinates() {
    use chunkprocessing::median::median_scratch_len;
    assert_eq!(median_scratch_len(0), Ok(1));
    assert_eq!(median_scratch_len(31), Ok(250047));
    assert_eq!(
        median_scratch_len(usize::MAX / 2),
        Err(ImageError::Overflow)
    );
    let origin = [u64::MAX - 3; 3];
    let a: Vec<_> = (1u8..=27).collect();
    let src = Window::singleton(
        Shape::new([u64::MAX; 3]).unwrap(),
        View::new(&a, Shape::new([3; 3]).unwrap())
            .unwrap()
            .at(origin)
            .unwrap(),
    )
    .unwrap();
    let mut dst = [99; 2];
    let out = ViewMut::new(&mut dst, Shape::new([1, 1, 2]).unwrap())
        .unwrap()
        .at([u64::MAX - 2; 3])
        .unwrap();
    median_windowed_into(src, 1, &mut [0; 27], out).unwrap();
    assert_eq!(dst, [14, 8]);
}

#[test]
fn singleton_axes_use_logical_extents_and_exact_scratch() {
    use chunkprocessing::median::{median_scratch_len_for, median_with_boundary_windowed_into};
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
                View::new(std::slice::from_ref(x), Shape::new([1; 3]).unwrap())
                    .unwrap()
                    .at(start)
                    .unwrap()
            })
            .collect();
        let single = [View::new(&a, domain).unwrap()];
        for input in [
            Window::whole(&a, domain).unwrap(),
            Window::slabs(domain, axis, &single).unwrap(),
            Window::slabs(domain, axis, &parts).unwrap(),
        ] {
            assert_eq!(median_scratch_len_for(domain, 1), Ok(3));
            let mut scratch = [77; 4];
            let mut out = [99; 5];
            median_windowed_into(
                input,
                1,
                &mut scratch,
                ViewMut::new(&mut out, domain).unwrap(),
            )
            .unwrap();
            assert_eq!(out, [1, 6, 6, 6, 2]);
            median_with_boundary_windowed_into(
                input,
                1,
                Boundary::Reflect,
                &mut scratch,
                ViewMut::new(&mut out, domain).unwrap(),
            )
            .unwrap();
            assert_eq!(out, [7, 6, 6, 6, 2]);
            assert_eq!(scratch[3], 77);
        }
    }
    for dims in [[1, 3, 3], [3, 1, 3], [3, 3, 1]] {
        let src = Window::whole(&[1, 2, 3, 4, 5, 6, 7, 8, 9], Shape::new(dims).unwrap()).unwrap();
        let mut out = [99; 9];
        let mut scratch = [77; 9];
        assert_eq!(median_scratch_len_for(src.shape(), 1), Ok(9));
        assert_eq!(
            median_windowed_into(
                src,
                1,
                &mut scratch[..8],
                ViewMut::new(&mut out, Shape::new(dims).unwrap()).unwrap()
            ),
            Err(ImageError::Workspace)
        );
        assert_eq!((out, scratch), ([99; 9], [77; 9]));
        median_windowed_into(
            src,
            1,
            &mut scratch,
            ViewMut::new(&mut out, Shape::new(dims).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [0, 2, 0, 2, 5, 3, 0, 5, 0]);
    }
    for bits in [0x80000000, 0x7fa12345, 0xffc54321] {
        let a = [f32::from_bits(bits)];
        let mut out = [99.];
        let input = Window::whole(&a, Shape::new([1; 3]).unwrap()).unwrap();
        assert_eq!(median_scratch_len_for(input.shape(), 31), Ok(1));
        median_windowed_into(
            input,
            31,
            &mut [0.],
            ViewMut::new(&mut out, Shape::new([1; 3]).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(out[0].to_bits(), bits);
    }
}

use chunkprocessing::{
    median::{
        median_plane_into, median_preferred_scratch_len, median_scratch_len_for,
        median_with_boundary_windowed_into, MedianOutput, MedianSample,
    },
    Boundary,
};

#[test]
fn preferred_counts_are_typed_and_optional() {
    let shape = Shape::new([9, 11, 129]).unwrap();
    for (r, byte, word) in [
        (0, 1, 1),
        (1, 27, 27),
        (2, 16384, 32768),
        (3, 16384, 65536),
        (4, 729, 729),
    ] {
        assert_eq!(median_preferred_scratch_len::<u8>(shape, r), Ok(byte));
        assert_eq!(median_preferred_scratch_len::<u16>(shape, r), Ok(word));
        assert_eq!(
            median_preferred_scratch_len::<f32>(shape, r),
            median_scratch_len_for(shape, r)
        );
    }
    assert_eq!(
        median_preferred_scratch_len::<u16>(Shape::new([1, 4, 5]).unwrap(), 3),
        Ok(49)
    );
    assert_eq!(
        median_preferred_scratch_len::<u8>(shape, usize::MAX),
        Err(ImageError::Overflow)
    );
}

fn rules<T: Default>() -> [Boundary<T>; 5] {
    [
        Boundary::default(),
        Boundary::Reflect,
        Boundary::Mirror,
        Boundary::Nearest,
        Boundary::Periodic,
    ]
}

// Independent full-sort oracle. Fold one boundary crossing at a time.
fn fold<T: Copy>(mut i: isize, n: usize, b: Boundary<T>) -> Option<usize> {
    let n = n as isize;
    while i < 0 || i >= n {
        i = match b {
            Boundary::Constant(_) => return None,
            Boundary::Reflect => {
                if i < 0 {
                    -1 - i
                } else {
                    2 * n - 1 - i
                }
            }
            Boundary::Mirror if n == 1 => 0,
            Boundary::Mirror => {
                if i < 0 {
                    -i
                } else {
                    2 * n - 2 - i
                }
            }
            Boundary::Nearest => i.clamp(0, n - 1),
            Boundary::Periodic => {
                if i < 0 {
                    i + n
                } else {
                    i - n
                }
            }
        };
    }
    Some(i as usize)
}

fn integer_planes<T>(planes: Vec<Vec<T>>, h: usize, w: usize)
where
    f32: MedianOutput<T>,
    T: MedianSample + Ord + std::fmt::Debug + From<u8> + Into<f32>,
{
    let d = planes.len();
    let dims = [d as u64, h as u64, w as u64];
    let shape = Shape::new(dims).unwrap();
    let flat = planes.concat();
    let views: Vec<_> = planes
        .iter()
        .enumerate()
        .map(|(z, p)| {
            View::new(p, Shape::new([1, dims[1], dims[2]]).unwrap())
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let slabs = Window::slabs(shape, 0, &views).unwrap();
    let sentinel = T::from(245);
    for r in 1..=3 {
        let n = median_scratch_len_for(shape, r).unwrap();
        let preferred = median_preferred_scratch_len::<T>(shape, r).unwrap();
        let mut work = vec![sentinel; preferred + 2];
        for b in rules() {
            let mut expected = Vec::new();
            for z in 0..d {
                for y in 0..h {
                    for x in 0..w {
                        let mut votes = Vec::with_capacity(n);
                        let support = |i: usize| i as isize - r as isize..=i as isize + r as isize;
                        for k in support(z) {
                            for j in support(y) {
                                for i in support(x) {
                                    votes.push(
                                        match (fold(k, d, b), fold(j, h, b), fold(i, w, b)) {
                                            (Some(k), Some(j), Some(i)) => planes[k][j * w + i],
                                            _ => T::default(),
                                        },
                                    );
                                }
                            }
                        }
                        votes.sort_unstable();
                        expected.push(votes[n / 2]);
                    }
                }
            }
            let mut out = vec![sentinel; expected.len() + 2];
            for src in [slabs, Window::whole(&flat, shape).unwrap()] {
                work.fill(sentinel);
                median_with_boundary_windowed_into(
                    src,
                    r,
                    b,
                    &mut work[1..],
                    ViewMut::new(&mut out[1..], shape).unwrap(),
                )
                .unwrap();
                assert_eq!(&out[1..=expected.len()], expected);
                assert_eq!((out[0], out[expected.len() + 1]), (sentinel, sentinel));
                assert_eq!((work[0], work[preferred + 1]), (sentinel, sentinel));
                if r > 1 {
                    assert!(work[n + 1..=preferred].iter().any(|&v| v != sentinel));
                }
            }
            let mut floats = vec![0f32; expected.len()];
            chunkprocessing::median::median_output_windowed_into(
                slabs,
                r,
                b,
                &mut work,
                ViewMut::new(&mut floats, shape).unwrap(),
            )
            .unwrap();
            assert!(floats.iter().zip(&expected).all(|(&x, &v)| x == v.into()));
            if b == Boundary::default() {
                for z in (0..d).rev() {
                    let first = z.saturating_sub(r);
                    let src = chunkprocessing::PlaneWindow::from_owners(
                        chunkprocessing::Shape::new([d as u64, h as u64, w as u64]).unwrap(),
                        first,
                        &planes[first..=(z + r).min(d - 1)],
                    )
                    .unwrap();
                    let dst = &mut out[1..=h * w];
                    dst.fill(sentinel);
                    work.fill(sentinel);
                    assert_eq!(
                        median_plane_into(
                            src,
                            z,
                            r,
                            &mut work[..n - 1],
                            ViewMut::new(dst, Shape::new([h as u64, w as u64]).unwrap()).unwrap()
                        ),
                        Err(ImageError::Workspace)
                    );
                    assert!(dst.iter().chain(&work).all(|&v| v == sentinel));
                    for len in [n, preferred.saturating_sub(1).max(n), preferred + 2] {
                        dst.fill(sentinel);
                        median_plane_into(
                            src,
                            z,
                            r,
                            &mut work[..len],
                            ViewMut::new(dst, Shape::new([h as u64, w as u64]).unwrap()).unwrap(),
                        )
                        .unwrap();
                        assert_eq!(dst, &expected[z * h * w..(z + 1) * h * w]);
                        let used = if len < preferred { n } else { preferred };
                        assert!(work[used..].iter().all(|&v| v == sentinel));
                    }
                }
            }
        }
    }
    assert_eq!(flat, planes.concat());
}

#[test]
fn full_sort_at_integer_histogram_seams_and_vector_tails() {
    let mut seed = 99u32;
    for (d, h, w) in [(2, 2, 2), (4, 5, 19), (7, 4, 131)] {
        let input: Vec<Vec<u16>> = (0..d)
            .map(|_| {
                (0..h * w)
                    .map(|i| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        match i % 7 {
                            0 => 0,
                            1 => 65535,
                            2 => 255,
                            3 => 256,
                            _ => (seed >> 16) as u16,
                        }
                    })
                    .collect()
            })
            .collect();
        integer_planes(
            input
                .iter()
                .map(|p| p.iter().map(|&v| v as u8).collect())
                .collect(),
            h,
            w,
        );
        integer_planes(input, h, w);
    }
    integer_planes(vec![vec![255u8; 9 * 17]; 7], 9, 17);
    integer_planes(vec![vec![65535u16; 9 * 17]; 7], 9, 17);
}

#[test]
fn preferred_workspace_on_x_fragments_and_partial_thick_slabs() {
    let shape = Shape::new([5, 6, 69]).unwrap();
    let area = 6 * 69;
    let input: Vec<u8> = (0..5 * area).map(|i| (i * 191 + i / 7) as u8).collect();
    let slabs = [
        View::new(&input[..area * 2], Shape::new([2, 6, 69]).unwrap()).unwrap(),
        View::new(&input[area * 2..], Shape::new([3, 6, 69]).unwrap())
            .unwrap()
            .at([2, 0, 0])
            .unwrap(),
    ];
    let fragments = [
        View::strided(&input, Shape::new([5, 6, 21]).unwrap(), [area, 69, 1]).unwrap(),
        View::strided(&input[21..], Shape::new([5, 6, 48]).unwrap(), [area, 69, 1])
            .unwrap()
            .at([0, 0, 21])
            .unwrap(),
    ];
    for r in 1..=3 {
        let n = median_scratch_len_for(shape, r).unwrap();
        let mut work = vec![99; median_preferred_scratch_len::<u8>(shape, r).unwrap()];
        for b in rules() {
            let mut expected = vec![0; 5 * area];
            median_with_boundary_windowed_into(
                Window::whole(&input, shape).unwrap(),
                r,
                b,
                &mut work[..n],
                ViewMut::new(&mut expected, shape).unwrap(),
            )
            .unwrap();
            let mut actual = vec![0; 5 * area];
            work.fill(99);
            median_with_boundary_windowed_into(
                Window::slabs(shape, 2, &fragments).unwrap(),
                r,
                b,
                &mut work,
                ViewMut::new(&mut actual, shape).unwrap(),
            )
            .unwrap();
            assert_eq!(actual, expected);
            assert!(work[n..].iter().all(|&v| v == 99));
            let src = Window::slabs(shape, 0, &slabs).unwrap();
            actual.fill(73);
            for (i, dst) in actual.chunks_mut(3 * area).enumerate() {
                let out =
                    ViewMut::new(dst, Shape::new([(dst.len() / area) as u64, 6, 69]).unwrap())
                        .unwrap()
                        .at([(3 * i) as u64, 0, 0])
                        .unwrap();
                median_with_boundary_windowed_into(src, r, b, &mut work, out).unwrap();
            }
            assert_eq!(actual, expected);
            let mut tile = [73; 2 * 8];
            work.fill(99);
            let dst = ViewMut::new(&mut tile, Shape::new([1, 2, 8]).unwrap())
                .unwrap()
                .at([2, 3, 58])
                .unwrap();
            median_with_boundary_windowed_into(src, r, b, &mut work, dst).unwrap();
            for (y, row) in tile.as_chunks::<8>().0.iter().enumerate() {
                let first = 2 * area + (3 + y) * 69 + 58;
                assert_eq!(row, &expected[first..first + 8]);
            }
            assert!(work[n..].iter().all(|&v| v == 99));
        }
    }
}

#[test]
fn float_sliding_ranks_match_full_sort_and_split_outputs() {
    // Includes both extreme order keys, signaling and quiet NaNs, signed
    // zeros, ties, subnormals, infinities and uncorrelated bit patterns.
    let bits = [
        0,
        0x80000000,
        1,
        0x80000001,
        0x7f800000,
        0xff800000,
        0x7f800001,
        0xff800007,
        0x7fc00003,
        0xffc00012,
        u32::MAX,
        0x7fffffff,
    ];
    let mut seed = 71u32;
    for (d, h, w) in [(2, 2, 2), (4, 5, 11), (7, 8, 33)] {
        let planes: Vec<Vec<_>> = (0..d)
            .map(|_| {
                (0..h * w)
                    .map(|i| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        f32::from_bits(if i % 3 == 0 {
                            seed
                        } else {
                            bits[(seed >> 8) as usize % bits.len()]
                        })
                    })
                    .collect()
            })
            .collect();
        let dims = [d as u64, h as u64, w as u64];
        let shape = Shape::new(dims).unwrap();
        let flat = planes.concat();
        let dense = Window::whole(&flat, shape).unwrap();
        let views: Vec<_> = planes
            .iter()
            .enumerate()
            .map(|(z, p)| {
                View::new(p, Shape::new([1, dims[1], dims[2]]).unwrap())
                    .unwrap()
                    .at([z as u64, 0, 0])
                    .unwrap()
            })
            .collect();
        let slabs = Window::slabs(shape, 0, &views).unwrap();
        for r in 1..=3 {
            let n = (2 * r + 1usize).pow(3);
            let mut work = vec![42.; n + 2];
            for b in rules() {
                let mut expected = Vec::new();
                let mut votes = Vec::with_capacity(n);
                let support = |i: usize| i as isize - r as isize..=i as isize + r as isize;
                for z in 0..d {
                    for y in 0..h {
                        for x in 0..w {
                            votes.clear();
                            for k in support(z) {
                                for j in support(y) {
                                    for i in support(x) {
                                        votes.push(
                                            match (fold(k, d, b), fold(j, h, b), fold(i, w, b)) {
                                                (Some(k), Some(j), Some(i)) => planes[k][j * w + i],
                                                _ => 0.,
                                            },
                                        );
                                    }
                                }
                            }
                            votes.sort_unstable_by(f32::total_cmp);
                            expected.push(votes[n / 2].to_bits());
                        }
                    }
                }
                let mut out = vec![42.; flat.len() + 2];
                for src in [dense, slabs] {
                    out.fill(42.);
                    median_with_boundary_windowed_into(
                        src,
                        r,
                        b,
                        &mut work[1..],
                        ViewMut::new(&mut out[1..], shape).unwrap(),
                    )
                    .unwrap();
                    assert!(out[1..]
                        .iter()
                        .map(|v| v.to_bits())
                        .take(flat.len())
                        .eq(expected.iter().copied()));
                    assert_eq!((out[0], out[flat.len() + 1]), (42., 42.));
                }
                for z in (0..d).rev() {
                    let want = &expected[z * h * w..][..h * w];
                    if b == Boundary::default() {
                        let first = z.saturating_sub(r);
                        let src = chunkprocessing::PlaneWindow::from_owners(
                            chunkprocessing::Shape::new([d as u64, h as u64, w as u64]).unwrap(),
                            first,
                            &planes[first..=(z + r).min(d - 1)],
                        )
                        .unwrap();
                        let dst = &mut out[1..=h * w];
                        dst.fill(42.);
                        median_plane_into(
                            src,
                            z,
                            r,
                            &mut work[1..],
                            ViewMut::new(dst, Shape::new([h as u64, w as u64]).unwrap()).unwrap(),
                        )
                        .unwrap();
                        assert!(dst.iter().map(|v| v.to_bits()).eq(want.iter().copied()));
                    }
                    // A partial XY destination forces the general selection path.
                    for (left, len) in [(0, w / 2), (w / 2, w - w / 2)] {
                        let part = &mut out[..h * len];
                        part.fill(42.);
                        let dst =
                            ViewMut::new(part, Shape::new([1, h as u64, len as u64]).unwrap())
                                .unwrap()
                                .at([z as u64, 0, left as u64])
                                .unwrap();
                        median_with_boundary_windowed_into(slabs, r, b, &mut work[1..], dst)
                            .unwrap();
                        for (row, reference) in part.chunks_exact(len).zip(want.chunks_exact(w)) {
                            assert!(row
                                .iter()
                                .map(|v| v.to_bits())
                                .eq(reference[left..][..len].iter().copied()));
                        }
                    }
                }
                assert_eq!((work[0], work[n + 1]), (42., 42.));
            }
        }
    }
}

#[test]
fn float_plane_specialization_keeps_minimum_workspace() {
    for r in 1usize..=3 {
        assert_eq!(
            f32::plane_kernel::<f32>(r).map(|(n, _)| n),
            Some((2 * r + 1).pow(3))
        );
    }
}
