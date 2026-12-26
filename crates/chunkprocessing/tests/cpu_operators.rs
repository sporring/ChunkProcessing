use chunkprocessing::{
    binary_lines, components, intensity::saturating_cast_into, maximum_into, minimum_into,
    reductions::Statistics, BinaryOp, PlaneWindow, ViewMut, Window,
};

#[test]
fn integer_casts_saturate_at_both_ends_in_lanes_and_tails() {
    fn check<S: Copy + Into<i64>>(src: &[S])
    where
        u8: chunkprocessing::intensity::SaturatingFrom<S>,
        i8: chunkprocessing::intensity::SaturatingFrom<S>,
        u16: chunkprocessing::intensity::SaturatingFrom<S>,
        i16: chunkprocessing::intensity::SaturatingFrom<S>,
        u32: chunkprocessing::intensity::SaturatingFrom<S>,
        i32: chunkprocessing::intensity::SaturatingFrom<S>,
    {
        macro_rules! dest {
            ($($t:ty),*) => { $(
                let mut out = vec![42 as $t; src.len()+2];
                saturating_cast_into(src, &mut out[1..=src.len()]).unwrap();
                for (&v, &d) in src.iter().zip(&out[1..]) {
                    let x = v.into();
                    let expected = <$t>::try_from(x).unwrap_or(if x < 0 { <$t>::MIN } else { <$t>::MAX });
                    assert_eq!(d,expected);
                }
                assert_eq!((out[0], out[src.len()+1]),(42,42));
            )* };
        }
        dest!(u8, i8, u16, i16, u32, i32);
    }
    let edges = [
        i32::MIN as i64,
        -65536,
        -32769,
        -32768,
        -129,
        -128,
        -1,
        0,
        1,
        127,
        128,
        255,
        256,
        32767,
        32768,
        65535,
        65536,
        16777217,
        i32::MAX as i64,
        2147483648,
        u32::MAX as i64,
    ];
    let a: [i64; 259] = std::array::from_fn(|i| edges[i % edges.len()]);
    check(&a.map(|x| x as u8));
    check(&a.map(|x| x as i8));
    check(&a.map(|x| x as u16));
    check(&a.map(|x| x as i16));
    check(&a.map(|x| x as u32));
    check(&a.map(|x| x as i32));
}

#[test]
fn byte_statistics_keep_exact_integer_partial_sums() {
    for size in [1 << 15, 1 << 16, 1 << 20] {
        for n in size - 1..=size + 1 {
            let mut u = vec![255u8; n];
            let mut s = vec![i8::MIN; n];
            for v in [Statistics::of(&u), Statistics::of(&s)] {
                assert_eq!(v.variance(), 0.);
                assert_eq!(v.sum, v.min * n as f64);
            }
            // One sample differs by 255, giving sample variance 255²/n.
            u[n - 1] = 0;
            s[n - 1] = 127;
            let (a, b) = (Statistics::of(&u), Statistics::of(&s));
            assert_eq!(a.sum, 255. * (n - 1) as f64);
            assert_eq!(b.sum, -128. * n as f64 + 255.);
            for v in [a, b] {
                assert_eq!(v.count, n as u64);
                assert_eq!(v.max - v.min, 255.);
                assert!((v.variance() - 65025. / n as f64).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn vector_products_keep_separate_rounding_and_operand_order() {
    // (4097 * 4097) rounds down to 16785408. Fusing the product
    // with subtraction can change a zero into a unit residual.
    let x = [16785408f32; 259];
    let y = [4097f32; 259];
    let mut dst = [[99.; 259]; 3];
    let v = [&x[..], &y[..], &y[..]];
    components::project_into(
        v,
        [[-1., 4097., 0.], [0., 1., -1.], [1., 0., 0.]],
        dst.each_mut().map(|d| &mut d[..]),
    )
    .unwrap();
    assert_eq!(dst, [[0.; 259], [0.; 259], x]);
    components::cross_into(v, [4097., 1., -1.], dst.each_mut().map(|d| &mut d[..])).unwrap();
    assert_eq!(dst, [[-8194.; 259], [33570816.; 259], [0.; 259]]);
    let src = [&[1.0, -0.0, f32::INFINITY, f32::NAN][..]; 3];
    let mut out = [[99.; 4]; 3];
    components::project_into(src, [[1.; 3]; 3], out.each_mut().map(|d| &mut d[..])).unwrap();
    for [a, b, c, d] in out {
        assert_eq!(a, 3.);
        assert_eq!(b.to_bits(), (-0.0f32).to_bits());
        assert_eq!(c, f32::INFINITY);
        assert!(d.is_nan());
    }
}

#[test]
fn two_tap_binary_lines_respect_signed_offsets_and_zero_faces() {
    // Axis lines at radius 1, then face and body diagonals at radius 5.
    let directions = [
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [-1, 1, 0],
        [-1, 0, -1],
        [1, 0, -1],
        [0, 1, 1],
        [0, -1, 1],
        [-1, -1, -1],
        [1, 1, -1],
        [1, -1, 1],
        [-1, 1, 1],
    ];
    for [depth, h, w] in [[1, 1, 1], [3, 1, 67], [2, 5, 1], [3, 7, 17], [3, 5, 259]] {
        let planes: Vec<Vec<u8>> = (0..depth)
            .map(|z| {
                (0..h * w)
                    .map(|i| u8::from((i * 37 + z * 7) % 23 < 11))
                    .collect()
            })
            .collect();
        let window = PlaneWindow::from_owners([depth, h, w], 0, &planes).unwrap();
        let mut out = vec![77; h * w + 2];
        let lines = binary_lines(1)
            .unwrap()
            .chain(binary_lines(5).unwrap().skip(3));
        for (line, [dx, dy, dz]) in lines.zip(directions) {
            for z in 0..depth {
                for op in [BinaryOp::Erode, BinaryOp::Dilate] {
                    line.apply_into(op, window, z, &mut out[1..=h * w]).unwrap();
                    for i in 0..h * w {
                        let x = (i % w).wrapping_add_signed(dx);
                        let y = (i / w).wrapping_add_signed(dy);
                        let q = z.wrapping_add_signed(dz);
                        let b = if x < w && y < h && q < depth {
                            planes[q][y * w + x]
                        } else {
                            0
                        };
                        let a = planes[z][i];
                        let expected = if op == BinaryOp::Dilate {
                            a.max(b)
                        } else {
                            a.min(b)
                        };
                        assert_eq!(out[1 + i], expected);
                    }
                    assert_eq!((out[0], out[h * w + 1]), (77, 77));
                }
            }
        }
    }
}

#[test]
fn total_order_survives_short_groups_and_vector_tails() {
    let values = [
        0xffc00042, 0xff800000, 0x80000000, 0, 0x7f800000, 0x7fc00075,
    ];
    for h in 1..=4 {
        let src: Vec<_> = (0..h * 67).map(|i| f32::from_bits(values[i % 6])).collect();
        let shape = [h as u64, 67];
        let mut out = vec![0.; src.len()];
        for min in [false, true] {
            let op = if min { minimum_into } else { maximum_into };
            op(
                Window::whole(&src, shape).unwrap(),
                [true; 2],
                ViewMut::new(&mut out, shape).unwrap(),
            )
            .unwrap();
            for (i, d) in out.iter().enumerate() {
                let votes = src
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| {
                        (i / 67).abs_diff(j / 67) <= 1 && (i % 67).abs_diff(j % 67) <= 1
                    })
                    .map(|(_, x)| *x);
                let want = if min {
                    votes.min_by(f32::total_cmp)
                } else {
                    votes.max_by(f32::total_cmp)
                };
                assert_eq!(d.to_bits(), want.unwrap().to_bits());
            }
        }
    }
}

#[test]
fn signed_line_offsets_preserve_each_longer_pass_at_physical_edges() {
    // At radius 2 the X, -Y and Z passes have four taps. At radius
    // 32 they have fourteen, so check both anchors with one oracle.
    let [depth, h, w] = [17, 19, 23];
    let mut planes: Vec<Vec<u8>> = (0..depth)
        .map(|z| {
            (0..h * w)
                .map(|p| u8::from((p * 3 + z * 13) % 43 == 7))
                .collect()
        })
        .collect();
    for op in [BinaryOp::Dilate, BinaryOp::Erode] {
        for (r, len) in [(2, 4), (3, 3), (32, 14)] {
            let src = PlaneWindow::from_owners([depth, h, w], 0, &planes).unwrap();
            let directions = [[1, 0, 0], [0, -1, 0], [0, 0, 1]];
            for (line, [dx, dy, dz]) in binary_lines(r).unwrap().zip(directions) {
                for z in [0, 1, 8, 15, 16] {
                    let mut out = vec![99; h * w];
                    line.apply_into(op, src, z, &mut out).unwrap();
                    for (i, &v) in out.iter().enumerate() {
                        let votes = (0..len).map(|offset| {
                            let t = offset - (len - 1) / 2;
                            let x = (i % w).wrapping_add_signed(t * dx);
                            let y = (i / w).wrapping_add_signed(t * dy);
                            let q = z.wrapping_add_signed(t * dz);
                            if x < w && y < h && q < depth {
                                planes[q][y * w + x]
                            } else {
                                0
                            }
                        });
                        let expected = if op == BinaryOp::Dilate {
                            votes.max()
                        } else {
                            votes.min()
                        };
                        assert_eq!(v, expected.unwrap());
                    }
                }
            }
        }
        for b in planes.iter_mut().flatten() {
            *b ^= 1;
        }
    }
}
