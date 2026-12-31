#[path = "../../../tests/support/stretch.rs"]
mod stretching;
use chunkprocessing::Matrix3;
use chunkprocessing::Vector3;
use chunkprocessing::{
    maximum_windowed_into, minimum_windowed_into, statistics::Statistics, Ball, BinaryOp,
    BinaryPlaneWindow, BinaryViewMut, Shape, View, ViewMut, Window,
};
use stretching::stretch;

#[test]
fn integer_casts_saturate_at_both_ends_in_lanes_and_tails() {
    fn check<S: Copy + Into<i64>>(src: &[S])
    where
        u8: chunkprocessing::types::SaturatingFrom<S>,
        i8: chunkprocessing::types::SaturatingFrom<S>,
        u16: chunkprocessing::types::SaturatingFrom<S>,
        i16: chunkprocessing::types::SaturatingFrom<S>,
        u32: chunkprocessing::types::SaturatingFrom<S>,
        i32: chunkprocessing::types::SaturatingFrom<S>,
    {
        macro_rules! dest {
            ($($t:ty),*) => { $(
                let mut out = vec![42 as $t; src.len()+2];
                let shape = Shape::new([src.len() as u64]).unwrap();
                View::new(src, shape).unwrap().saturating_cast_into(ViewMut::new(&mut out[1..=src.len()], shape).unwrap()).unwrap();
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
    Vector3(v)
        .project_into(
            Matrix3([[-1., 4097., 0.], [0., 1., -1.], [1., 0., 0.]]),
            Vector3(dst.each_mut().map(|d| &mut d[..])),
        )
        .unwrap();
    assert_eq!(dst, [[0.; 259], [0.; 259], x]);
    Vector3(v)
        .cross_into(
            Vector3([4097., 1., -1.]),
            Vector3(dst.each_mut().map(|d| &mut d[..])),
        )
        .unwrap();
    assert_eq!(dst, [[-8194.; 259], [33570816.; 259], [0.; 259]]);
    let src = [&[1.0, -0.0, f32::INFINITY, f32::NAN][..]; 3];
    let mut out = [[99.; 4]; 3];
    Vector3(src)
        .project_into(
            Matrix3([[1.; 3]; 3]),
            Vector3(out.each_mut().map(|d| &mut d[..])),
        )
        .unwrap();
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
    for [depth, h, w] in [
        [1, 1, 1],
        [3, 1, 67],
        [2, 5, 1],
        [3, 7, 17],
        [3, 5, 259],
        [3, 5, 511],
        [3, 5, 512],
        [3, 5, 513],
    ] {
        let planes: Vec<Vec<u8>> = (0..depth)
            .map(|z| {
                (0..h * w)
                    .map(|i| u8::from((i * 37 + z * 7) % 23 < 11))
                    .collect()
            })
            .collect();
        let window = BinaryPlaneWindow::from_byte_owners(
            Shape::new([depth as u64, h as u64, w as u64]).unwrap(),
            0,
            &planes,
        )
        .unwrap();
        let mut out = vec![77; h * w + 2];
        let lines = Ball::new(1)
            .unwrap()
            .approximate()
            .decompose()
            .chain(Ball::new(5).unwrap().approximate().decompose().skip(3));
        for (line, [dx, dy, dz]) in lines.zip(directions) {
            for z in 0..depth {
                for op in [BinaryOp::Erode, BinaryOp::Dilate] {
                    line.apply(
                        window,
                        op,
                        z,
                        BinaryViewMut::bytes(
                            &mut out[1..=h * w],
                            Shape::new([h as u64, w as u64]).unwrap(),
                        )
                        .unwrap(),
                    )
                    .unwrap();
                    for i in 0..h * w {
                        let s = if op == BinaryOp::Erode { -1 } else { 1 };
                        let x = (i % w).wrapping_add_signed(s * dx);
                        let y = (i / w).wrapping_add_signed(s * dy);
                        let q = z.wrapping_add_signed(s * dz);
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
        let shape = Shape::new([h as u64, 67]).unwrap();
        let mut out = vec![0.; src.len()];
        for min in [false, true] {
            let op = if min {
                minimum_windowed_into
            } else {
                maximum_windowed_into
            };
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
            let src = BinaryPlaneWindow::from_byte_owners(
                Shape::new([depth as u64, h as u64, w as u64]).unwrap(),
                0,
                &planes,
            )
            .unwrap();
            let directions = [[1, 0, 0], [0, -1, 0], [0, 0, 1]];
            for (line, [dx, dy, dz]) in Ball::new(r)
                .unwrap()
                .approximate()
                .decompose()
                .zip(directions)
            {
                for z in [0, 1, 8, 15, 16] {
                    let mut out = vec![99; h * w];
                    line.apply(
                        src,
                        op,
                        z,
                        BinaryViewMut::bytes(&mut out, Shape::new([h as u64, w as u64]).unwrap())
                            .unwrap(),
                    )
                    .unwrap();
                    for (i, &v) in out.iter().enumerate() {
                        let votes = (0..len).map(|offset| {
                            let t = (offset - (len - 1) / 2)
                                * if op == BinaryOp::Erode { -1 } else { 1 };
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

#[test]
fn narrow_stretch_keeps_fused_rounding_and_active_ranges() {
    let input = [0, 1, 3750u16, 3999, 4000, 4001, u16::MAX, 3750];
    let expected = [255, 255, 23, 7, 7, 7, 7, 23];
    let src: [u16; 260] = std::array::from_fn(|i| input[i % 8]);
    for n in [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 257] {
        let mut dst = [99u8; 260];
        if n > 0 {
            stretch(&src[1..1 + n], [0., 4000.], [255., 7.], &mut dst[1..1 + n]).unwrap();
        }
        for (i, &v) in dst.iter().enumerate() {
            assert_eq!(
                v,
                if (1..=n).contains(&i) {
                    expected[i % 8]
                } else {
                    99
                }
            );
        }
    }
    let mut dst = [0i16; 257];
    let src: [i16; 257] = std::array::from_fn(|i| [i16::MIN, -3, -1, 1, 3, i16::MAX][i % 6]);
    stretch(&src, [-4., 4.], [-2., 2.], &mut dst).unwrap();
    for (i, &v) in dst.iter().enumerate() {
        assert_eq!(v, [-2, -2, 0, 0, 2, 2][i % 6]);
    }
}

#[test]
fn count_noncanonical_bytes_and_partial_words_without_padding_votes() {
    use chunkprocessing::BinaryView;
    for w in [
        1usize, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257, 4097,
    ] {
        let n = 5 * w;
        let shape = chunkprocessing::Shape::new([5, w as u64]).unwrap();
        let mut bytes = vec![255u8; n + 2];
        let pitch = w.div_ceil(64);
        let mut packed = vec![0u64; 5 * pitch + 2];
        packed[0] = u64::MAX;
        packed[1 + 5 * pitch] = u64::MAX;
        let mut expected = 0;
        for i in 0..n {
            bytes[i + 1] = [0, 1, 2, 0, 128, 255, 0][i % 7];
            if bytes[i + 1] != 0 {
                packed[1 + i / w * pitch + i % w / 64] |= 1 << (i % w % 64);
                expected += 1;
            }
        }
        let a = BinaryView::bytes(&bytes[1..=n], shape).unwrap();
        let b = BinaryView::packed(&packed[1..=5 * pitch], shape).unwrap();
        assert_eq!((a.count(), b.count()), (expected, expected));
        if w % 64 != 0 {
            packed[pitch] |= 1 << (w % 64);
            assert!(BinaryView::packed(&packed[1..=5 * pitch], shape).is_err());
        }
    }
}

#[test]
fn packed_count_handles_offset_words_and_vector_remainders() {
    use chunkprocessing::BinaryView;
    for words in [1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 8193] {
        for value in [0, u64::MAX, 0xaaaa_aaaa_aaaa_aaaa] {
            let mut input = vec![value; words + 2];
            input[0] = !value;
            input[words + 1] = !value;
            let mask = BinaryView::packed(
                &input[1..=words],
                chunkprocessing::Shape::new([(words * 64) as u64]).unwrap(),
            )
            .unwrap();
            let per_word = if value == 0 {
                0
            } else if value == u64::MAX {
                64
            } else {
                32
            };
            assert_eq!(mask.count(), words as u64 * per_word);
        }
    }
}

#[test]
fn u16_maximum_matches_direct_votes_at_faces_and_across_planes() {
    use chunkprocessing::{Shape, View};
    for width in [1usize, 15, 16, 17, 31, 32, 33, 257, 511, 512, 513, 1024] {
        let shape = Shape::new([5, 4, width as u64]).unwrap();
        let plane = 4 * width;
        let input: Vec<_> = (0..5 * plane).map(|i| (i * 40499 + 333) as u16).collect();
        let owners: Vec<_> = input.chunks(plane).map(<[_]>::to_vec).collect();
        let views: Vec<_> = owners
            .iter()
            .enumerate()
            .map(|(z, p)| {
                View::new(p, Shape::new([1, 4, width as u64]).unwrap())
                    .unwrap()
                    .at([z as u64, 0, 0])
                    .unwrap()
            })
            .collect();
        for src in [
            Window::whole(&input, shape).unwrap(),
            Window::slabs(shape, 0, &views).unwrap(),
        ] {
            for axes in [[true; 3], [true, false, true], [false, true, false]] {
                for trim in 0..=usize::from(width > 2) {
                    let w = width - 2 * trim;
                    let mut buf = vec![0x6789; 20 * w + 2];
                    let dst =
                        ViewMut::new(&mut buf[1..=20 * w], Shape::new([5, 4, w as u64]).unwrap())
                            .unwrap()
                            .at([0, 0, trim as u64])
                            .unwrap();
                    maximum_windowed_into(src, axes, dst).unwrap();
                    let [rz, ry, rx] = axes.map(usize::from);
                    for (i, &v) in buf[1..=20 * w].iter().enumerate() {
                        let (z, y, x) = (i / (4 * w), i / w % 4, i % w + trim);
                        let mut want = 0;
                        for k in z.saturating_sub(rz)..=(z + rz).min(4) {
                            for j in y.saturating_sub(ry)..=(y + ry).min(3) {
                                for l in x.saturating_sub(rx)..=(x + rx).min(width - 1) {
                                    want = want.max(input[k * plane + j * width + l]);
                                }
                            }
                        }
                        assert_eq!(v, want);
                    }
                    assert_eq!((buf[0], buf[20 * w + 1]), (0x6789, 0x6789));
                }
            }
        }
    }
}

#[test]
fn mixed_byte_statistics_preserve_outer_merge_order() {
    let n = (1 << 20) + 133;
    let buf: Vec<_> = (0..=n).map(|i| ((i * 13 + i / 17) % 256) as u8).collect();
    let data = &buf[1..];
    let signed: Vec<i8> = data.iter().map(|&x| x as i8).collect();
    fn verify<T: chunkprocessing::statistics::StatisticsSample + Into<i64>>(src: &[T]) {
        let mut expected = Statistics::default();
        for block in src.chunks(1 << 20) {
            let n = block.len() as i128;
            let (mut sum, mut sq) = (0i128, 0i128);
            for &x in block {
                let v = i128::from(x.into());
                sum += v;
                sq += v * v;
            }
            let stats = Statistics::of(block);
            assert_eq!(stats.sum, sum as f64);
            assert_eq!(stats.mean, sum as f64 / n as f64);
            assert_eq!(
                stats.variance(),
                (n * sq - sum * sum) as f64 / n as f64 / (n - 1) as f64
            );
            expected.merge(stats).unwrap();
        }
        let got = Statistics::of(src);
        assert_eq!(
            (got.count, got.min, got.max, got.sum),
            (expected.count, expected.min, expected.max, expected.sum)
        );
        assert_eq!(got.mean.to_bits(), expected.mean.to_bits());
        assert_eq!(got.variance().to_bits(), expected.variance().to_bits());
    }
    verify(data);
    verify(&signed);
}

#[test]
fn packed_count_crosses_dispatch_boundary_with_padded_rows() {
    for rows in [15, 16, 17, 33] {
        for offset in 0..4 {
            let mut words = vec![u64::MAX; rows + offset + 1];
            let mut expected = 0;
            for (i, word) in words[offset..offset + rows].iter_mut().enumerate() {
                *word = (i as u64 + 13).wrapping_mul(0x9e3779b97f4a7c15) >> 3;
                for bit in 0..61 {
                    expected += (*word >> bit) & 1;
                }
            }
            let mask = chunkprocessing::BinaryView::packed(
                &words[offset..offset + rows],
                chunkprocessing::Shape::new([rows as u64, 61]).unwrap(),
            )
            .unwrap();
            assert_eq!(mask.count(), expected);
        }
    }
}
