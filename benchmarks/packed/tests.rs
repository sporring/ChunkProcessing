use super::bits::*;
use chunkprocessing::Shape;
use chunkprocessing::{Ball, BinaryOp, BinaryPlaneWindow, BinaryViewMut};

#[test]
fn bit_order_and_half_words() {
    for w in [
        1usize, 2, 7, 8, 31, 32, 63, 64, 65, 127, 128, 129, 257, 1023, 1024, 1025, 2049,
    ] {
        let v: Vec<_> = (0..3 * w)
            .map(|i| [0, 4, 3, 5, u16::MAX, 0, 9][i % 7])
            .collect();
        let mask: Vec<_> = v.iter().map(|&x| u8::from(x >= 4)).collect();
        let pitch = w.div_ceil(64);
        let mut a = vec![u64::MAX; pitch * 3 + 2];
        for threshold in 0..3 {
            a.fill(u64::MAX);
            let d = &mut a[1..=pitch * 3];
            if threshold == 2 {
                threshold_blocked_into(&v, 4, w, d);
            } else if threshold == 1 {
                threshold_into(&v, 4, w, d);
            } else {
                pack_into(&mask, w, d);
            }
            for (i, &word) in d.iter().enumerate() {
                let x = (i % pitch) * 64;
                let start = (i / pitch) * w + x;
                let expected = (0..(w - x).min(64))
                    .map(|j| u64::from(mask[start + j]) << j)
                    .sum::<u64>();
                assert_eq!(word, expected);
            }
            let mut out = vec![42; 3 * w + 2];
            unpack_into(d, w, &mut out[1..=3 * w]);
            assert_eq!(out[1..=3 * w], mask);
            assert_eq!(
                (out[0], out[3 * w + 1], a[0], a[3 * pitch + 1]),
                (42, 42, u64::MAX, u64::MAX)
            );
        }
    }
}

#[test]
fn every_line_matches_original() {
    let mut state = 0x5ca1ab1eu32;
    for w in [1usize, 2, 7, 63, 64, 65, 127, 128, 129, 257, 1025] {
        for [d, h] in [[1, 1], [5, 7]] {
            let shape = [d, h, w];
            let words = h * w.div_ceil(64);
            for op in [BinaryOp::Dilate, BinaryOp::Erode] {
                let planes: Vec<Vec<_>> = (0..d)
                    .map(|_| {
                        (0..w * h)
                            .map(|_| {
                                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                                u8::from(state >> 30 == 0) ^ u8::from(op == BinaryOp::Erode)
                            })
                            .collect()
                    })
                    .collect();
                let packed: Vec<_> = planes
                    .iter()
                    .map(|a| {
                        let mut b = vec![0; words];
                        pack_into(a, w, &mut b);
                        b
                    })
                    .collect();
                for r in [1, 2, 3, 5] {
                    let plan = lines(r);
                    assert_eq!(
                        plan.len(),
                        Ball::new(r).unwrap().approximate().decompose().count()
                    );
                    for (line, reference) in plan
                        .iter()
                        .zip(Ball::new(r).unwrap().approximate().decompose())
                    {
                        for z in 0..d {
                            let range = reference.input_range(op, d, z).unwrap();
                            let bytes = BinaryPlaneWindow::from_byte_owners(
                                Shape::new(shape.map(|n| n as u64)).unwrap(),
                                range.start,
                                &planes[range.clone()],
                            )
                            .unwrap();
                            let mut a = vec![42; w * h];
                            reference
                                .apply(
                                    bytes,
                                    op,
                                    z,
                                    BinaryViewMut::bytes(
                                        &mut a,
                                        Shape::new([h as u64, w as u64]).unwrap(),
                                    )
                                    .unwrap(),
                                )
                                .unwrap();
                            let mut b = vec![!0; words + 2];
                            let src: Vec<_> =
                                packed[range.clone()].iter().map(Vec::as_slice).collect();
                            line.apply(op, shape, z, range.start, &src, &mut b[1..=words]);
                            let mut out = vec![42; w * h];
                            unpack_into(&b[1..=words], w, &mut out);
                            assert_eq!((b[0], b[words + 1]), (!0, !0));
                            if w % 64 != 0 {
                                for row in b[1..=words].chunks_exact(w.div_ceil(64)) {
                                    assert_eq!(row.last().unwrap() >> (w % 64), 0);
                                }
                            }
                            assert!(a == out, "{line:?} {shape:?} {op:?} z={z}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn ring_outputs_match_full_volume_passes() {
    use crate::stream::Stream;
    use chunkprocessing::BinaryFilter::*;
    for shape in [[1, 1, 1], [9, 5, 65], [33, 11, 129]] {
        let [depth, h, w] = shape;
        let input: Vec<Vec<u8>> = (0..depth)
            .map(|z| {
                (0..h * w)
                    .map(|i| u8::from((i % w / 9 + i / w / 5 + z / 6) % 3 == 1))
                    .collect()
            })
            .collect();
        for r in [1, 2, 3, 5] {
            for op in [Dilate, Erode, Open, Close] {
                let mut expected = input.clone();
                let mut tmp = vec![vec![0; h * w]; depth];
                for (kind, line) in Ball::new(r).unwrap().approximate().passes(op) {
                    let src = BinaryPlaneWindow::from_byte_owners(
                        Shape::new(shape.map(|n| n as u64)).unwrap(),
                        0,
                        &expected,
                    )
                    .unwrap();
                    for (z, dst) in tmp.iter_mut().enumerate() {
                        line.apply(
                            src,
                            kind,
                            z,
                            BinaryViewMut::bytes(dst, Shape::new([h as u64, w as u64]).unwrap())
                                .unwrap(),
                        )
                        .unwrap();
                    }
                    std::mem::swap(&mut tmp, &mut expected);
                }
                let mut pack = Stream::<u64>::new(shape, op, r, false);
                let mut byte = Stream::<u8>::new(shape, op, r, true);
                let mut scratch = vec![vec![0; h * w.div_ceil(64)]];
                let mut output = vec![vec![9; h * w]; depth];
                for _ in 0..2 {
                    let before = crate::allocations::count();
                    byte.run(&input, |_, _| unreachable!(), &mut tmp, |_, _| {});
                    pack.run(
                        &[],
                        |z, b| pack_into(&input[z], w, b),
                        &mut scratch,
                        |z, v| unpack_into(v, w, &mut output[z]),
                    );
                    assert_eq!(before, crate::allocations::count());
                    assert!(tmp == expected && output == expected);
                }
            }
        }
    }
}

#[test]
fn count_chain_matches_byte_planes() {
    for shape in [
        [1, 1, 1],
        [21, 21, 63],
        [31, 32, 64],
        [32, 33, 65],
        [33, 41, 1025],
    ] {
        crate::pipeline::trial(shape, 0);
    }
}
