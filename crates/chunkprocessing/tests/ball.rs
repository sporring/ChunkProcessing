use chunkprocessing::{
    morphology::{Ball, BinaryFilter, BinaryFilter::*, BinaryOp, Operation},
    BinaryPlaneWindow, BinaryView, BinaryViewMut, Shape, View, ViewMut,
};

#[test]
fn opening_and_closing_do_not_walk() {
    let shape = Shape::new([17; 3]).unwrap();
    let mut cube = [0u64; 17 * 17];
    for z in 6..=10 {
        for y in 6..=10 {
            cube[17 * z + y] = 31 << 6;
        }
    }
    let mut work = [0; 17 * 17];
    for op in [Open, Close] {
        let mut a = cube;
        let mut b = [0; 17 * 17];
        for _ in 0..2 {
            Ball::new(1)
                .unwrap()
                .approximate()
                .apply_packed_with_workspace(
                    BinaryView::packed(&a, shape).unwrap(),
                    op,
                    &mut work,
                    BinaryViewMut::packed(&mut b, shape).unwrap(),
                )
                .unwrap();
            assert!(b == cube, "{op:?} translated the block");
            std::mem::swap(&mut a, &mut b);
        }
    }
}

#[path = "../../../tests/support/allocations.rs"]
mod allocations;

// Independent scalar definition. Never consult a pass or its halo.
fn oracle(a: &[u8], [d, h, w]: [usize; 3], r: i32, xy: bool, erode: bool) -> Vec<u8> {
    (0..a.len())
        .map(|i| {
            let mut v = u8::from(erode);
            for z in -r..=r {
                if xy && z != 0 {
                    continue;
                }
                for y in -r..=r {
                    for x in -r..=r {
                        if x * x + y * y + z * z > r * r {
                            continue;
                        }
                        let zz = (i / (w * h)).wrapping_add_signed(z as isize);
                        let yy = (i / w % h).wrapping_add_signed(y as isize);
                        let xx = (i % w).wrapping_add_signed(x as isize);
                        let b = if zz < d && yy < h && xx < w {
                            a[(zz * h + yy) * w + xx]
                        } else {
                            0
                        };
                        v = if erode { v.min(b) } else { v.max(b) };
                    }
                }
            }
            v
        })
        .collect()
}

#[test]
fn dense_streaming_and_packed_agree() {
    let dims = [5usize, 6, 67];
    let [d, h, w] = dims;
    let shape = dims.map(|x| x as u64);
    let pack = |a: &[u8]| {
        a.chunks_exact(w)
            .flat_map(|row| {
                row.chunks(64)
                    .map(|p| p.iter().rev().fold(0u64, |acc, &v| acc * 2 + v as u64))
            })
            .collect::<Vec<_>>()
    };
    for xy in [false, true] {
        for r in [0, 1, 2, 3] {
            for exact in [true, false] {
                let ball = Ball::new(r).unwrap();
                let b = if exact { ball } else { ball.approximate() };
                let ball = if xy { b.xy() } else { b };
                for (filter, op) in [
                    (Dilate, Operation::Dilation),
                    (Erode, Operation::Minimum),
                    (Open, Operation::Opening),
                    (Close, Operation::Closing),
                ] {
                    let erode = matches!(filter, Erode | Open);
                    let a: Vec<_> = (0..d * h * w)
                        .map(|i| u8::from((i * 71 % 509 == 4) ^ erode))
                        .collect();
                    let mut planes: Vec<Vec<_>> =
                        a.chunks_exact(h * w).map(|x| x.to_vec()).collect();
                    for (kind, pass) in ball.passes(filter) {
                        let mut next = vec![vec![99; h * w]; d];
                        for (z, out) in next.iter_mut().enumerate() {
                            let range = pass.input_range(kind, d, z).unwrap();
                            let win = BinaryPlaneWindow::from_byte_owners(
                                Shape::new(dims.map(|n| n as u64)).unwrap(),
                                range.start,
                                &planes[range],
                            )
                            .unwrap();
                            pass.apply(
                                win,
                                kind,
                                z,
                                BinaryViewMut::bytes(
                                    out,
                                    Shape::new([h as u64, w as u64]).unwrap(),
                                )
                                .unwrap(),
                            )
                            .unwrap();
                        }
                        planes = next;
                    }
                    let expected = planes.concat();
                    if exact {
                        let mut oracle_out = oracle(&a, dims, r as i32, xy, erode);
                        if matches!(filter, Open | Close) {
                            oracle_out = oracle(&oracle_out, dims, r as i32, xy, !erode);
                        }
                        assert!(expected == oracle_out);
                    }
                    let mut out = vec![99; a.len()];
                    let volume = Shape::new(shape).unwrap();
                    let mut work = vec![0; ball.required_workspace(op, volume).unwrap()];
                    let bits = pack(&a);
                    let mut words = vec![!0; bits.len()];
                    let mut temp = vec![0; ball.packed_workspace_len(filter, volume).unwrap()];
                    let before = allocations::count();
                    ball.apply_with_workspace(
                        View::new(&a, volume).unwrap(),
                        op,
                        &mut work,
                        ViewMut::new(&mut out, volume).unwrap(),
                    )
                    .unwrap();
                    ball.apply_packed_with_workspace(
                        BinaryView::packed(&bits, volume).unwrap(),
                        filter,
                        &mut temp,
                        BinaryViewMut::packed(&mut words, volume).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(before, allocations::count());
                    assert!(out == expected, "{filter:?} {ball:?}");
                    assert_eq!(words, pack(&expected), "{filter:?} {ball:?}");
                }
            }
        }
    }
}

#[test]
fn typed_shortcuts_and_errors() {
    let exact = Ball::new(1).unwrap();
    let mut a = [0i16; 27];
    a[13] = 100;
    let src = View::new(&a, Shape::new([3; 3]).unwrap()).unwrap();
    let mut out = [99; 27];
    assert!(exact
        .apply_with_workspace(
            src,
            chunkprocessing::morphology::Operation::Opening,
            &mut [0; 26],
            ViewMut::new(&mut out, Shape::new([3; 3]).unwrap()).unwrap()
        )
        .is_err());
    assert_eq!(out, [99; 27]);
    exact
        .dilate(
            src,
            ViewMut::new(&mut out, Shape::new([3; 3]).unwrap()).unwrap(),
        )
        .unwrap();
    assert_eq!(out.iter().filter(|&&v| v == 100).count(), 7);
    exact
        .xy()
        .maximum(
            src,
            ViewMut::new(&mut out, Shape::new([3; 3]).unwrap()).unwrap(),
        )
        .unwrap();
    assert_eq!(out.iter().filter(|&&v| v == 100).count(), 5);
    assert!(Ball::new(33).is_err());
    assert!(Ball::new(33).map(Ball::approximate).is_err());
    let mut mask = [99];
    let pass = exact.decompose().next().unwrap();
    assert!(pass
        .dilate(
            BinaryPlaneWindow::bytes(Shape::new([3, 1, 1]).unwrap(), 1, &[&[0]]).unwrap(),
            1,
            BinaryViewMut::bytes(&mut mask, Shape::new([1, 1]).unwrap()).unwrap()
        )
        .is_err());
    assert_eq!(mask, [99]);
    let line = Ball::new(1)
        .unwrap()
        .approximate()
        .passes(BinaryFilter::Erode)
        .next()
        .unwrap()
        .1;
    assert_eq!(line.input_range(BinaryOp::Erode, 8, 4).unwrap(), 3..5);
    assert_eq!(line.input_range(BinaryOp::Dilate, 8, 4).unwrap(), 4..6);
}

#[test]
fn approximation_is_an_explicit_per_sweep_choice() {
    let ball = Ball::new(1).unwrap();
    let approx = ball.approximate();
    assert_eq!(ball.xy().approximate(), approx.xy());
    assert_eq!(approx.approximate(), approx);
    assert_eq!(ball.passes(Dilate).count(), 1);
    assert_eq!(approx.passes(Dilate).count(), 3);
    assert_eq!(approx.xy().passes(Dilate).count(), 2);

    // Check an exact 65-plane diameter at both Z boundaries and a word seam.
    let shape = Shape::new([65, 1, 65]).unwrap();
    let mut src = [0u64; 130];
    src[2 * 32 + 1] = 1;
    let mut out = [u64::MAX; 131];
    let before = allocations::count();
    Ball::new(32)
        .unwrap()
        .apply_packed_with_workspace(
            BinaryView::packed(&src, shape).unwrap(),
            Dilate,
            &mut [],
            BinaryViewMut::packed(&mut out[..130], shape).unwrap(),
        )
        .unwrap();
    assert_eq!(before, allocations::count());
    for z in 0..65i32 {
        let i = 2 * z as usize;
        assert_eq!(out[i + 1], 1);
        for x in 0..64i32 {
            assert_eq!(
                out[i] >> x & 1,
                u64::from((x - 64).pow(2) + (z - 32).pow(2) <= 1024)
            );
        }
    }
    assert_eq!(out[130], u64::MAX);
}
