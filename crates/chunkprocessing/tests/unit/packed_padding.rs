use crate::{Ball, BinaryFilter, BinaryOp, BinaryPlaneWindow, BinaryView, BinaryViewMut, Shape};

thread_local! {
    pub(super) static INSPECTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[test]
fn resident_checks_only_external_padding() {
    for w in [1usize, 63, 64, 65, 1023, 1024, 1025] {
        let pitch = w.div_ceil(64);
        let shape = Shape::new([5, 3, w as u64]).unwrap();
        let mut src = vec![0; 15 * pitch];
        for row in src.chunks_mut(pitch) {
            row[0] = 1;
        }
        for (filter, radius) in [
            (BinaryFilter::Open, 3),
            (BinaryFilter::Close, 5),
            (BinaryFilter::Dilate, 0),
        ] {
            let mut out = vec![!0; src.len()];
            let mut scratch = vec![!0; if radius == 0 { 0 } else { src.len() }];
            INSPECTIONS.set(0);
            Ball::new(radius)
                .unwrap()
                .approximate()
                .apply_packed_with_workspace(
                    BinaryView::packed(&src, shape).unwrap(),
                    filter,
                    &mut scratch,
                    BinaryViewMut::packed(&mut out, shape).unwrap(),
                )
                .unwrap();
            assert_eq!(
                INSPECTIONS.get(),
                if w % 64 == 0 { 0 } else { 15 },
                "{filter:?}, width {w}"
            );
            if w % 64 != 0 {
                for row in out.chunks_exact(pitch).chain(scratch.chunks_exact(pitch)) {
                    assert_eq!(row[pitch - 1] >> (w % 64), 0);
                }
                *src.last_mut().unwrap() |= 1 << 63;
                out.fill(77);
                scratch.fill(99);
                assert!(BinaryView::packed(&src, shape).is_err());
                assert!(out.iter().all(|&x| x == 77));
                assert!(scratch.iter().all(|&x| x == 99));
                *src.last_mut().unwrap() &= !(1 << 63);
            }
        }
    }
}

#[test]
fn streamed_pass_rechecks_only_its_support_even_when_clipped() {
    let line = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    let mut inputs = [[1u64; 4]; 3];
    inputs[2][3] = 2; // excluded from both windows
    let mut out = [77; 4];
    let run = |planes: &[[u64; 4]], z, dst: &mut [u64]| {
        let win = BinaryPlaneWindow::from_packed_owners(Shape::new([3, 2, 65]).unwrap(), 0, planes)
            .unwrap();
        line.apply(
            win,
            BinaryOp::Erode,
            z,
            BinaryViewMut::packed(dst, Shape::new([2, 65]).unwrap()).unwrap(),
        )
    };
    INSPECTIONS.set(0);
    run(&inputs, 1, &mut out).unwrap();
    assert_eq!(INSPECTIONS.get(), 4);
    assert_eq!(out, [1; 4]);
    inputs[0][3] = 2;
    for z in [1, 0] {
        out.fill(77);
        assert!(run(&inputs, z, &mut out).is_err());
        assert_eq!(out, [77; 4]);
    }
}
