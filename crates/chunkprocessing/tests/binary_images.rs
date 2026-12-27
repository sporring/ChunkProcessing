#[path = "../../../tests/support/allocations.rs"]
mod allocations;
use chunkprocessing::{
    intensity::{Logic, Relation},
    Ball, BinaryOp, BinaryView as B, BinaryViewMut as M, Comparison, PlaneWindow,
};

#[test]
fn logical_pixels_and_conversion() {
    for w in [
        1usize, 2, 7, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 2049,
    ] {
        let n = 3 * w;
        let pitch = w.div_ceil(64);
        let x: Vec<_> = (0..n).map(|i| [0, 2, 255, 1, 0][i % 5]).collect();
        let levels: Vec<_> = (0..n).map(|i| (i % 5) as u16).collect();
        let y = vec![2u16; n];
        let mut a = vec![!0; 3 * pitch + 2];
        let mut b = vec![!0; 3 * pitch];
        let mut scratch = vec![!0; 3 * pitch];
        let mut out = vec![77; n + 2];
        let before = allocations::count();
        let src = B::bytes(&x, w).unwrap();
        assert!(B::canonical(&x, w).is_err());
        src.copy_into(M::packed(&mut a[1..=3 * pitch], w).unwrap())
            .unwrap();
        assert_eq!((a[0], a[3 * pitch + 1]), (!0, !0));
        for i in 0..n {
            assert_eq!(
                a[1 + i / w * pitch + i % w / 64] >> (i % w % 64) & 1,
                u64::from(x[i] != 0)
            );
        }
        let left = B::packed(&a[1..=3 * pitch], w).unwrap();
        assert_eq!(left.count(), x.iter().filter(|&&b| b != 0).count() as u64);
        assert_eq!(left.count(), src.count());
        M::packed(&mut b, w)
            .unwrap()
            .threshold_into(&levels, 2, Comparison::GreaterOrEqual)
            .unwrap();
        let right = B::packed(&b, w).unwrap();
        for op in [Logic::And, Logic::Or, Logic::Xor, Logic::Difference] {
            left.logic_into(op, right, M::packed(&mut scratch, w).unwrap())
                .unwrap();
            B::packed(&scratch, w)
                .unwrap()
                .copy_into(M::bytes(&mut out[1..=n], w).unwrap())
                .unwrap();
            for i in 0..n {
                let (l, r) = (x[i] != 0, levels[i] >= 2);
                assert_eq!(
                    out[i + 1],
                    u8::from(match op {
                        Logic::And => l && r,
                        Logic::Or => l || r,
                        Logic::Xor => l ^ r,
                        Logic::Difference => l && !r,
                    })
                );
            }
        }
        left.not_into(M::packed(&mut scratch, w).unwrap()).unwrap();
        assert_eq!(
            B::packed(&scratch, w).unwrap().count() + left.count(),
            n as u64
        );
        M::packed(&mut scratch, w)
            .unwrap()
            .compare_into(&levels, &y, Relation::GreaterEqual)
            .unwrap();
        assert_eq!(scratch, b);
        assert_eq!((out[0], out[n + 1]), (77, 77));
        assert_eq!(allocations::count(), before);
    }
}
#[test]
fn invalid_masks_are_atomic() {
    assert!(B::packed(&[2], 1).is_err());
    assert!(B::bytes(&[0], 0).is_err());
    assert!(B::packed(&[], 64).is_err());
    assert!(B::packed(&[1], 65).is_err());
    let mut dst = [77];
    assert!(B::packed(&[1], 3)
        .unwrap()
        .not_into(M::packed(&mut dst, 4).unwrap())
        .is_err());
    assert!(M::packed(&mut dst, 3)
        .unwrap()
        .threshold_into(&[1], 0, Comparison::Greater)
        .is_err());
    let line = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    let planes = [&[1u64][..]];
    let win = PlaneWindow::new([2, 1, 1], 0, &planes).unwrap();
    assert!(line
        .apply_packed(win, BinaryOp::Dilate, 1, 0, &mut dst)
        .is_err());
    assert_eq!(dst, [77]);
}

#[test]
fn all_packed_passes_match_bytes() {
    for w in [1usize, 2, 63, 64, 65, 1023, 1024, 1025] {
        let (d, h) = (17, if w == 1 { 1 } else { 5 });
        let p = w.div_ceil(64);
        for op in [BinaryOp::Dilate, BinaryOp::Erode] {
            let masks: Vec<Vec<u8>> = (0..d)
                .map(|z| {
                    (0..h * w)
                        .map(|i| u8::from((i + 13 * z) % 67 == 0) ^ u8::from(op == BinaryOp::Erode))
                        .collect()
                })
                .collect();
            let words: Vec<_> = masks
                .iter()
                .map(|a| {
                    let mut v = vec![!0; h * p];
                    B::canonical(a, w)
                        .unwrap()
                        .copy_into(M::packed(&mut v, w).unwrap())
                        .unwrap();
                    v
                })
                .collect();
            let mut expected = vec![0; h * w];
            let mut out = vec![77; h * p + 2];
            let mut actual = vec![77; h * w];
            for radius in 0..=32 {
                for line in Ball::new(radius).unwrap().approximate().decompose() {
                    for z in [0, 8, d - 1] {
                        let range = line.input_range(op, d, z).unwrap();
                        let src =
                            PlaneWindow::from_owners([d, h, p], range.start, &words[range.clone()])
                                .unwrap();
                        let raw = PlaneWindow::from_owners([d, h, w], 0, &masks).unwrap();
                        line.apply(raw, op, z, &mut expected).unwrap();
                        out.fill(77);
                        let before = allocations::count();
                        line.apply_packed(src, op, w, z, &mut out[1..=h * p])
                            .unwrap();
                        assert_eq!(before, allocations::count());
                        assert_eq!((out[0], out[h * p + 1]), (77, 77));
                        B::packed(&out[1..=h * p], w)
                            .unwrap()
                            .copy_into(M::bytes(&mut actual, w).unwrap())
                            .unwrap();
                        assert!(actual == expected, "{radius} {line:?} {w} {z} {op:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn resident_plan_checks_scratch_and_final_destination() {
    use chunkprocessing::BinaryFilter::*;
    let mut dst = [77u64; 9];
    let mut work = [99u64; 9];
    let mut src = [0; 9];
    src[4] = 2;
    assert!(Ball::new(1)
        .unwrap()
        .approximate()
        .apply_packed(&src, [3; 3], Dilate, &mut work[..8], &mut dst)
        .is_err());
    assert_eq!(dst, [77; 9]);
    assert_eq!(work, [99; 9]);
    let before = allocations::count();
    Ball::new(1)
        .unwrap()
        .approximate()
        .apply_packed(&src, [3; 3], Dilate, &mut work, &mut dst)
        .unwrap();
    assert_eq!(dst, [0, 3, 3, 0, 3, 3, 0, 0, 0]);
    Ball::new(1)
        .unwrap()
        .approximate()
        .apply_packed(&src, [3; 3], Open, &mut work, &mut dst)
        .unwrap();
    assert_eq!(dst, [0; 9]);
    Ball::new(0)
        .unwrap()
        .approximate()
        .apply_packed(&src, [3; 3], Close, &mut [], &mut dst)
        .unwrap();
    assert_eq!(dst, src);
    assert_eq!(allocations::count(), before);
}

#[test]
fn packed_window_near_coordinate_limit() {
    let z = usize::MAX - 1;
    let line = Ball::new(32)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    let need = line.input_range(BinaryOp::Dilate, usize::MAX, z).unwrap();
    let planes = [&[1u64][..]; 7];
    let win = PlaneWindow::new([usize::MAX, 1, 1], need.start, &planes).unwrap();
    let mut dst = [77];
    line.apply_packed(win, BinaryOp::Dilate, 1, z, &mut dst)
        .unwrap();
    assert_eq!(dst, [1]);
}

#[test]
fn byte_masks_use_truth_instead_of_grayscale_arithmetic() {
    let a = B::bytes(&[2, 0, 255, 1], 2).unwrap();
    let b = B::bytes(&[4, 255, 0, 1], 2).unwrap();
    let mut dst = [77; 4];
    a.logic_into(Logic::And, b, M::bytes(&mut dst, 2).unwrap())
        .unwrap();
    assert_eq!(dst, [1, 0, 0, 1]);
    a.not_into(M::bytes(&mut dst, 2).unwrap()).unwrap();
    assert_eq!(dst, [0, 1, 0, 0]);
    a.copy_into(M::bytes(&mut dst, 2).unwrap()).unwrap();
    assert_eq!(dst, [1, 0, 1, 1]);
    let packed = B::packed(&[1, 2], 2).unwrap();
    assert!(a
        .logic_into(Logic::Or, packed, M::bytes(&mut dst, 2).unwrap())
        .is_err());
    assert_eq!(dst, [1, 0, 1, 1]);
}
