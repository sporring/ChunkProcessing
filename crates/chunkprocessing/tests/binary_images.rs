#[path = "../../../tests/support/allocations.rs"]
mod allocations;
use chunkprocessing::{
    types::Logic, Ball, BinaryOp, BinaryPlaneWindow, BinaryView as B, BinaryViewMut as M,
    Comparison, Shape, View,
};

#[test]
fn logical_pixels_and_conversion() {
    for w in [
        1usize, 2, 7, 63, 64, 65, 127, 128, 129, 384, 1023, 1024, 1025, 2049,
    ] {
        let n = 3 * w;
        let shape = Shape::new([3, w as u64]).unwrap();
        let pitch = w.div_ceil(64);
        let x: Vec<_> = (0..n).map(|i| [0, 2, 255, 1, 0][i % 5]).collect();
        let levels: Vec<_> = (0..n).map(|i| (i % 5) as u16).collect();
        let y = vec![2u16; n];
        let mut a = vec![!0; 3 * pitch + 2];
        let mut b = vec![!0; 3 * pitch];
        let mut scratch = vec![!0; 3 * pitch];
        let mut out = vec![77; n + 2];
        let before = allocations::count();
        let src = B::bytes(&x, shape).unwrap();
        assert!(B::canonical(&x, shape).is_err());
        src.copy_into(M::packed(&mut a[1..=3 * pitch], shape).unwrap())
            .unwrap();
        assert_eq!((a[0], a[3 * pitch + 1]), (!0, !0));
        for i in 0..n {
            assert_eq!(
                a[1 + i / w * pitch + i % w / 64] >> (i % w % 64) & 1,
                u64::from(x[i] != 0)
            );
        }
        let left = B::packed(&a[1..=3 * pitch], shape).unwrap();
        assert_eq!(left.count(), x.iter().filter(|&&b| b != 0).count() as u64);
        assert_eq!(left.count(), src.count());
        let values = View::new(&levels, shape).unwrap();
        values
            .compare_into(
                2,
                Comparison::GreaterOrEqual,
                M::packed(&mut b, shape).unwrap(),
            )
            .unwrap();
        let right = B::packed(&b, shape).unwrap();
        for op in [Logic::And, Logic::Or, Logic::Xor, Logic::Difference] {
            left.logic_into(right, op, M::packed(&mut scratch, shape).unwrap())
                .unwrap();
            B::packed(&scratch, shape)
                .unwrap()
                .copy_into(M::bytes(&mut out[1..=n], shape).unwrap())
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
        left.not_into(M::packed(&mut scratch, shape).unwrap())
            .unwrap();
        assert_eq!(
            B::packed(&scratch, shape).unwrap().count() + left.count(),
            n as u64
        );
        values
            .compare_into(
                View::new(&y, shape).unwrap(),
                Comparison::GreaterOrEqual,
                M::packed(&mut scratch, shape).unwrap(),
            )
            .unwrap();
        assert_eq!(scratch, b);
        assert_eq!((out[0], out[n + 1]), (77, 77));
        assert_eq!(allocations::count(), before);
    }
}

#[test]
fn scalar_and_view_operands_work_in_generic_code() -> Result<(), chunkprocessing::ImageError> {
    use chunkprocessing::types::ComparisonOperand;

    fn select<T: PartialOrd, Dest>(
        src: View<T, 1>,
        rhs: impl ComparisonOperand<T, 1, Dest>,
        dst: Dest,
    ) -> Result<(), chunkprocessing::ImageError> {
        src.compare_into(rhs, Comparison::Less, dst)
    }

    let shape = Shape::new([3])?;
    let src = View::new(&[2u16, 5, 9], shape)?;
    let mut dst = [77; 5];
    select(
        src,
        5,
        chunkprocessing::ViewMut::new(&mut dst[1..4], shape)?,
    )?;
    assert_eq!(dst, [77, 1, 0, 0, 77]);
    dst.fill(77);
    select(src, 5, M::bytes(&mut dst[1..4], shape)?)?;
    assert_eq!(dst, [77, 1, 0, 0, 77]);

    // A view operand should still work with non-Copy samples.
    #[derive(PartialEq, PartialOrd)]
    struct Sample(u8);
    let left = [Sample(5), Sample(1), Sample(2)];
    let right = [Sample(2), Sample(1), Sample(3)];
    select(
        View::new(&left, shape)?,
        View::new(&right, shape)?,
        M::bytes(&mut dst[1..4], shape)?,
    )?;
    assert_eq!(dst, [77, 0, 0, 1, 77]);
    Ok(())
}

#[test]
fn numerical_masks_use_source_values_and_ignore_unused_capacity() {
    let shape = Shape::new([3]).unwrap();
    let a = View::new(&[2u8, 0, 255, 7], shape).unwrap();
    let b = View::new(&[255u8, 0, 255, 8, 9], shape).unwrap();
    let mut dst = [77; 5];
    a.compare_into(
        b,
        Comparison::Equal,
        M::bytes(&mut dst[1..4], shape).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [77, 0, 1, 1, 77]);
    let x = View::new(&[f32::NAN, -0.0, 1.0, 42.0], shape).unwrap();
    for (op, expected) in [(Comparison::Greater, 4), (Comparison::GreaterOrEqual, 6)] {
        let mut packed = [!0];
        x.compare_into(0.0, op, M::packed(&mut packed, shape).unwrap())
            .unwrap();
        assert_eq!(packed, [expected]);
    }
    x.compare_into(
        x,
        Comparison::NotEqual,
        M::bytes(&mut dst[1..4], shape).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [77, 1, 0, 0, 77]);
}

#[test]
fn numerical_masks_check_both_layouts_before_writing() {
    use chunkprocessing::ImageError::{Bounds, Layout};
    let shape = Shape::new([2, 3]).unwrap();
    let other = Shape::new([3, 2]).unwrap();
    let a = View::new(&[2; 6], shape).unwrap();
    let mut dst = [77; 6];
    for (bad, err) in [
        (View::new(&[2; 6], other).unwrap(), Layout),
        (View::strided(&[2; 7], shape, [4, 1]).unwrap(), Layout),
        (a.at([1, 0]).unwrap(), Bounds),
    ] {
        assert_eq!(
            bad.compare_into(2, Comparison::Greater, M::bytes(&mut dst, shape).unwrap()),
            Err(err)
        );
        assert_eq!(
            a.compare_into(bad, Comparison::Greater, M::bytes(&mut dst, shape).unwrap()),
            Err(err)
        );
        assert_eq!(
            bad.compare_into(a, Comparison::Less, M::bytes(&mut dst, shape).unwrap()),
            Err(err)
        );
    }
    assert_eq!(
        a.compare_into(a, Comparison::Equal, M::bytes(&mut dst, other).unwrap()),
        Err(Layout)
    );
    assert_eq!(dst, [77; 6]);
}

#[test]
fn invalid_masks_are_atomic() {
    assert!(B::packed(&[2], Shape::new([1]).unwrap()).is_err());
    assert!(Shape::new([0]).is_err());
    assert!(B::packed(&[], Shape::new([64]).unwrap()).is_err());
    assert!(B::packed(&[1], Shape::new([65]).unwrap()).is_err());
    let mut dst = [77];
    assert!(B::packed(&[1], Shape::new([3]).unwrap())
        .unwrap()
        .not_into(M::packed(&mut dst, Shape::new([4]).unwrap()).unwrap())
        .is_err());
    assert!(View::new(&[1], Shape::new([1]).unwrap())
        .unwrap()
        .compare_into(
            0,
            Comparison::Greater,
            M::packed(&mut dst, Shape::new([3]).unwrap()).unwrap()
        )
        .is_err());
    let line = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    let planes = [&[1u64][..]];
    let win = BinaryPlaneWindow::packed(Shape::new([2, 1, 1]).unwrap(), 0, &planes).unwrap();
    assert!(line
        .apply(
            win,
            BinaryOp::Dilate,
            0,
            M::packed(&mut dst, Shape::new([1, 1]).unwrap()).unwrap()
        )
        .is_err());
    assert_eq!(dst, [77]);
}

#[test]
fn all_packed_passes_match_bytes() {
    for w in [1usize, 2, 63, 64, 65, 1023, 1024, 1025] {
        let (d, h) = (17, if w == 1 { 1 } else { 5 });
        let p = w.div_ceil(64);
        let shape = Shape::new([h as u64, w as u64]).unwrap();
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
                    B::canonical(a, shape)
                        .unwrap()
                        .copy_into(M::packed(&mut v, shape).unwrap())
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
                        let src = BinaryPlaneWindow::from_packed_owners(
                            Shape::new([d as u64, h as u64, w as u64]).unwrap(),
                            range.start,
                            &words[range.clone()],
                        )
                        .unwrap();
                        let raw = BinaryPlaneWindow::from_byte_owners(
                            Shape::new([d as u64, h as u64, w as u64]).unwrap(),
                            0,
                            &masks,
                        )
                        .unwrap();
                        line.apply(raw, op, z, M::bytes(&mut expected, shape).unwrap())
                            .unwrap();
                        out.fill(77);
                        let before = allocations::count();
                        line.apply(src, op, z, M::packed(&mut out[1..=h * p], shape).unwrap())
                            .unwrap();
                        assert_eq!(before, allocations::count());
                        assert_eq!((out[0], out[h * p + 1]), (77, 77));
                        B::packed(&out[1..=h * p], shape)
                            .unwrap()
                            .copy_into(M::bytes(&mut actual, shape).unwrap())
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
    let shape = Shape::new([3; 3]).unwrap();
    let src = B::packed(&src, shape).unwrap();
    assert_eq!(
        Ball::new(1)
            .unwrap()
            .approximate()
            .apply_packed_with_workspace(
                src,
                Dilate,
                &mut work[..8],
                M::packed(&mut dst, shape).unwrap()
            ),
        Err(chunkprocessing::ImageError::Workspace)
    );
    assert_eq!(dst, [77; 9]);
    assert_eq!(work, [99; 9]);
    let before = allocations::count();
    Ball::new(1)
        .unwrap()
        .approximate()
        .apply_packed_with_workspace(src, Dilate, &mut work, M::packed(&mut dst, shape).unwrap())
        .unwrap();
    assert_eq!(dst, [0, 3, 3, 0, 3, 3, 0, 0, 0]);
    Ball::new(1)
        .unwrap()
        .approximate()
        .apply_packed_with_workspace(src, Open, &mut work, M::packed(&mut dst, shape).unwrap())
        .unwrap();
    assert_eq!(dst, [0; 9]);
    Ball::new(0)
        .unwrap()
        .approximate()
        .apply_packed_with_workspace(src, Close, &mut [], M::packed(&mut dst, shape).unwrap())
        .unwrap();
    assert_eq!(dst, [0, 0, 0, 0, 2, 0, 0, 0, 0]);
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
    let win = BinaryPlaneWindow::packed(
        Shape::new([usize::MAX as u64, 1, 1]).unwrap(),
        need.start,
        &planes,
    )
    .unwrap();
    let mut dst = [77];
    line.apply(
        win,
        BinaryOp::Dilate,
        z,
        M::packed(&mut dst, Shape::new([1, 1]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [1]);
}

#[test]
fn byte_masks_use_truth_instead_of_grayscale_arithmetic() {
    let shape = Shape::new([2, 2]).unwrap();
    let a = B::bytes(&[2, 0, 255, 1], shape).unwrap();
    let b = B::bytes(&[4, 255, 0, 1], shape).unwrap();
    let mut dst = [77; 4];
    a.logic_into(b, Logic::And, M::bytes(&mut dst, shape).unwrap())
        .unwrap();
    assert_eq!(dst, [1, 0, 0, 1]);
    a.not_into(M::bytes(&mut dst, shape).unwrap()).unwrap();
    assert_eq!(dst, [0, 1, 0, 0]);
    a.copy_into(M::bytes(&mut dst, shape).unwrap()).unwrap();
    assert_eq!(dst, [1, 0, 1, 1]);
    let packed = B::packed(&[1, 2], shape).unwrap();
    assert!(a
        .logic_into(packed, Logic::Or, M::bytes(&mut dst, shape).unwrap())
        .is_err());
    assert_eq!(dst, [1, 0, 1, 1]);
}

#[test]
fn binary_views_preserve_all_axes() {
    use chunkprocessing::ImageError;
    fn roundtrip<const D: usize>(dims: [u64; D]) {
        let shape = Shape::new(dims).unwrap();
        let data = [1u8; 130];
        let src = B::canonical(&data, shape).unwrap();
        let mut words = [!0; 4];
        let dst = M::packed(&mut words, shape).unwrap();
        assert_eq!(src.shape(), shape);
        assert_eq!(dst.shape(), shape);
        src.copy_into(dst).unwrap();
        assert_eq!(words, [!0, 1, !0, 1]);
        let mut bytes = [0; 130];
        B::packed(&words, shape)
            .unwrap()
            .copy_into(M::bytes(&mut bytes, shape).unwrap())
            .unwrap();
        assert_eq!(data, bytes);
    }
    let one = Shape::new([65]).unwrap();
    let mut row = [0; 2];
    B::bytes(&[2; 65], one)
        .unwrap()
        .copy_into(M::packed(&mut row, one).unwrap())
        .unwrap();
    assert_eq!(row, [!0, 1]);
    roundtrip([2, 65]);
    roundtrip([1, 2, 65]);
    roundtrip([1, 2, 1, 65]);
    let huge = Shape::new([u64::MAX, 2]).unwrap();
    assert!(matches!(B::packed(&[], huge), Err(ImageError::Overflow)));
    assert!(matches!(M::bytes(&mut [], huge), Err(ImageError::Overflow)));
    assert!(B::bytes(&[0; 130], one).is_err());
    assert!(M::packed(&mut [0; 4], one).is_err());
}

#[test]
fn equal_storage_lengths_do_not_imply_equal_shapes() {
    use chunkprocessing::BinaryFilter;
    let a = Shape::new([1, 2, 65]).unwrap();
    let b = Shape::new([2, 1, 65]).unwrap();
    let mut out = [77; 4];
    let mut work = [99; 4];
    let src = B::packed(&[1; 4], a).unwrap();
    assert!(B::bytes(&[1; 130], a)
        .unwrap()
        .copy_into(M::packed(&mut out, b).unwrap())
        .is_err());
    assert!(src
        .logic_into(
            B::packed(&[0; 4], b).unwrap(),
            Logic::Or,
            M::packed(&mut out, a).unwrap()
        )
        .is_err());
    let ball = Ball::new(1).unwrap().approximate();
    assert!(ball
        .apply_packed_with_workspace(
            src,
            BinaryFilter::Open,
            &mut work,
            M::packed(&mut out, b).unwrap()
        )
        .is_err());
    assert!(ball
        .apply_packed_with_workspace(
            B::bytes(&[1; 130], a).unwrap(),
            BinaryFilter::Open,
            &mut work,
            M::packed(&mut out, a).unwrap()
        )
        .is_err());
    let mut bytes = [23; 130];
    assert!(ball
        .apply_packed_with_workspace(
            src,
            BinaryFilter::Open,
            &mut work,
            M::bytes(&mut bytes, a).unwrap()
        )
        .is_err());
    assert_eq!(bytes, [23; 130]);
    let window = BinaryPlaneWindow::packed(a, 0, &[&[1; 4]]).unwrap();
    assert_eq!(window.shape(), a);
    assert_eq!(window.range(), 0..1);
    let pass = ball.decompose().next().unwrap();
    assert!(pass
        .dilate(
            window,
            0,
            M::packed(&mut out, Shape::new([2, 66]).unwrap()).unwrap()
        )
        .is_err());
    assert!(BinaryPlaneWindow::packed(a, 0, &[&[0; 2]]).is_err());
    assert!(BinaryPlaneWindow::packed(a, 1, &[&[0; 4]]).is_err());
    assert_eq!(out, [77; 4]);
    assert_eq!(work, [99; 4]);
}

#[test]
fn streamed_shape_only_requires_one_addressable_plane() {
    let shape = Shape::new([usize::MAX as u64, 2, 65]).unwrap();
    assert!(shape.elements().is_err());
    let planes = [vec![1, 0, 2, 0], vec![2, 1, 1, 1]];
    let z = usize::MAX - 2;
    let input = BinaryPlaneWindow::from_packed_owners(shape, z, &planes).unwrap();
    let pass = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    let mut words = [!0; 4];
    let plane = Shape::new([2, 65]).unwrap();
    pass.dilate(input, z, M::packed(&mut words, plane).unwrap())
        .unwrap();
    assert_eq!(words, [3, 1, 3, 1]);
    let too_large = Shape::new([1, u64::MAX, 65]).unwrap();
    assert!(matches!(
        BinaryPlaneWindow::packed(too_large, 0, &[&[0]]),
        Err(chunkprocessing::ImageError::Overflow)
    ));
}

#[test]
fn binary_plane_passes_require_matching_storage_and_pixel_shape() {
    let shape = Shape::new([8, 2, 1]).unwrap();
    let plane = Shape::new([2, 1]).unwrap();
    let before = allocations::count();
    let bytes = BinaryPlaneWindow::bytes(shape, 4, &[&[1, 0], &[0, 1]]).unwrap();
    let packed = BinaryPlaneWindow::packed(shape, 4, &[&[1, 0], &[0, 1]]).unwrap();
    let pass = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    let mut a = [99u8; 2];
    let mut b = [99u64; 2];
    for src in [bytes, packed] {
        assert_eq!(src.range(), 4..6);
        assert_eq!(src.shape(), shape);
    }
    assert!(pass
        .dilate(bytes, 4, M::packed(&mut b, plane).unwrap())
        .is_err());
    assert!(pass
        .dilate(packed, 4, M::bytes(&mut a, plane).unwrap())
        .is_err());
    assert!(pass
        .erode(
            bytes,
            5,
            M::bytes(&mut a, Shape::new([1, 2]).unwrap()).unwrap()
        )
        .is_err());
    assert_eq!((a, b), ([99; 2], [99; 2]));
    pass.dilate(bytes, 4, M::bytes(&mut a, plane).unwrap())
        .unwrap();
    pass.dilate(packed, 4, M::packed(&mut b, plane).unwrap())
        .unwrap();
    assert_eq!((a, b), ([1; 2], [1; 2]));
    assert_eq!(allocations::count(), before);
}

#[test]
fn cast_numeric_samples_or_logical_pixels_directly() -> Result<(), chunkprocessing::ImageError> {
    use chunkprocessing::ViewMut;
    let shape = Shape::new([2, 65])?;
    let mut bytes = [0u8; 130];
    for i in [0, 63, 64, 66, 129] {
        bytes[i] = if i == 66 { 2 } else { 255 };
    }
    let byte = B::bytes(&bytes, shape)?;
    let packed = B::packed(&[1 | (1 << 63), 1, 2, 1], shape)?;
    let mut wide = [-3f32; 132];
    let mut signed = [-1i8; 132];
    for mask in [byte, packed] {
        let before = allocations::count();
        mask.cast_into(ViewMut::new(&mut wide[1..], shape)?)?;
        mask.saturating_cast_into(ViewMut::new(&mut signed[1..], shape)?)?;
        assert_eq!(allocations::count(), before);
        for (i, &sample) in bytes.iter().enumerate() {
            assert_eq!(wide[i + 1], f32::from(sample != 0));
            assert_eq!(signed[i + 1], i8::from(sample != 0));
        }
        assert_eq!([wide[0], wide[131]], [-3.; 2]);
        assert_eq!([signed[0], signed[131]], [-1; 2]);
        wide.fill(-3.);
        signed.fill(-1);
    }
    let raw = View::new(&bytes, shape)?;
    raw.cast_into(ViewMut::new(&mut wide, shape)?)?;
    raw.saturating_cast_into(ViewMut::new(&mut signed, shape)?)?;
    assert_eq!([wide[0], wide[66], wide[130]], [255., 2., -3.]);
    assert_eq!([signed[0], signed[66], signed[130]], [127, 2, -1]);
    Ok(())
}

#[test]
fn casts_reject_incompatible_layout_before_mutation() -> Result<(), chunkprocessing::ImageError> {
    use chunkprocessing::{
        ImageError::{Bounds, Layout},
        ViewMut,
    };
    let s = Shape::new([2, 3])?;
    let wrong = Shape::new([3, 2])?;
    let mut dst = [9u16; 7];
    let src = View::new(&[1u8; 6], s)?;
    let mask = B::bytes(&[2; 6], s)?;
    for m in [mask, B::packed(&[7, 7], s)?] {
        assert_eq!(m.cast_into(ViewMut::new(&mut dst, wrong)?), Err(Layout));
        assert_eq!(
            m.saturating_cast_into(ViewMut::strided(&mut dst, s, [4, 1])?),
            Err(Layout)
        );
    }
    assert_eq!(src.cast_into(ViewMut::new(&mut dst, wrong)?), Err(Layout));
    assert_eq!(
        src.at([0, 1])?
            .saturating_cast_into(ViewMut::new(&mut dst, s)?),
        Err(Bounds)
    );
    assert_eq!(
        src.cast_into(ViewMut::new(&mut dst, s)?.at([1, 0])?),
        Err(Bounds)
    );
    assert_eq!(
        View::strided(&[1u8; 7], s, [4, 1])?.saturating_cast_into(ViewMut::new(&mut dst, s)?),
        Err(Layout)
    );
    assert_eq!(dst, [9; 7]);
    Ok(())
}

#[test]
fn stretch_binary_levels_directly_from_bytes_and_packed_rows(
) -> Result<(), chunkprocessing::ImageError> {
    use chunkprocessing::{BinaryView, Shape, ViewMut};
    let shape = Shape::new([2, 65])?;
    let mut bytes = [0; 130];
    for i in [1, 63, 64, 65, 67] {
        bytes[i] = 255;
    }
    let packed = [2 | (1 << 63), 1, 5, 0];
    for src in [
        BinaryView::bytes(&bytes, shape)?,
        BinaryView::packed(&packed, shape)?,
    ] {
        let mut dst = [99_u8; 132];
        src.stretch_into([0., 1.], [255., 0.], ViewMut::new(&mut dst[1..], shape)?)?;
        assert_eq!(dst[1..131], bytes.map(|b| 255 - b));
        assert_eq!([dst[0], dst[131]], [99; 2]);
        src.stretch_into([-1., 3.], [0., 10.], ViewMut::new(&mut dst, shape)?)?;
        assert_eq!(dst[..130], bytes.map(|b| if b == 0 { 2 } else { 5 }));
        let mut wide = [0_u32; 130];
        src.stretch_into(
            [0., 1.],
            [16777216., 16777217.],
            ViewMut::new(&mut wide, shape)?,
        )?;
        assert_eq!(wide, bytes.map(|b| 16777216 + u32::from(b != 0)));
        for (input, output, s) in [
            ([1., 1.], [0., 255.], shape),
            ([0., 1.], [f64::NAN, 0.], shape),
            ([0., 1.], [0., 1.], Shape::new([65, 2])?),
        ] {
            let before = dst;
            assert!(src
                .stretch_into(input, output, ViewMut::new(&mut dst, s)?)
                .is_err());
            assert_eq!(dst, before);
        }
    }
    Ok(())
}

#[test]
fn pointwise_transforms_check_layout_and_preserve_capacity(
) -> Result<(), chunkprocessing::ImageError> {
    use chunkprocessing::{Shape, View, ViewMut};
    let shape = Shape::new([1, 3])?;
    let src = View::new(&[-1_f32, 1., 3., 999.], shape)?;
    let mut dst = [99.; 4];
    for wrong in [
        View::new(&[-1., 1., 3.], Shape::new([3, 1])?)?,
        src.at([0, 1])?,
    ] {
        assert!(wrong
            .clamp_into([f32::NAN, 2.], ViewMut::new(&mut dst, shape)?)
            .is_err());
        assert!(wrong
            .stretch_into([0., 2.], [0., 255.], ViewMut::new(&mut dst, shape)?)
            .is_err());
        assert_eq!(dst, [99.; 4]);
    }
    src.clamp_into([0., 2.], ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(dst, [0., 1., 2., 99.]);
    src.stretch_into([0., 2.], [0., 255.], ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(dst, [0., 127.5, 255., 99.]);
    Ok(())
}
