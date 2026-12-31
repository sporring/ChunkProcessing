use chunkprocessing::Shape;
use chunkprocessing::{Comparison, ImageError, View, ViewMut};
use serde_json::{from_str, from_value, Value};

#[test]
fn matches_each_client_for_whole_and_partitioned_input() {
    let case: Value = from_str(include_str!("../../../tests/fixtures/threshold-u16.json")).unwrap();
    let shape: [usize; 3] = from_value(case["shape_zyx"].clone()).unwrap();
    let samples: Vec<u16> = from_value(case["input"].clone()).unwrap();
    let level: u16 = from_value(case["threshold"].clone()).unwrap();
    let stack: Vec<u8> = from_value(case["stackprocessing_u8"].clone()).unwrap();
    let qim: Vec<bool> = from_value(case["qim3d_bool"].clone()).unwrap();
    assert_eq!(shape.iter().product::<usize>(), samples.len());
    for (mode, expected) in [
        (Comparison::GreaterOrEqual, stack),
        (Comparison::Greater, qim.into_iter().map(u8::from).collect()),
    ] {
        for size in 1..=samples.len() {
            let mut dest = vec![99; samples.len() + 2];
            let out = &mut dest[1..=samples.len()];
            for (src, dst) in samples.chunks(size).zip(out.chunks_mut(size)) {
                View::new(src, Shape::new([src.len() as u64]).unwrap())
                    .unwrap()
                    .compare_into(
                        level,
                        mode,
                        ViewMut::new(dst, Shape::new([src.len() as u64]).unwrap()).unwrap(),
                    )
                    .unwrap();
            }
            assert_eq!(out, expected.as_slice(), "mode={mode:?}, chunk size={size}");
            assert_eq!((dest[0], dest[samples.len() + 1]), (99, 99));
        }
    }
}

#[test]
fn all_samples_match_all_comparisons_at_boundaries() {
    let input: Vec<_> = (0..=u16::MAX).map(|i| i.wrapping_mul(40503)).collect();
    let mut mask = vec![99; input.len()];
    for level in [0, 1, 255, 256, 32767, 32768, 65534, 65535] {
        use Comparison::*;
        for mode in [Equal, NotEqual, Less, LessOrEqual, Greater, GreaterOrEqual] {
            mask.fill(99);
            View::new(&input, Shape::new([16, 64, 64]).unwrap())
                .unwrap()
                .compare_into(
                    level,
                    mode,
                    ViewMut::new(&mut mask, Shape::new([16, 64, 64]).unwrap()).unwrap(),
                )
                .unwrap();
            for (&sample, &value) in input.iter().zip(&mask) {
                let order = sample.cmp(&level);
                let expected = match mode {
                    Equal => order.is_eq(),
                    NotEqual => order.is_ne(),
                    Less => order.is_lt(),
                    LessOrEqual => order.is_le(),
                    Greater => order.is_gt(),
                    GreaterOrEqual => order.is_ge(),
                };
                assert_eq!(value, u8::from(expected), "{mode:?} {sample} vs {level}");
            }
        }
    }
}

#[test]
fn same_length_different_shape_fails_before_writes() {
    let mut dst = [99; 6];
    let status = View::new(&[1u16; 6], Shape::new([2, 1, 3]).unwrap())
        .unwrap()
        .compare_into(
            1,
            Comparison::GreaterOrEqual,
            ViewMut::new(&mut dst, Shape::new([1, 2, 3]).unwrap()).unwrap(),
        );
    assert_eq!(status, Err(ImageError::Layout));
    assert_eq!(dst, [99; 6]);
}

#[test]
fn flat_views_exclude_pool_tails_and_reject_global_offsets() {
    let src = View::new(&[4u16, 5, 6, 99], Shape::new([3]).unwrap()).unwrap();
    let mut mask = [9; 5];
    for (input, output) in [(1, 0), (0, 1)] {
        let result = src.at([input]).unwrap().compare_into(
            5,
            Comparison::Greater,
            ViewMut::new(&mut mask, Shape::new([3]).unwrap())
                .unwrap()
                .at([output])
                .unwrap(),
        );
        assert_eq!(result, Err(ImageError::Bounds));
        assert_eq!(mask, [9; 5]);
    }
    src.compare_into(
        5,
        Comparison::Greater,
        ViewMut::new(&mut mask, Shape::new([3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(mask, [0, 0, 1, 9, 9]);
}

#[test]
fn scalar_and_pair_comparisons_share_partial_order_across_layouts() -> Result<(), ImageError> {
    use chunkprocessing::{types::Comparison::*, BinaryViewMut, Window};
    let samples = [f32::NEG_INFINITY, -0.0, 0.0, f32::INFINITY, f32::NAN];
    let shape = Shape::new([5])?;
    let src = View::new(&samples, shape)?;
    let pieces = [
        View::new(&samples[..2], Shape::new([2])?)?,
        View::new(&samples[2..], Shape::new([3])?)?.at([2])?,
    ];
    let window = Window::slabs(shape, 0, &pieces)?;
    // Low bit first. The two signed zeros compare equal to the threshold.
    for (op, bits) in [
        (Equal, 0b00110u64),
        (NotEqual, 0b11001),
        (Less, 0b00001),
        (LessOrEqual, 0b00111),
        (Greater, 0b01000),
        (GreaterOrEqual, 0b01110),
    ] {
        for (level, expected) in [
            (0., bits),
            (f32::NAN, if matches!(op, NotEqual) { 31 } else { 0 }),
        ] {
            let rhs = [level; 5];
            let mask: [u8; 5] = std::array::from_fn(|i| ((expected >> i) & 1) as u8);
            let mut out = [9; 5];
            src.compare_into(level, op, ViewMut::new(&mut out, shape)?)?;
            assert_eq!(out, mask);
            out.fill(9);
            window.compare_into(level, op, ViewMut::new(&mut out, shape)?)?;
            assert_eq!(out, mask);
            out.fill(9);
            src.compare_into(View::new(&rhs, shape)?, op, ViewMut::new(&mut out, shape)?)?;
            assert_eq!(out, mask);
            let mut packed = [u64::MAX];
            src.compare_into(level, op, BinaryViewMut::packed(&mut packed, shape)?)?;
            assert_eq!(packed, [expected]);
            packed.fill(u64::MAX);
            src.compare_into(
                View::new(&rhs, shape)?,
                op,
                BinaryViewMut::packed(&mut packed, shape)?,
            )?;
            assert_eq!(packed, [expected]);
        }
    }
    Ok(())
}
