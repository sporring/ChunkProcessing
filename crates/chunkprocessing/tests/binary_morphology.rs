use chunkprocessing::{Ball, BinaryOp, BinaryPlaneWindow, BinaryViewMut, MorphologyError, Shape};
use serde_json::{from_str, from_value, Value};

#[test]
fn composed_lines_match_directional_fixtures() {
    let cases: Vec<Value> = from_str(include_str!(
        "../../../tests/fixtures/binary-morphology.json"
    ))
    .unwrap();
    for case in cases {
        let shape: [usize; 3] = from_value(case["shape_zyx"].clone()).unwrap();
        let [depth, height, width] = shape;
        let radius: u32 = from_value(case["radius"].clone()).unwrap();
        let op = match case["op"].as_str().unwrap() {
            "dilate" => BinaryOp::Dilate,
            "erode" => BinaryOp::Erode,
            _ => panic!("unknown operation"),
        };
        let mut planes = vec![vec![u8::from(op == BinaryOp::Erode); width * height]; depth];
        if op == BinaryOp::Dilate {
            planes[depth / 2][height / 2 * width + width / 2] = 1;
        }
        if let Some(hole) = case.get("hole_zyx") {
            let [z, y, x]: [usize; 3] = from_value(hole.clone()).unwrap();
            planes[z][y * width + x] = 0;
        }
        // Tiny test oracle only. A streaming caller releases consumed planes as it advances.
        let filter = if op == BinaryOp::Erode {
            chunkprocessing::BinaryFilter::Erode
        } else {
            chunkprocessing::BinaryFilter::Dilate
        };
        for (op, line) in Ball::new(radius).unwrap().approximate().passes(filter) {
            planes = (0..depth)
                .map(|z| {
                    let range = line.input_range(op, depth, z).unwrap();
                    let window: Vec<_> = planes[range.clone()].iter().map(Vec::as_slice).collect();
                    let mut out = vec![99; width * height + 2];
                    let end = out.len() - 1;
                    line.apply(
                        BinaryPlaneWindow::bytes(
                            Shape::new(shape.map(|n| n as u64)).unwrap(),
                            range.start,
                            &window,
                        )
                        .unwrap(),
                        op,
                        z,
                        BinaryViewMut::bytes(
                            &mut out[1..end],
                            Shape::new([height as u64, width as u64]).unwrap(),
                        )
                        .unwrap(),
                    )
                    .unwrap();
                    assert_eq!((out[0], out[end]), (99, 99));
                    out[1..end].to_vec()
                })
                .collect();
        }
        let rows: Vec<u16> = from_value(case["rows"].clone()).unwrap();
        assert_eq!(rows.len(), height * depth);
        for (i, row) in planes
            .iter()
            .flat_map(|p| p.chunks_exact(width))
            .enumerate()
        {
            for (x, &value) in row.iter().enumerate() {
                assert_eq!(
                    value,
                    ((rows[i] >> x) & 1) as u8,
                    "{op:?} r={radius} row={i} x={x}"
                );
            }
        }
    }
}

#[test]
fn asymmetric_halos_clip_only_at_physical_edges() {
    let z = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    assert_eq!(z.input_range(BinaryOp::Dilate, 5, 0).unwrap(), 0..2);
    assert_eq!(z.input_range(BinaryOp::Dilate, 5, 4).unwrap(), 4..5);
    let backwards = Ball::new(3)
        .unwrap()
        .approximate()
        .decompose()
        .nth(3)
        .unwrap();
    assert_eq!(backwards.input_range(BinaryOp::Dilate, 5, 3).unwrap(), 2..4);
    assert_eq!(backwards.input_range(BinaryOp::Dilate, 5, 0).unwrap(), 0..1);
    assert_eq!(Ball::new(32).unwrap().approximate().decompose().count(), 13);
    assert!(matches!(Ball::new(33), Err(MorphologyError::Radius)));
}

#[test]
fn z_pass_borrows_planes_from_dense_and_split_chunks() {
    // Radius two uses a four-sample Z line with offsets -1, 0, 1, 2.
    let line = Ball::new(2)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    let dense = [0u8, 0, 0, 1, 0, 0, 0];
    let expected = [0, 1, 1, 1, 1, 0, 0];
    let left = [0u8, 0];
    let center = [0u8];
    let right = [1u8, 0, 0, 0];
    let split = [&left[..], &center[..], &right[..]];

    // The current kernel takes plane references. Only these descriptors change.
    let run = |chunks: &[&[u8]]| {
        let mut borrowed = chunks
            .iter()
            .flat_map(|chunk| chunk.iter())
            .map(std::slice::from_ref);
        let planes: [_; 7] = std::array::from_fn(|_| borrowed.next().unwrap());
        assert!(borrowed.next().is_none());
        let mut out = [99; 7];
        for z in 0..out.len() {
            let range = line.input_range(BinaryOp::Dilate, 7, z).unwrap();
            line.apply(
                BinaryPlaneWindow::bytes(
                    Shape::new([7, 1, 1]).unwrap(),
                    range.start,
                    &planes[range],
                )
                .unwrap(),
                BinaryOp::Dilate,
                z,
                BinaryViewMut::bytes(&mut out[z..=z], Shape::new([1, 1]).unwrap()).unwrap(),
            )
            .unwrap();
        }
        assert_eq!(out, expected);
    };
    run(&[&dense]);
    run(&split);
    for cut in 1..dense.len() {
        run(&[&dense[..cut], &dense[cut..]]);
    }

    // Only the last physical plane can use a singleton window for this +Z pass.
    let forward = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    let mut dst = [99];
    let window = [&center[..]];
    let status = forward.apply(
        BinaryPlaneWindow::bytes(Shape::new([7, 1, 1]).unwrap(), 2, &window).unwrap(),
        BinaryOp::Dilate,
        2,
        BinaryViewMut::bytes(&mut dst, Shape::new([1, 1]).unwrap()).unwrap(),
    );
    assert_eq!(status, Err(MorphologyError::Window));
    assert_eq!(dst, [99]);
    forward
        .apply(
            BinaryPlaneWindow::bytes(Shape::new([7, 1, 1]).unwrap(), 6, &window).unwrap(),
            BinaryOp::Dilate,
            6,
            BinaryViewMut::bytes(&mut dst, Shape::new([1, 1]).unwrap()).unwrap(),
        )
        .unwrap();
    assert_eq!(dst, [0]);
}

#[test]
fn invalid_windows_leave_output_untouched() {
    let z = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .nth(2)
        .unwrap();
    let mut out = [99; 2];
    let row: &[u8] = &[1, 0];
    for (shape, index, input) in [
        ([2, 1, 2], 0, vec![row]),
        ([2, 1, 2], 0, vec![row, &row[..1]]),
        ([2, 1, 2], 2, vec![row]),
        ([2, 0, 2], 0, vec![row, row]),
        ([2, usize::MAX, 2], 0, vec![row, row]),
        ([1, 1, 1], 0, vec![&row[..1]]),
    ] {
        let window = Shape::new(shape.map(|n| n as u64))
            .and_then(|shape| BinaryPlaneWindow::bytes(shape, 0, &input));
        if let Ok(src) = window {
            assert!(z
                .apply(
                    src,
                    BinaryOp::Dilate,
                    index,
                    BinaryViewMut::bytes(&mut out, Shape::new([1, 2]).unwrap()).unwrap()
                )
                .is_err());
        }
        assert_eq!(out, [99; 2]);
    }
}

#[test]
fn xy_is_the_per_pass_projection_of_an_infinite_stack() {
    use chunkprocessing::BinaryFilter::*;
    assert!(Ball::new(33).is_err());
    let (h, w) = (17, 65);
    for r in 0..=32 {
        for filter in [Erode, Dilate, Open, Close] {
            let mut projected = Ball::new(r).unwrap().approximate().xy().passes(filter);
            let count = Ball::new(r).unwrap().approximate().decompose().count();
            for (i, (op, line)) in Ball::new(r)
                .unwrap()
                .approximate()
                .passes(filter)
                .enumerate()
            {
                let range = line.input_range(op, 33, 16).unwrap();
                // The third dilation element is pure Z. Erosion reverses the order.
                let src: Vec<u8> = (0..h * w)
                    .map(|p| u8::from((p * 31 % 97 < 9) == (op == BinaryOp::Dilate)))
                    .collect();
                let mut expected = vec![0; h * w];
                let repeated = vec![src.as_slice(); range.len()];
                line.apply(
                    BinaryPlaneWindow::bytes(
                        Shape::new([33, h as u64, w as u64]).unwrap(),
                        range.start,
                        &repeated,
                    )
                    .unwrap(),
                    op,
                    16,
                    BinaryViewMut::bytes(&mut expected, Shape::new([h as u64, w as u64]).unwrap())
                        .unwrap(),
                )
                .unwrap();
                if i % count == if op == BinaryOp::Dilate { 2 } else { count - 3 } {
                    assert_eq!(expected, src);
                    continue;
                }
                let (xy_op, xy) = projected.next().unwrap();
                assert_eq!(xy_op, op);
                let mut words = vec![0u64; h * 2];
                for (p, &x) in src.iter().enumerate() {
                    words[p / w * 2 + p % w / 64] |= u64::from(x) << (p % w % 64);
                }
                for (depth, z) in [(1, 0), (7, 4)] {
                    assert_eq!(xy.input_range(op, depth, z).unwrap(), z..z + 1);
                    let mut out = vec![9; h * w];
                    xy.apply(
                        BinaryPlaneWindow::bytes(
                            Shape::new([depth as u64, h as u64, w as u64]).unwrap(),
                            z,
                            &[&src],
                        )
                        .unwrap(),
                        op,
                        z,
                        BinaryViewMut::bytes(&mut out, Shape::new([h as u64, w as u64]).unwrap())
                            .unwrap(),
                    )
                    .unwrap();
                    assert_eq!(out, expected);
                    let mut bits = vec![u64::MAX; h * 2];
                    xy.apply(
                        BinaryPlaneWindow::packed(
                            Shape::new([depth as u64, h as u64, w as u64]).unwrap(),
                            z,
                            &[&words],
                        )
                        .unwrap(),
                        op,
                        z,
                        BinaryViewMut::packed(&mut bits, Shape::new([h as u64, w as u64]).unwrap())
                            .unwrap(),
                    )
                    .unwrap();
                    for (p, &x) in expected.iter().enumerate() {
                        assert_eq!(
                            (bits[p / w * 2 + p % w / 64] >> (p % w % 64)) & 1,
                            u64::from(x)
                        );
                    }
                    assert!(bits.as_chunks::<2>().0.iter().all(|pair| pair[1] <= 1));
                }
            }
            assert!(projected.next().is_none());
        }
    }
}
