use chunkprocessing::{binary_lines, BinaryOp, MorphologyError, PlaneWindow};
use serde_json::{from_str, from_value, Value};

#[test]
fn composed_lines_match_stackprocessing() {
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
        for line in binary_lines(radius).unwrap() {
            planes = (0..depth)
                .map(|z| {
                    let range = line.input_range(depth, z).unwrap();
                    let window: Vec<_> = planes[range.clone()].iter().map(Vec::as_slice).collect();
                    let mut out = vec![99; width * height + 2];
                    let end = out.len() - 1;
                    line.apply_into(
                        op,
                        PlaneWindow::new(shape, range.start, &window).unwrap(),
                        z,
                        &mut out[1..end],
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
    let z = binary_lines(1).unwrap().nth(2).unwrap();
    assert_eq!(z.input_range(5, 0).unwrap(), 0..2);
    assert_eq!(z.input_range(5, 4).unwrap(), 4..5);
    let backwards = binary_lines(3).unwrap().nth(3).unwrap();
    assert_eq!(backwards.input_range(5, 3).unwrap(), 2..4);
    assert_eq!(backwards.input_range(5, 0).unwrap(), 0..1);
    assert_eq!(binary_lines(32).unwrap().count(), 13);
    assert!(matches!(binary_lines(33), Err(MorphologyError::Radius)));
}

#[test]
fn z_pass_borrows_planes_from_dense_and_split_chunks() {
    // Radius two uses a four-sample Z line with offsets -1, 0, 1, 2.
    let line = binary_lines(2).unwrap().nth(2).unwrap();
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
            let range = line.input_range(7, z).unwrap();
            line.apply_into(
                BinaryOp::Dilate,
                PlaneWindow::new([7, 1, 1], range.start, &planes[range]).unwrap(),
                z,
                &mut out[z..=z],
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
    let forward = binary_lines(1).unwrap().nth(2).unwrap();
    let mut dst = [99];
    let window = [&center[..]];
    let status = forward.apply_into(
        BinaryOp::Dilate,
        PlaneWindow::new([7, 1, 1], 2, &window).unwrap(),
        2,
        &mut dst,
    );
    assert_eq!(status, Err(MorphologyError::Window));
    assert_eq!(dst, [99]);
    forward
        .apply_into(
            BinaryOp::Dilate,
            PlaneWindow::new([7, 1, 1], 6, &window).unwrap(),
            6,
            &mut dst,
        )
        .unwrap();
    assert_eq!(dst, [0]);
}

#[test]
fn invalid_windows_leave_output_untouched() {
    let z = binary_lines(1).unwrap().nth(2).unwrap();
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
        if let Ok(src) = PlaneWindow::new(shape, 0, &input) {
            assert!(z
                .apply_into(BinaryOp::Dilate, src, index, &mut out)
                .is_err());
        }
        assert_eq!(out, [99; 2]);
    }
}

#[test]
fn xy_is_the_per_pass_projection_of_an_infinite_stack() {
    use chunkprocessing::{binary_plan, binary_plan_xy, BinaryFilter::*};
    assert!(binary_plan_xy(Open, 33).is_err());
    let (h, w) = (17, 65);
    for r in 0..=32 {
        for filter in [Erode, Dilate, Open, Close] {
            let mut projected = binary_plan_xy(filter, r).unwrap();
            let count = binary_lines(r).unwrap().count();
            for (i, (op, line)) in binary_plan(filter, r).unwrap().enumerate() {
                let range = line.input_range(33, 16).unwrap();
                // Pure Z is always the third pass in each nonempty group.
                let src: Vec<u8> = (0..h * w)
                    .map(|p| u8::from((p * 31 % 97 < 9) == (op == BinaryOp::Dilate)))
                    .collect();
                let mut expected = vec![0; h * w];
                let repeated = vec![src.as_slice(); range.len()];
                line.apply_into(
                    op,
                    PlaneWindow::new([33, h, w], range.start, &repeated).unwrap(),
                    16,
                    &mut expected,
                )
                .unwrap();
                if i % count == 2 {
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
                    assert_eq!(xy.input_range(depth, z).unwrap(), z..z + 1);
                    let mut out = vec![9; h * w];
                    xy.apply_into(
                        op,
                        PlaneWindow::new([depth, h, w], z, &[&src]).unwrap(),
                        z,
                        &mut out,
                    )
                    .unwrap();
                    assert_eq!(out, expected);
                    let mut bits = vec![u64::MAX; h * 2];
                    xy.apply_packed_into(
                        op,
                        PlaneWindow::new([depth, h, 2], z, &[&words]).unwrap(),
                        w,
                        z,
                        &mut bits,
                    )
                    .unwrap();
                    for (p, &x) in expected.iter().enumerate() {
                        assert_eq!(
                            (bits[p / w * 2 + p % w / 64] >> (p % w % 64)) & 1,
                            u64::from(x)
                        );
                    }
                    assert!(bits.chunks_exact(2).all(|pair| pair[1] <= 1));
                }
            }
            assert!(projected.next().is_none());
        }
    }
}
