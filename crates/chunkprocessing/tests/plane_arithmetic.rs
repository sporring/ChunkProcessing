use chunkprocessing::*;
use serde_json::{from_str, from_value, Value};

const CASES: &str = include_str!("../../../tests/fixtures/plane-arithmetic.json");

#[test]
fn integer_stores_and_input_precision() {
    let cases: Value = from_str(CASES).unwrap();
    macro_rules! check {
        ($t:ty,$case:expr) => {{
            let c = $case;
            let x: $t = from_value(c[1].clone()).unwrap();
            let k: f32 = from_value(c[2].clone()).unwrap();
            let y: $t = from_value(c[3].clone()).unwrap();
            let mut dst = [42; 3];
            let table = [[x]];
            let src = PlaneWindow::from_owners(Shape::new([1; 3]).unwrap(), 0, &table).unwrap();
            convolve_plane_into(
                src,
                0,
                View::new(&[k], Shape::new([1; 3]).unwrap()).unwrap(),
                &mut dst[1..2],
            )
            .unwrap();
            assert_eq!(dst, [42, y, 42]);
            for axis in [Axis::X, Axis::Y, Axis::Z] {
                dst[1] = 42;
                convolve_axis_plane_into(src, 0, axis, &[k], &mut dst[1..2]).unwrap();
                assert_eq!(dst, [42, y, 42]);
            }
        }};
    }
    for c in cases["single"].as_array().unwrap() {
        match c[0].as_str().unwrap() {
            "u8" => check!(u8, c),
            "i8" => check!(i8, c),
            "u16" => check!(u16, c),
            "i16" => check!(i16, c),
            "i32" => check!(i32, c),
            _ => panic!(),
        }
    }
}

#[test]
fn fused_integer_terms_at_centers_and_clipped_edges() {
    let cases: Value = from_str(CASES).unwrap();
    let a: [u8; 5] = from_value(cases["pair_input"].clone()).unwrap();
    let mut w: [f32; 5] = from_value(cases["pair_weights"].clone()).unwrap();
    w.reverse();
    let mut dst = [99; 5];
    let table = [&a[..]];
    let src = PlaneWindow::new(Shape::new([1, 1, 5]).unwrap(), 0, &table).unwrap();
    convolve_axis_plane_into(src, 0, Axis::X, &w, &mut dst).unwrap();
    assert_eq!(
        dst,
        from_value::<[u8; 5]>(cases["axis_x_u8"].clone()).unwrap()
    );
    convolve_plane_into(
        src,
        0,
        View::new(&w, Shape::new([1, 1, 5]).unwrap()).unwrap(),
        &mut dst,
    )
    .unwrap();
    assert_eq!(
        dst,
        from_value::<[u8; 5]>(cases["fixed_u8"].clone()).unwrap()
    );
    let mut signed = [99i8; 5];
    convolve_axis_plane_into(
        PlaneWindow::new(Shape::new([1, 1, 5]).unwrap(), 0, &[&a.map(|x| x as i8)]).unwrap(),
        0,
        Axis::X,
        &w,
        &mut signed,
    )
    .unwrap();
    assert_eq!(
        signed,
        from_value::<[i8; 5]>(cases["axis_x_i8"].clone()).unwrap()
    );
    // Clip two leading taps. The same pair must still fuse at a physical edge.
    let mut clipped = [0.; 9];
    clipped[2..7].copy_from_slice(&w);
    convolve_axis_plane_into(src, 0, Axis::X, &clipped, &mut dst).unwrap();
    assert_eq!(dst[2], 1);
    let mut wide = [0.; 9];
    wide[4..].copy_from_slice(&w);
    let mut nine = [1u8; 9];
    nine[1] = 7;
    let mut out = [99; 9];
    convolve_plane_into(
        PlaneWindow::new(Shape::new([1, 1, 9]).unwrap(), 0, &[&nine]).unwrap(),
        0,
        View::new(&wide, Shape::new([1, 1, 9]).unwrap()).unwrap(),
        &mut out,
    )
    .unwrap();
    assert_eq!(out[4], 1);
}

#[test]
fn integer_fusion_is_independent_of_type_axis_and_support() {
    // At the center and clipped edges the same two nonzero terms give
    // 0.5000000596046448. Separate product rounding would give 0.5.
    let mut taps = [0.; 9];
    taps[..2].copy_from_slice(&[-0.5, 1.0 / 7.0]);
    macro_rules! check {
        ($t:ty) => {{
            let mut line = [0 as $t; 9];
            line[..2].copy_from_slice(&[1, 7]);
            let planes = line.map(|x| [x]);
            for i in [0, 4, 8] {
                let mut k = taps;
                if i == 0 {
                    k.rotate_right(4);
                }
                k.reverse();
                let mut input = line;
                if i == 8 {
                    input.rotate_right(4);
                }
                for (axis, shape, kernel) in [
                    (Axis::X, [1, 1, 9], [1, 1, 9]),
                    (Axis::Y, [1, 9, 1], [1, 9, 1]),
                ] {
                    let mut fixed = [42; 9];
                    let mut pass = [42; 9];
                    let table = [&input[..]];
                    let src =
                        PlaneWindow::new(Shape::new(shape.map(|n| n as u64)).unwrap(), 0, &table)
                            .unwrap();
                    convolve_plane_into(
                        src,
                        0,
                        View::new(&k, Shape::new(kernel.map(|n| n as u64)).unwrap()).unwrap(),
                        &mut fixed,
                    )
                    .unwrap();
                    convolve_axis_plane_into(src, 0, axis, &k, &mut pass).unwrap();
                    assert_eq!(fixed[i], 1);
                    assert_eq!(fixed, pass);
                }
                let mut dst = [42];
                let first = if i == 8 { 4 } else { 0 };
                let window = PlaneWindow::from_owners(
                    Shape::new([9, 1, 1]).unwrap(),
                    first,
                    &planes[..if i == 4 { 9 } else { 5 }],
                )
                .unwrap();
                convolve_axis_plane_into(window, i, Axis::Z, &k, &mut dst).unwrap();
                assert_eq!(dst, [1]);
                convolve_plane_into(
                    window,
                    i,
                    View::new(&k, Shape::new([9, 1, 1]).unwrap()).unwrap(),
                    &mut dst,
                )
                .unwrap();
                assert_eq!(dst, [1]);
            }
        }};
    }
    check!(u8);
    check!(i8);
    check!(u16);
    check!(i16);
    check!(i32);
}

#[test]
fn long_seams_and_typed_intermediates() {
    let owners: Vec<_> = (0..129).map(|i| vec![i as i16 - 64, 7]).collect();
    let mut k = [0.; 129];
    k[0] = 2.;
    k[128] = -1.;
    let mut out = [42i16; 2];
    let src = PlaneWindow::from_owners(Shape::new([129, 1, 2]).unwrap(), 0, &owners).unwrap();
    convolve_plane_into(
        src,
        64,
        View::new(&k, Shape::new([129, 1, 1]).unwrap()).unwrap(),
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [192, 7]);
    convolve_axis_plane_into(src, 64, Axis::Z, &k, &mut out).unwrap();
    assert_eq!(out, [192, 7]);
    let mut pass = [0i16; 2];
    convolve_axis_plane_into(
        PlaneWindow::new(Shape::new([1, 1, 2]).unwrap(), 0, &[&out]).unwrap(),
        0,
        Axis::X,
        &[0.5],
        &mut pass,
    )
    .unwrap();
    assert_eq!(pass, [96, 4]);
    convolve_axis_plane_into(
        PlaneWindow::new(Shape::new([1, 1, 2]).unwrap(), 0, &[&pass]).unwrap(),
        0,
        Axis::Y,
        &[2.],
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [192, 8]);
}

#[test]
fn wide_fixed_integer_rows_match_exact_quarter_sums() {
    // Quarter-integer sums are exact in binary32 at these magnitudes.
    // Compute the oracle entirely in integers, including half-even ties.
    for width in [3usize, 9, 131, 259] {
        let shape = [15, 3, width];
        let flat: Vec<_> = (0..45 * width)
            .map(|i| ((i * 17 + 3) % 251) as u8)
            .collect();
        let views: Vec<_> = flat.chunks(3 * width).collect();
        let owners: Vec<_> = views.iter().map(|row| row.to_vec()).collect();
        let weights: Vec<_> = (0..13 * 3 * 9)
            .map(|i| ((i * 3 + 1) % 7) as f32 - 3.)
            .collect();
        let taps: Vec<_> = weights.iter().map(|&v| v * 0.25).collect();
        for z in [0usize, 6, 14] {
            let needed = z.saturating_sub(6)..15.min(z + 7);
            let mut out = vec![77; 3 * width];
            let mut independent = out.clone();
            convolve_plane_into(
                PlaneWindow::new(
                    Shape::new(shape.map(|n| n as u64)).unwrap(),
                    needed.start,
                    &views[needed.clone()],
                )
                .unwrap(),
                z,
                View::new(&taps, Shape::new([13, 3, 9]).unwrap()).unwrap(),
                &mut out,
            )
            .unwrap();
            convolve_plane_into(
                PlaneWindow::from_owners(
                    Shape::new(shape.map(|n| n as u64)).unwrap(),
                    needed.start,
                    &owners[needed],
                )
                .unwrap(),
                z,
                View::new(&taps, Shape::new([13, 3, 9]).unwrap()).unwrap(),
                &mut independent,
            )
            .unwrap();
            assert_eq!(out, independent);
            for (p, &sample) in out.iter().enumerate() {
                let mut sum = 0;
                for (i, &w) in weights.iter().rev().enumerate() {
                    let sz = (z + i / 27).wrapping_sub(6);
                    let sy = (p / width + i / 9 % 3).wrapping_sub(1);
                    let sx = (p % width + i % 9).wrapping_sub(4);
                    if sz < 15 && sy < 3 && sx < width {
                        sum += i32::from(flat[(sz * 3 + sy) * width + sx]) * w as i32;
                    }
                }
                let q = sum.max(0) / 4;
                let rem = sum.max(0) % 4;
                let expected = (q + i32::from(rem > 2 || (rem == 2 && q % 2 == 1))).min(255);
                assert_eq!(i32::from(sample), expected, "w={width} z={z} p={p}");
            }
        }
    }
}

#[test]
fn signed_cancellation_and_fused_overflow() {
    let line = [16_777_217i32, 1, -16_777_216];
    let mut out = [77; 3];
    convolve_plane_into(
        PlaneWindow::new(Shape::new([1, 1, 3]).unwrap(), 0, &[&line]).unwrap(),
        0,
        View::new(&[1.; 3], Shape::new([1, 1, 3]).unwrap()).unwrap(),
        &mut out,
    )
    .unwrap();
    // Binary64 preserves the low bit of the source and the second term.
    assert_eq!(out[1], 2);
    // The first tap overflows in binary32. Adding a finite product to infinity by FMA
    // preserves infinity. Splitting would produce opposite infinities and NaN.
    let mut result = [77; 5];
    convolve_axis_plane_into(
        PlaneWindow::from_owners(Shape::new([1, 1, 5]).unwrap(), 0, &[[2i32; 5]]).unwrap(),
        0,
        Axis::X,
        &[0., 0., 0., -f32::MAX, f32::MAX],
        &mut result,
    )
    .unwrap();
    assert_eq!(result[2], 0); // Both products fit in binary64.
    let mut narrow = [77i16; 5];
    convolve_axis_plane_into(
        PlaneWindow::from_owners(Shape::new([1, 1, 5]).unwrap(), 0, &[[2i16; 5]]).unwrap(),
        0,
        Axis::X,
        &[0., 0., 0., -f32::MAX, f32::MAX],
        &mut narrow,
    )
    .unwrap();
    assert_eq!(narrow[2], i16::MAX);
    // Fusing the second product avoids a spurious overflow before cancellation.
    convolve_axis_plane_into(
        PlaneWindow::from_owners(Shape::new([1, 1, 5]).unwrap(), 0, &[[1i32, 2, 1, 0, 0]]).unwrap(),
        0,
        Axis::X,
        &[0., 0., -f32::MAX, f32::MAX, -f32::MAX],
        &mut result,
    )
    .unwrap();
    assert_eq!(result[2], 0);
    convolve_axis_plane_into(
        PlaneWindow::from_owners(Shape::new([1, 1, 5]).unwrap(), 0, &[[1i16, 2, 1, 0, 0]]).unwrap(),
        0,
        Axis::X,
        &[0., 0., -f32::MAX, f32::MAX, -f32::MAX],
        &mut narrow,
    )
    .unwrap();
    assert_eq!(narrow[2], 0);
}

#[test]
fn float_pair_fuses_at_the_center_and_both_physical_edges() {
    let cases: Value = from_str(CASES).unwrap();
    let input: [f32; 5] = from_value(cases["pair_input"].clone()).unwrap();
    let w: [f32; 5] = from_value(cases["pair_weights"].clone()).unwrap();
    let bits: u32 = from_value(cases["pair_f32_center_bits"].clone()).unwrap();
    for i in [0usize, 2, 4] {
        let mut line = input;
        let mut taps = w;
        line.rotate_right(i.saturating_sub(2));
        taps.rotate_right(2usize.saturating_sub(i));
        taps.reverse();
        let mut fixed = [0.; 5];
        let mut axis = [0.; 5];
        let table = [&line[..]];
        let src = PlaneWindow::new(Shape::new([1, 1, 5]).unwrap(), 0, &table).unwrap();
        convolve_plane_into(
            src,
            0,
            View::new(&taps, Shape::new([1, 1, 5]).unwrap()).unwrap(),
            &mut fixed,
        )
        .unwrap();
        convolve_axis_plane_into(src, 0, Axis::X, &taps, &mut axis).unwrap();
        assert_eq!(fixed[i].to_bits(), bits);
        assert_eq!(fixed.map(f32::to_bits), axis.map(f32::to_bits));
    }
}
