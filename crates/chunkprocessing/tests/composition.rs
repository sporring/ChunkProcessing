use chunkprocessing::Matrix3;
use chunkprocessing::Vector3;
use chunkprocessing::{
    color::*, linear_algebra::*, Ball, BinaryFilter::*, BinaryOp, SymmetricMatrix3,
};
#[test]
fn plans() {
    for (r, n) in [(0, 0), (1, 3), (3, 7), (5, 13), (32, 13)] {
        for (f, first) in [(Open, BinaryOp::Erode), (Close, BinaryOp::Dilate)] {
            let plan: Vec<_> = Ball::new(r).unwrap().approximate().passes(f).collect();
            assert_eq!(plan.len(), 2 * n);
            for (i, (op, _)) in plan.iter().enumerate() {
                assert_eq!(*op == first, i < n)
            }
        }
    }
    assert!(Ball::new(33).is_err());
}
#[test]
fn components() {
    let a = [1, 2, 3, 4, 5, 6];
    let [mut x, mut y, mut z] = [[0; 2]; 3];
    split_rgb_into(&a, [&mut x, &mut y, &mut z]).unwrap();
    assert_eq!([x, y, z], [[1, 4], [2, 5], [3, 6]]);
    let mut b = [9; 6];
    assert!(join_rgb_into([&x, &y, &z[..1]], &mut b).is_err());
    assert_eq!(b, [9; 6]);
    join_rgb_into([&x, &y, &z], &mut b).unwrap();
    assert_eq!(a, b);
    let [mut u, mut v, mut w] = [[0.; 1]; 3];
    rgb_scale_into(&[0, 128, 255], [0., 1.], [&mut u, &mut v, &mut w]).unwrap();
    assert_eq!([u, v, w], [[0.], [128. / 255.], [1.]]);
    Vector3::<&[f32]>([&[3.], &[4.], &[0.]])
        .magnitude_into(&mut u)
        .unwrap();
    assert_eq!(u, [5.]);
    Vector3::<&[f32]>([&[1.], &[2.], &[3.]])
        .project_into(
            Matrix3([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]),
            Vector3([&mut u, &mut v, &mut w]),
        )
        .unwrap();
    assert_eq!([u, v, w], [[2.], [3.], [1.]]);
}
#[test]
fn mismatched_lengths_leave_destinations_untouched() -> Result<(), chunkprocessing::ImageError> {
    use chunkprocessing::{types::Logic, BinaryView, Comparison, ImageError, Shape, View, ViewMut};

    let mut dst = [99; 2];
    let wrong = Err(ImageError::Buffer);
    for (a, b) in [(&[1][..], &[2, 3][..]), (&[1, 2][..], &[3, 4, 5][..])] {
        let shape = Shape::new([2])?;
        let other = Shape::new([b.len() as u64])?;
        let src = View::new(a, Shape::new([a.len() as u64])?)?;
        let rhs = View::new(b, other)?;
        let mismatch = Err(ImageError::Layout);
        assert_eq!(
            src.mask_into(
                BinaryView::bytes(b, other)?,
                0,
                ViewMut::new(&mut dst, shape)?
            ),
            mismatch
        );
        assert_eq!(
            src.bitwise_into(rhs, Logic::And, ViewMut::new(&mut dst, shape)?),
            mismatch
        );
        assert_eq!(
            src.compare_into(rhs, Comparison::Equal, ViewMut::new(&mut dst, shape)?),
            mismatch
        );
        assert_eq!(dst, [99; 2]);
    }

    for axis in 0..3 {
        let [mut r, mut g, mut b] = [[99; 3]; 3];
        let mut outputs = [&mut r[..2], &mut g[..], &mut b[..]];
        outputs.rotate_right(axis);
        assert_eq!(split_rgb_into(&[1; 9], outputs), wrong);
        assert_eq!([r, g, b], [[99; 3]; 3]);

        let mut vectors = [&[1.0; 2][..]; 3];
        vectors[axis] = &[1.0; 3];
        let mut magnitude = [99.0; 2];
        assert_eq!(Vector3(vectors).magnitude_into(&mut magnitude), wrong);
        assert_eq!(magnitude, [99.0; 2]);
    }
    Ok(())
}
#[test]
fn rgb_lookup_borrows_independent_or_shared_tables() {
    let red = std::array::from_fn(|i| 255 - i as u8);
    let green = [0; 256];
    let blue = std::array::from_fn(|i| i as u8);
    let mut dst = [77; 6];
    map_rgb_into(&[1, 2, 3, 4, 5, 6], [&red, &green, &blue], &mut dst).unwrap();
    assert_eq!(dst, [254, 0, 3, 251, 0, 6]);
    map_rgb_into(&[0, 255, 1, 127, 128, 254], [&red; 3], &mut dst).unwrap();
    assert_eq!(dst, [255, 0, 254, 128, 127, 1]);
    map_rgb_into(&[], [&red; 3], &mut []).unwrap();
}

#[test]
fn rgb_lookup_rejects_partial_pixels_and_mismatched_buffers_before_writing() {
    let mut dst = [77; 6];
    for (n, m) in [(5, 5), (3, 6), (6, 3)] {
        assert_eq!(
            map_rgb_into(&[1; 6][..n], [&[0; 256]; 3], &mut dst[..m]),
            Err(chunkprocessing::ImageError::Buffer)
        );
        assert_eq!(dst, [77; 6]);
    }
}

#[test]
fn vectors() {
    let v: [&[f32]; 3] = [&[3., 0.], &[4., 0.], &[0., 0.]];
    let mut a = [0.; 2];
    let mut b = [0.; 2];
    let mut c = [0.; 2];
    Vector3(v).squared_magnitude_into(&mut a).unwrap();
    assert_eq!(a, [25., 0.]);
    Vector3(v).dot_into(Vector3([2., 1., 0.]), &mut b).unwrap();
    assert_eq!(b, [10., 0.]);
    Vector3(v)
        .cross_into(Vector3([0., 0., 1.]), Vector3([&mut a, &mut b, &mut c]))
        .unwrap();
    assert_eq!([a, b, c], [[4., 0.], [-3., 0.], [0., 0.]]);
    assert!(Vector3(v).angle_into(Vector3([0.; 3]), &mut a).is_err());
    Vector3(v)
        .angle_into(Vector3([0., 0., 1.]), &mut a)
        .unwrap();
    assert_eq!(a[0], std::f32::consts::FRAC_PI_2);
    assert!(a[1].is_nan());
}
#[test]
fn compounds() -> Result<(), chunkprocessing::ImageError> {
    use chunkprocessing::{types::Logic, BinaryDifference::*, BinaryView, BinaryViewMut, Shape};
    for (op, expected) in [
        (WhiteTopHat, (None, Some(Open), 3)),
        (BlackTopHat, (Some(Close), None, 3)),
        (Gradient, (Some(Dilate), Some(Erode), 3)),
        (Contour, (None, Some(Erode), 1)),
    ] {
        assert_eq!(
            Ball::new(3)?.approximate().branches(op),
            (expected.0, expected.1, Ball::new(expected.2)?.approximate())
        );
    }
    let mut out = [99; 4];
    let shape = Shape::new([4])?;
    BinaryView::bytes(&[0, 0, 1, 1], shape)?.logic_into(
        BinaryView::bytes(&[0, 1, 0, 1], shape)?,
        Logic::Difference,
        BinaryViewMut::bytes(&mut out, shape)?,
    )?;
    assert_eq!(out, [0, 0, 1, 0]);
    Ok(())
}

#[test]
fn outer_product3_order_special_values_and_partitions() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/outer-product3.json")).unwrap();
    let [x, y, z]: [f32; 3] = serde_json::from_value(fixture["gradient"].clone()).unwrap();
    let expected: [f32; 6] = serde_json::from_value(fixture["symmetric"].clone()).unwrap();
    let mut single = [[0.; 1]; 6];
    outer_product3_into(
        Vector3([&[x], &[y], &[z]]),
        SymmetricMatrix3::from_array(single.each_mut().map(|a| &mut a[..])),
    )
    .unwrap();
    assert_eq!(single.map(|a| a[0]), expected);

    const N: usize = 131;
    let values = [
        0.,
        -0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
        f32::MIN_POSITIVE,
        1.25,
        -2.75,
    ];
    let input: [[f32; N]; 3] = std::array::from_fn(|axis| {
        std::array::from_fn(|i| {
            if i < 81 {
                values[[i / 9, i % 9, (i + 2) % 9][axis]]
            } else {
                (i as f32 - 99.25) / (axis + 3) as f32
            }
        })
    });
    let mut whole = [[0.; N]; 6];
    let mut split = [[0.; N]; 6];
    outer_product3_into(
        Vector3(input.each_ref().map(|a| &a[..])),
        SymmetricMatrix3::from_array(whole.each_mut().map(|a| &mut a[..])),
    )
    .unwrap();
    for (lo, hi) in [(0, 1), (1, 64), (64, 129), (129, N)] {
        outer_product3_into(
            Vector3(input.each_ref().map(|a| &a[lo..hi])),
            SymmetricMatrix3::from_array(split.each_mut().map(|a| &mut a[lo..hi])),
        )
        .unwrap();
    }
    for (k, (a, b)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        .into_iter()
        .enumerate()
    {
        for i in 0..N {
            let scalar = input[a][i] * input[b][i];
            for v in [whole[k][i], split[k][i]] {
                if scalar.is_nan() {
                    assert!(v.is_nan());
                } else {
                    assert_eq!(v.to_bits(), scalar.to_bits());
                }
            }
        }
    }
}

#[test]
fn outer_product3_invalid_lengths_are_atomic() {
    let mut out = [[17.; 2]; 6];
    for short in 0..9 {
        let n = |i| if i == short { 1 } else { 2 };
        let inputs = std::array::from_fn(|i| &[3., 5.][..n(i)]);
        let mut i = 3;
        let outputs = out.each_mut().map(|d| {
            let len = n(i);
            i += 1;
            &mut d[..len]
        });
        assert_eq!(
            outer_product3_into(Vector3(inputs), SymmetricMatrix3::from_array(outputs)),
            Err(chunkprocessing::ImageError::Buffer)
        );
        assert_eq!(out, [[17.; 2]; 6]);
    }
    assert!(outer_product3_into(
        Vector3([&[]; 3]),
        SymmetricMatrix3::from_array(out.each_mut().map(|a| &mut a[..0]))
    )
    .is_err());
}

#[test]
fn vector_field_borrows_independent_xyz_components() {
    let x = [1., 2.];
    let y = [3., 4.];
    let z = [5., 6.];
    let src: Vector3<&[f32]> = Vector3([&x, &y, &z]);
    let axis: Vector3<f32> = Vector3([0., 0., 1.]);
    let mut a = [99.; 3];
    let mut b = [99.; 3];
    let mut c = [99.; 3];
    let dst: Vector3<&mut [f32]> = Vector3([&mut a[..2], &mut b[..2], &mut c[..2]]);
    src.cross_into(axis, dst).unwrap();
    assert_eq!(a, [3., 4., 99.]);
    assert_eq!(b, [-1., -2., 99.]);
    assert_eq!(c, [0., 0., 99.]);
    assert_eq!(
        std::mem::size_of_val(&src),
        3 * std::mem::size_of::<&[f32]>()
    );
}
