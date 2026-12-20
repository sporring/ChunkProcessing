use chunkprocessing::{binary_plan, components::*, BinaryFilter::*, BinaryOp};
#[test]
fn plans() {
    for (r, n) in [(0, 0), (1, 3), (3, 7), (5, 13), (32, 13)] {
        for (f, first) in [(Open, BinaryOp::Erode), (Close, BinaryOp::Dilate)] {
            let plan: Vec<_> = binary_plan(f, r).unwrap().collect();
            assert_eq!(plan.len(), 2 * n);
            for (i, (op, _)) in plan.iter().enumerate() {
                assert_eq!(*op == first, i < n)
            }
        }
    }
    assert!(binary_plan(Open, 33).is_err());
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
    magnitude_into([&[3.], &[4.], &[0.]], &mut u).unwrap();
    assert_eq!(u, [5.]);
    project_into(
        [&[1.], &[2.], &[3.]],
        [[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]],
        [&mut u, &mut v, &mut w],
    )
    .unwrap();
    assert_eq!([u, v, w], [[2.], [3.], [1.]]);
}
#[test]
fn vectors_and_lookup() {
    let lut: [u8; 768] = std::array::from_fn(|i| match i / 256 {
        0 => 255 - i as u8,
        1 => 0,
        _ => i as u8,
    });
    let mut dst = [77; 6];
    map_rgb_into(&[1, 2, 3, 4, 5, 6], &lut, &mut dst).unwrap();
    assert_eq!(dst, [254, 0, 3, 251, 0, 6]);
    assert!(map_rgb_into(&[1; 6], &lut[..767], &mut dst).is_err());
    let v: [&[f32]; 3] = [&[3., 0.], &[4., 0.], &[0., 0.]];
    let mut a = [0.; 2];
    let mut b = [0.; 2];
    let mut c = [0.; 2];
    squared_magnitude_into(v, &mut a).unwrap();
    assert_eq!(a, [25., 0.]);
    dot_into(v, [2., 1., 0.], &mut b).unwrap();
    assert_eq!(b, [10., 0.]);
    cross_into(v, [0., 0., 1.], [&mut a, &mut b, &mut c]).unwrap();
    assert_eq!([a, b, c], [[4., 0.], [-3., 0.], [0., 0.]]);
    assert!(angle_into(v, [0.; 3], &mut a).is_err());
    angle_into(v, [0., 0., 1.], &mut a).unwrap();
    assert_eq!(a[0], std::f32::consts::FRAC_PI_2);
    assert!(a[1].is_nan());
}
#[test]
fn compounds() {
    use chunkprocessing::{
        binary_branches,
        intensity::{logic_into, Logic},
        BinaryContrast::*,
    };
    for (op, expected) in [
        (WhiteTopHat, (None, Some(Open), 3)),
        (BlackTopHat, (Some(Close), None, 3)),
        (Gradient, (Some(Dilate), Some(Erode), 3)),
        (Contour, (None, Some(Erode), 1)),
    ] {
        assert_eq!(binary_branches(op, 3).unwrap(), expected);
    }
    let mut out = [99; 4];
    logic_into(&[0, 0, 1, 1], &[0, 1, 0, 1], Logic::Difference, &mut out).unwrap();
    assert_eq!(out, [0, 0, 1, 0]);
}
