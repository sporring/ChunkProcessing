use chunkprocessing::registration::*;
use chunkprocessing::View;
use chunkprocessing::{Affine3, Point2, Point3, Shape};
#[test]
fn matching() {
    let a = [[0., 0., 0.], [3., 2., 0.]].map(Point3::from);
    let mut dst = [77.; 4];
    distances_into(&a, [1., 2., 1.], &mut dst).unwrap();
    assert_eq!(dst, [0., 5., 5., 0.]);
    assert_eq!(matching_distance(&[], &[]).unwrap(), 0.);
    assert!(matching_distance(&a, &[]).unwrap().is_infinite());
    assert_eq!(matching_distance(&a, &[a[1], a[0]]).unwrap(), 0.);
    assert_eq!(
        matching_distance(
            &[Point3::default()],
            &[[0.; 3], [6., 0., 0.]].map(Point3::from)
        )
        .unwrap(),
        3.
    );
    let x = [[1., 0., 0.], [3., 0., 0.]];
    let y = [[2., 0., 0.], [0., 0., 0.]];
    assert_eq!(
        matching_distance(&x.map(Point3::from), &y.map(Point3::from)).unwrap(),
        1.
    );
}
#[test]
fn directions_and_search() {
    let a = [[0., 0., 0.], [2., 0., 0.], [0., 4., 0.], [0., 0., 6.]];
    let b = a.map(|[x, y, z]| [x + 3., y - 1., z + 2.]);
    let (a, b) = (a.map(Point3::from), b.map(Point3::from));
    let result = register(&a, &b, Options::default()).unwrap();
    assert_eq!(result.distance, 0.);
    assert!(result.converged && result.iterations == 14);
    for (x, y) in a.into_iter().zip(b) {
        assert_eq!(result.forward.transform(x), y);
        assert_eq!(result.inverse.transform(y), x);
    }
    let v = [[0., -2., 0., 5.], [3., 0., 0., -4.], [0., 0., 1., 1.]];
    let p = [4., 1., 2.];
    let map = Affine3::from_rows(v);
    assert_eq!(map.into_rows(), v);
    assert_eq!(map.linear.transform(Point3::from(p)).xyz(), [-2., 12., 2.]);
    assert_eq!(map.transform(Point3::from(p)).xyz(), [3., 8., 3.]);
    let m = chunkprocessing::SymmetricMatrix3::from_array([1., 2., 3., 4., 5., 6.]);
    assert_eq!(m.transform(Point3::from(p)).xyz(), [12., 22., 29.]);
    let actual = map
        .inverse()
        .unwrap()
        .transform(map.transform(Point3::from(p)))
        .xyz();
    for i in 0..3 {
        assert!((actual[i] - p[i]).abs() < 1e-10);
    }
    assert!(Affine3::from_rows([[0.; 4]; 3]).inverse().is_err());
    assert!(register(&a, &[], Options::default()).is_err());
}
#[test]
fn fitted_translation_moves_features_back_to_fixed_coordinates() {
    let shape = Shape::new([3, 4]).unwrap();
    let fixed = View::new(&[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.], shape).unwrap();
    // The moving image has shifted one pixel right and one pixel up.
    let moving = View::new(&[0., 5., 6., 7., 0., 9., 10., 11., 0., 0., 0., 0.], shape).unwrap();
    assert_eq!(fit_plane_translation(fixed, moving, 1, 1.), Ok([-1, 1]));
    assert_eq!(fit_plane_translation(moving, fixed, 1, 1.), Ok([1, -1]));
}

#[test]
fn sections_and_outlier() {
    assert_eq!(
        fit_plane_translation(
            View::new(&[0.; 6], Shape::new([2, 3]).unwrap()).unwrap(),
            View::new(&[0.; 6], Shape::new([2, 3]).unwrap()).unwrap(),
            1,
            1.
        )
        .unwrap(),
        [-1, -1]
    );
    assert_eq!(
        fit_plane_translation(
            View::new(&[0., 1., 2., 3.], Shape::new([1, 4]).unwrap()).unwrap(),
            View::new(&[1., 2., 3., 5.], Shape::new([1, 4]).unwrap()).unwrap(),
            1,
            1.
        )
        .unwrap(),
        [1, 0]
    );
    assert!(fit_plane_translation(
        View::new(&[0.; 4], Shape::new([1, 4]).unwrap()).unwrap(),
        View::new(&[0.; 4], Shape::new([1, 4]).unwrap()).unwrap(),
        1,
        0.
    )
    .is_err());
    let pairs = [
        ([0., 0.], [1., 2.]),
        ([1., 0.], [2., 2.]),
        ([0., 1.], [1., 3.]),
        ([1., 1.], [2., 3.]),
        ([2., 2.], [5., 7.]),
    ]
    .map(|(a, b)| (Point2::from(a), Point2::from(b)));
    let fit = register_plane_ransac(&pairs, &[[0, 1, 2], [0, 1, 4]], 0.01, 0.75)
        .unwrap()
        .unwrap();
    assert_eq!(fit.count, 4);
    assert_eq!(fit.transform.into_rows(), [[1., 0., 1.], [0., 1., 2.]]);
    assert!(register_plane_ransac(&pairs, &[[0, 3, 4]], 0.1, 0.6)
        .unwrap()
        .is_none());
}

#[test]
fn assignment_matches_exhaustive_search() {
    fn exhaustive(a: &[Point3<f64>], b: &mut [Point3<f64>]) -> f64 {
        if a.is_empty() {
            return 0.;
        }
        let mut best = f64::INFINITY;
        for i in 0..a.len() {
            b.swap(0, i);
            let d = a[0]
                .xyz()
                .into_iter()
                .zip(b[0].xyz())
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt();
            best = best.min(d + exhaustive(&a[1..], &mut b[1..]));
            b.swap(0, i);
        }
        best
    }
    for n in 1..=7 {
        let a: Vec<_> = (0..n)
            .map(|i| [(i * i % 3) as f64, (i % 2) as f64, (i * 7 % 5) as f64])
            .map(Point3::from)
            .collect();
        let mut b: Vec<_> = (0..n)
            .map(|i| [(i % 4) as f64, 0., (i % 3) as f64])
            .map(Point3::from)
            .collect();
        let expected = exhaustive(&a, &mut b) / n as f64;
        assert!((matching_distance(&a, &b).unwrap() - expected).abs() < 1e-10);
    }
}

#[test]
fn unequal_greedy_ties_and_replay_order() {
    // Separate indices and a stable distance-only sort give row-major ties.
    for (n, m) in [(2, 3), (13, 7), (9, 14), (1, 19), (31, 32)] {
        let points = |len, k| {
            (0..len)
                .map(|i| [((i * k) % 7) as f64, (i % 3) as f64, 0.])
                .map(Point3::from)
                .collect::<Vec<_>>()
        };
        let (a, b) = (points(n, 3), points(m, 2));
        let mut edges = Vec::new();
        for (i, p) in a.iter().enumerate() {
            for (j, q) in b.iter().enumerate() {
                edges.push((((p.x - q.x).powi(2) + (p.y - q.y).powi(2)).sqrt(), i, j));
            }
        }
        edges.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut left = vec![1. / n as f64; n];
        let mut right = vec![1. / m as f64; m];
        let mut expected = 0.;
        for (distance, i, j) in edges {
            let flow = left[i].min(right[j]);
            left[i] -= flow;
            right[j] -= flow;
            expected += distance * flow;
        }
        assert_eq!(
            matching_distance(&a, &b).unwrap().to_bits(),
            expected.to_bits()
        );
    }
    assert!(matching_distance(
        &[Point3::from([f64::MAX; 3])],
        &[Point3::from([-f64::MAX; 3]); 2]
    )
    .is_err());
}
