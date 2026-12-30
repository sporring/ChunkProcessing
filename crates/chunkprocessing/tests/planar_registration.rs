use chunkprocessing::{
    linear_algebra::Transform,
    registration::*,
    resampling::{affine_plane_into, Interpolation},
    Affine2,
    ImageError::*,
    Matrix2, Point2, Shape, SymmetricMatrix2, View, ViewMut,
};

#[path = "../../../tests/support/allocations.rs"]
mod allocations;

#[test]
fn planar_fit_maps_fixed_pixels_into_the_moving_plane() {
    let a = [[0., 0.], [2., 0.], [0., 3.], [4., 5.]].map(Point2::from);
    let b = [[1., 3.], [5., 5.], [1., 0.], [3., 0.]].map(Point2::from);
    let fit = register_plane(&a, &b, Options::default()).unwrap();
    assert_eq!(fit.forward.into_rows(), [[1., 0., 1.], [0., 1., 0.]]);
    assert!(fit.converged && fit.iterations == 14);
    assert_eq!(fit.distance, 0.);
    for p in a {
        assert_eq!(fit.inverse.transform(fit.forward.transform(p)), p);
    }
    let source = [9u8, 1, 2, 3, 9, 4, 5, 6];
    let src = View::new(&source, Shape::new([2, 4]).unwrap()).unwrap();
    let mut dst = [99; 7];
    let shape = Shape::new([2, 3]).unwrap();
    let before = allocations::count();
    affine_plane_into(
        src,
        fit.forward,
        Interpolation::Nearest,
        ViewMut::new(&mut dst, shape).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [1, 2, 3, 4, 5, 6, 99]);
    affine_plane_into(
        src,
        [[1., 0., 1.5], [0., 1., 0.]],
        Interpolation::Linear,
        ViewMut::new(&mut dst, shape).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [2, 2, 0, 4, 6, 0, 99]);
    assert_eq!(before, allocations::count());
    for rows in [
        [[1., 2., 0.], [2., 4., 0.]],
        [[1., 0., f64::NAN], [0., 1., 0.]],
    ] {
        assert!(Affine2::from_rows(rows).inverse().is_err());
        assert_eq!(
            affine_plane_into(
                src,
                rows,
                Interpolation::Linear,
                ViewMut::new(&mut dst, shape).unwrap()
            ),
            Err(Kernel)
        );
        assert_eq!(dst, [2, 2, 0, 4, 6, 0, 99]);
    }
}

#[test]
fn planar_distances_and_non_translation_fit() {
    let p = [[0., 0.], [3., 2.]].map(Point2::from);
    let mut d = [9.; 4];
    distance_plane_into(&p, [1., 2.], &mut d).unwrap();
    assert_eq!(d, [0., 5., 5., 0.]);
    assert_eq!(distance_plane_into(&p, [1., 0.], &mut d), Err(Kernel));
    assert_eq!(distance_plane_into(&p, [1.; 2], &mut d[..3]), Err(Buffer));
    assert_eq!(d, [0., 5., 5., 0.]);
    assert_eq!(matching_plane_distance(&[], &[]), Ok(0.));
    assert_eq!(matching_plane_distance(&p, &[]), Ok(f64::INFINITY));
    assert!((matching_plane_distance(&p[..1], &p).unwrap() - 13f64.sqrt() / 2.).abs() < 1e-14);
    let a = [[-2., -1.], [2., -1.], [0., 2.]].map(Point2::from);
    let b = [[-2.5, -1.], [2.5, -1.], [0., 2.]].map(Point2::from);
    let fit = register_plane(
        &a,
        &b,
        Options {
            linear_step: 0.25,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(fit.forward.into_rows(), [[1.25, 0., 0.], [0., 1., 0.]]);
    assert_eq!(fit.distance, 0.);
    assert!(matches!(
        register_plane(&[], &p, Options::default()),
        Err(Extent)
    ));
    assert!(matches!(
        register_plane(
            &p,
            &p,
            Options {
                shrink: 1.,
                ..Options::default()
            }
        ),
        Err(Kernel)
    ));
    let bad = [Point2 { x: f64::NAN, y: 0. }];
    assert_eq!(matching_plane_distance(&bad, &p), Err(Kernel));
    assert!(matches!(
        register_plane(&bad, &p, Options::default()),
        Err(Kernel)
    ));
}

#[test]
fn planar_linear_and_affine_maps() {
    let m = Matrix2([[0., -2.], [3., 0.]]);
    assert_eq!((m.determinant(), m.trace()), (6., 0.));
    let p = Point2 { x: 2., y: 1. };
    let mut points = [p; 2];
    points.transform_in_place(m);
    assert_eq!(points[0].xy(), [-2., 6.]);
    assert_eq!(m.transform(p), points[0]);
    let map = m.with_translation([5., -4.]);
    assert_eq!(map.linear, m);
    assert_eq!(map.translation, [5., -4.]);
    assert_eq!(Affine2::from_rows(map.into_rows()), map);
    assert_eq!(map.transform(p).xy(), [3., 2.]);
    let q = map.inverse().unwrap().transform(map.transform(p));
    assert!((q.x - p.x).abs() < 1e-14 && (q.y - p.y).abs() < 1e-14);
    let h = SymmetricMatrix2::from_array([2., 1., 3.]);
    assert_eq!(h.into_array(), [2., 1., 3.]);
    assert_eq!(Matrix2::from(h), Matrix2([[2., 1.], [1., 3.]]));
    assert_eq!((h.determinant(), h.trace()), (5., 5.));
    points.transform_in_place(h);
    assert_eq!(points[1].xy(), [2., 16.]);
    assert_eq!(h.transform(m.transform(p)), points[1]);
}

#[test]
fn planar_fields_validate_lengths_and_keep_components_separate() {
    let mut h = SymmetricMatrix2::from_array([[2f32, 4.], [1., 0.], [2., 3.]]);
    h.as_mut_slices().yy[1] = 5.;
    let s = h.as_slices();
    let mut d = [77.; 2];
    let mut eigen = [[0f32; 2]; 6];
    let mut chosen = [[0f32; 2]; 2];
    let mut values = [[0f32; 2]; 2];
    let before = allocations::count();
    s.trace_into(&mut d).unwrap();
    assert_eq!(d, [4., 9.]);
    s.determinant_into(&mut d).unwrap();
    assert_eq!(d, [3., 20.]);
    let bad = Matrix2([[s.xx, &s.xy[..1]], [s.xy, s.yy]]);
    assert_eq!(bad.trace_into(&mut d), Err(Buffer));
    assert_eq!(bad.determinant_into(&mut d), Err(Buffer));
    assert_eq!(d, [3., 20.]);
    s.eigen_into(eigen.each_mut().map(|x| &mut x[..])).unwrap();
    s.eigenvalues_into(values.each_mut().map(|x| &mut x[..]))
        .unwrap();
    assert_eq!(values, [[3., 5.], [1., 4.]]);
    assert_eq!(&eigen[..2], &values);
    for j in 0..2 {
        s.eigenvector_into(j, chosen.each_mut().map(|x| &mut x[..]))
            .unwrap();
        assert_eq!(&eigen[2 + 2 * j..4 + 2 * j], &chosen);
        let [x, y] = chosen.map(|v| v[0]);
        assert!((x * x + y * y - 1.).abs() < 2e-6);
        assert!(x > 0. && ((2. - values[j][0]) * x + y).abs() < 2e-6);
    }
    assert_eq!(
        s.eigenvector_into(2, chosen.each_mut().map(|x| &mut x[..])),
        Err(Bounds)
    );
    let mut guard = [99.; 2];
    assert_eq!(s.eigenvalues_into([&mut guard, &mut [0.]]), Err(Buffer));
    assert_eq!(guard, [99.; 2]);
    assert_eq!(before, allocations::count());
}

#[test]
fn planar_eigenpairs_and_nonfinite_policy() {
    for k in [1e-250, 1., 1e250] {
        let ([hi, lo], m) = SymmetricMatrix2::from_array([3. * k, 4. * k, -3. * k])
            .eigen()
            .unwrap();
        assert!((hi / k - 5.).abs() < 1e-12 && (lo / k + 5.).abs() < 1e-12);
        for ([x, y], v) in m.0.into_iter().zip([hi / k, lo / k]) {
            assert!((3. * x + 4. * y - v * x).hypot(4. * x - 3. * y - v * y) < 1e-12);
            assert!((x * x + y * y - 1.).abs() < 1e-12);
        }
        assert!((m[0][0] * m[1][0] + m[0][1] * m[1][1]).abs() < 1e-12);
    }
    assert_eq!(
        SymmetricMatrix2::from_array([1., 0., 1.])
            .eigen()
            .unwrap()
            .1,
        Matrix2([[1., 0.], [0., 1.]])
    );
    assert_eq!(
        SymmetricMatrix2::from_array([1., f64::INFINITY, 1.]).eigen(),
        Err(Kernel)
    );
    let mut d = [[7.; 2]; 6];
    SymmetricMatrix2::from_array([[1., 1.], [0., f32::NAN], [2., 1.]])
        .as_slices()
        .eigen_into(d.each_mut().map(|x| &mut x[..]))
        .unwrap();
    assert!(d.iter().all(|v| v[0].is_finite() && v[1].is_nan()));
}

#[test]
fn scaled_planar_inverse_and_workspace() {
    for s in [1e-200, 1e200] {
        let map = Matrix2([[2. * s, s], [s, -s]]).with_translation([s, 2. * s]);
        let p = Point2::from([3., -4.]);
        let q = map.inverse().unwrap().transform(map.transform(p));
        assert!((p.x - q.x).hypot(p.y - q.y) < 1e-12);
    }
    let a = [Point2::from([1., 2.]); 3];
    let b = [Point2::from([3., 4.]); 4];
    let before = allocations::bytes();
    let result = register_plane(&a, &b, Options::default()).unwrap();
    let bytes = allocations::bytes() - before;
    assert_eq!(result.forward.translation, [2., 2.]);
    assert_eq!(
        bytes,
        3 * size_of::<Point2<f64>>() + 3 * 4 * size_of::<(f64, usize)>() + 7 * size_of::<f64>()
    );
}
