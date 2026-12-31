use chunkprocessing::{BinaryView, Curve, Line, Point2, Point3, Shape, SurfaceMesh, Triangle};

#[test]
fn lengths_scale_displacements_and_preserve_disconnected_parts() {
    let a = Point2 { x: 100., y: 100. };
    let b = Point2 { x: 103., y: 102. };
    let line = Line { a, b };
    assert_eq!(line.length([1., 2.]).unwrap(), 5.);
    let other = Line {
        a: Point2 { x: -2., y: 4. },
        b: Point2 { x: 4., y: 4. },
    };
    let curve = Curve {
        segments: vec![line, other, Line { a: b, b }],
    };
    assert_eq!(curve.length([1., 2.]).unwrap(), 11.);
    let a = Point3 {
        x: 2.,
        y: 1.,
        z: 3.,
    };
    let b = Point3 {
        x: 3.,
        y: 3.,
        z: 5.,
    };
    let curve = Curve {
        segments: vec![Line { a, b }, Line { a: b, b: a }],
    };
    let spacing = [2., 1.5, 3.];
    assert_eq!(curve.segments[0].length(spacing).unwrap(), 7.);
    assert_eq!(curve.length(spacing).unwrap(), 14.);
    use chunkprocessing::geometry::Length;
    assert_eq!(curve.segments[..1].length(spacing).unwrap(), 7.);
    assert_eq!(curve.segments[1..].length(spacing).unwrap(), 7.);
    assert_eq!(curve.segments[..0].length(spacing).unwrap(), 0.);
    let huge = Line {
        a: Point2 { x: 0., y: 0. },
        b: Point2 { x: 3e200, y: 4e200 },
    };
    assert!((huge.length([1.; 2]).unwrap() / 5e200 - 1.).abs() < 1e-12);
}

#[test]
fn mesh_and_faces_agree_with_scaled_right_triangles() {
    let a = Point3 {
        x: 4.,
        y: 5.,
        z: 6.,
    };
    let b = Point3 { x: 5., ..a };
    let c = Point3 { y: 6., ..a };
    let face = Triangle { a, b, c };
    let spacing = [2., 3., 5.];
    let mesh = SurfaceMesh {
        triangles: vec![face, Triangle { a, b: c, c: b }, Triangle { a, b: a, c }],
    };
    assert_eq!(face.surface_area(spacing).unwrap(), 3.);
    assert_eq!(mesh.surface_area(spacing).unwrap(), 6.);
    assert_eq!(mesh.triangles.len(), 3);
    use chunkprocessing::geometry::SurfaceArea;
    assert_eq!(mesh.triangles[..2].surface_area(spacing).unwrap(), 6.);
}

#[test]
fn binary_volume_uses_all_nonzero_samples_and_no_padding() {
    let mut bytes = [0u8; 130];
    bytes[0] = 255;
    bytes[64] = 2;
    bytes[129] = 1;
    let shape = Shape::new([2, 1, 65]).unwrap();
    let a = BinaryView::bytes(&bytes, shape).unwrap();
    let b = BinaryView::packed(&[1, 1, 0, 1], shape).unwrap();
    for mask in [a, b] {
        assert_eq!(mask.volume([2., 3., 5.]).unwrap(), 90.);
        assert_eq!(mask.volume([0.5, 0.25, 1.]).unwrap(), 0.375);
        assert_eq!(mask.count(), 3);
        assert!(mask.volume([f64::MAX; 3]).is_err());
        assert!((mask.volume([1e-310, 1e308, 1e308]).unwrap() / 3e306 - 1.).abs() < 1e-12);
        assert!((mask.volume([1e250, 1e100, 1e-300]).unwrap() / 3e50 - 1.).abs() < 1e-12);
    }
    let empty = BinaryView::bytes(&[0; 130], shape).unwrap();
    assert_eq!(empty.volume([f64::MAX; 3]).unwrap(), 0.);
}

#[test]
fn invalid_spacing_even_for_empty_results_and_bad_coordinates() {
    let mesh = SurfaceMesh::default();
    let curve = Curve::<Point2<f64>>::default();
    let mask = BinaryView::bytes(&[0], Shape::new([1; 3]).unwrap()).unwrap();
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(curve.length([bad, 1.]).is_err());
        assert!(mesh.surface_area([1., bad, 1.]).is_err());
        assert!(mask.volume([1., 1., bad]).is_err());
    }
    let p = Point3 {
        x: f64::NAN,
        y: 0.,
        z: 0.,
    };
    assert!(Line { a: p, b: p }.length([1.; 3]).is_err());
    assert!(Triangle { a: p, b: p, c: p }.surface_area([1.; 3]).is_err());
}
