use chunkprocessing::{
    linear_algebra::{pca_into, Pca, Transform},
    ImageError, Matrix3, Point3, SymmetricMatrix3, Vector3,
};

#[test]
fn row_order_and_affine_translation() {
    let m = Matrix3([[0., -2., 0.], [1., 0., 0.], [0., 0., 3.]]);
    let mut p = Point3 {
        x: 2.,
        y: 1.,
        z: -1.,
    };
    p.transform_in_place(m);
    assert_eq!(p.xyz(), [-2., 2., -3.]);
    p.transform_in_place(m.with_translation([1., 2., 3.]));
    assert_eq!(p.xyz(), [-3., 0., -6.]);
    assert_eq!((m.trace(), m.determinant()), (3., 6.));
    let v = Vector3([[2f32], [1.], [-1.]]);
    let mut out = Vector3([[0.]; 3]);
    v.as_slices()
        .project_into(
            Matrix3(m.0.map(|row| row.map(|x| x as f32))),
            out.as_mut_slices(),
        )
        .unwrap();
    assert_eq!(out.0, [[-2.], [2.], [-3.]]);
}

#[test]
fn scalar_and_field_measurements() {
    let s = SymmetricMatrix3::from_array([2., 0., 0., 4., 0., -1.]);
    let (values, directions) = s.eigen().unwrap();
    assert_eq!(values, [4., 2., -1.]);
    assert_eq!(directions.0[0][1].abs(), 1.);
    let fields = SymmetricMatrix3::from_array(s.into_array().map(|x| [x, 0.]));
    let m = fields.as_slices();
    let mut out = [99.; 3];
    m.trace_into(&mut out[..2]).unwrap();
    assert_eq!(out, [5., 0., 99.]);
    Matrix3::from(m).determinant_into(&mut out[..2]).unwrap();
    assert_eq!(out, [-8., 0., 99.]);
    let bad = SymmetricMatrix3 {
        xy: &m.xy[..1],
        ..m
    };
    assert_eq!(bad.trace_into(&mut out[..2]), Err(ImageError::Buffer));
    assert_eq!(
        Matrix3::from(m).trace_into(&mut out),
        Err(ImageError::Buffer)
    );
    assert_eq!(bad.determinant_into(&mut out[..2]), Err(ImageError::Buffer));
    assert_eq!(out, [-8., 0., 99.]);
}

#[test]
fn population_pca_in_one_call() {
    let mut v = [0.; 2];
    let mut q = [0.; 4];
    pca_into(&[&[0f32, 2.], &[4., 4.]], (&mut v, &mut q)).unwrap();
    assert_eq!(v, [1., 0.]);
    assert_eq!(q[0].abs(), 1.);
    let mut running = Pca::new(2).unwrap();
    for x in [0., 2.] {
        running.update(&[&[x], &[4.]]).unwrap();
    }
    let mut v2 = [0.; 2];
    let mut q2 = [0.; 4];
    running.solve_into((&mut v2, &mut q2)).unwrap();
    assert_eq!((v, q), (v2, q2));
    for input in [&[&[0.][..], &[]][..], &[&[], &[]], &[&[0.]]] {
        assert!(pca_into(input, (&mut v, &mut q)).is_err());
    }
    assert!(pca_into(&[&[1.], &[2.]], (&mut v, &mut q[..3])).is_err());
    assert_eq!((v, q), (v2, q2));
}
