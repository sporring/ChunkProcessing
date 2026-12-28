use chunkprocessing::structure_tensor::*;

#[test]
fn signed_diagonal_rank_one_and_tiny_rotated_matrix() {
    // Third matrix has a 2x2 block with eigenvectors (1,+/-1,0) and
    // values +3s and -s. The Z value is -2s.
    let s = 1e-20f32;
    let a = [
        [-4., 1., s, 0.],
        [0., 2., 2. * s, f32::INFINITY],
        [0., 3., 0., 0.],
        [2., 4., s, 0.],
        [0., 6., 0., 0.],
        [1., 9., -2. * s, 0.],
    ];
    let src = a.each_ref().map(|x| &x[..]);
    let mut dst = [[0f32; 4]; 12];
    symmetric_eigensystem3_into(
        SymmetricMatrix3::from_upper_triangle(src),
        dst.each_mut().map(|x| &mut x[..]),
    )
    .unwrap();
    assert_eq!(
        dst.map(|p| p[0]),
        [2., 1., -4., 0., 1., 0., 0., 0., 1., 1., 0., 0.]
    );
    let v = dst.map(|p| p[1]);
    assert_eq!(v[0], 14.);
    assert!(v[1].abs() < 1e-6 && v[2].abs() < 1e-6);
    // Compare the projector onto the repeated zero eigenspace.
    let axis = [1., 2., 3.];
    for i in 0..3 {
        for j in 0..3 {
            let p = v[6 + i] * v[6 + j] + v[9 + i] * v[9 + j];
            let expected = (i == j) as u8 as f32 - axis[i] * axis[j] / 14.;
            assert!((p - expected).abs() < 2e-6);
        }
    }
    let v = dst.map(|p| p[2]);
    for (x, y) in v[..3].iter().zip([3., -1., -2.]) {
        assert!((x / s - y).abs() < 1e-6);
    }
    let k = std::f32::consts::FRAC_1_SQRT_2;
    assert_eq!(&v[3..], &[k, k, 0., k, -k, 0., 0., 0., 1.]);
    assert!(dst.iter().all(|p| p[3].is_nan()));
    let mut parts = [[0f32; 4]; 3];
    for start in [0, 1] {
        let end = if start == 0 { 1 } else { 4 };
        symmetric_eigenvalues3_into(
            SymmetricMatrix3::from_upper_triangle(src.map(|x| &x[start..end])),
            parts.each_mut().map(|x| &mut x[start..end]),
        )
        .unwrap();
    }
    for k in 0..3 {
        assert_eq!(parts[k].map(f32::to_bits), dst[k].map(f32::to_bits));
    }
}

#[test]
fn reject_length_or_index_before_writing() {
    let a = [1., 2., 3.];
    let mut src = [&a[..]; 6];
    let mut out = [[17.; 3]; 3];
    src[4] = &a[1..];
    assert!(symmetric_eigenvalues3_into(
        SymmetricMatrix3::from_upper_triangle(src),
        out.each_mut().map(|x| &mut x[..])
    )
    .is_err());
    assert!(symmetric_eigenvector3_into(
        SymmetricMatrix3::from_upper_triangle([&a[..]; 6]),
        3,
        out.each_mut().map(|x| &mut x[..])
    )
    .is_err());
    assert_eq!(out, [[17.; 3]; 3]);
}
