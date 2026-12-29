use chunkprocessing::Shape;
use chunkprocessing::{
    derivative::hessian_plane_into,
    keypoints::{hessian_response3_into, tensor_response3_into, HessianResponse, TensorResponse},
    linear_algebra::outer_product3_into,
    structure_tensor::{eigen3, symmetric_eigenvalues3_into, StructureTensor},
    ImageError, PlaneWindow, SymmetricMatrix3, ViewMut, Window,
};

#[test]
fn upper_triangle_moves_fields_in_canonical_order() {
    let a = SymmetricMatrix3 {
        zz: 6.,
        xz: 2.,
        xy: 1.,
        yy: 5.,
        xx: 4.,
        yz: 3.,
    };
    assert_eq!(a.into_upper_triangle(), [4., 1., 2., 5., 3., 6.]);
    let b = SymmetricMatrix3::from_upper_triangle([10, 11, 12, 13, 14, 15]);
    assert_eq!(
        [b.xx, b.xy, b.xz, b.yy, b.yz, b.zz],
        [10, 11, 12, 13, 14, 15]
    );
    let (values, rows) = eigen3(a).unwrap();
    // Check Av = lambda v with explicit rows independent of the adapter mapping.
    for (lambda, [x, y, z]) in values.into_iter().zip(rows) {
        let v = [
            4. * x + y + 2. * z,
            x + 5. * y + 3. * z,
            2. * x + 3. * y + 6. * z,
        ];
        for (lhs, rhs) in v.into_iter().zip([x, y, z]) {
            assert!((lhs - lambda * rhs).abs() < 1e-12);
        }
    }
}

#[test]
fn named_destinations_reborrow_independent_storage() {
    let mut t = SymmetricMatrix3 {
        yy: vec![99.; 3],
        zz: vec![99.; 3],
        xy: vec![99.; 3],
        xx: vec![99.; 3],
        yz: vec![99.; 3],
        xz: vec![99.; 3],
    };
    let addresses = t.as_slices().into_upper_triangle().map(<[f32]>::as_ptr);
    let dst = t.as_mut_slices();
    assert_eq!(dst.xx.as_ptr(), addresses[0]);
    outer_product3_into([&[2.; 3], &[-3.; 3], &[5.; 3]], dst).unwrap();
    let src = t.as_slices();
    assert_eq!(src.into_upper_triangle().map(<[f32]>::as_ptr), addresses);
    assert_eq!(
        [src.xx[1], src.xy[1], src.xz[1], src.yy[1], src.yz[1], src.zz[1]],
        [4., -6., 10., 9., -15., 25.]
    );
    let mut values = [[99.; 3]; 3];
    symmetric_eigenvalues3_into(src, values.each_mut().map(|v| &mut v[..])).unwrap();
    assert_eq!(values[0], [38.; 3]);
    assert!(values[1..].iter().flatten().all(|v| v.abs() < 1e-5));
}

#[test]
fn hessian_and_both_scores_use_the_same_named_components() {
    // At the center of this quadratic the upper triangle is (4,1,2,5,3,6).
    let input: [[f32; 9]; 3] = std::array::from_fn(|z| {
        std::array::from_fn(|i| {
            let (x, y, z) = ((i % 3) as f32, (i / 3) as f32, z as f32);
            2. * x * x + x * y + 2. * x * z + 2.5 * y * y + 3. * y * z + 3. * z * z
        })
    });
    let src = PlaneWindow::from_owners(Shape::new([3; 3]).unwrap(), 0, &input).unwrap();
    let mut fields = SymmetricMatrix3::from_upper_triangle([[99.; 9]; 6]);
    hessian_plane_into(src, 1, fields.as_mut_slices()).unwrap();
    let t = fields.as_slices();
    assert_eq!(
        [t.xx[4], t.xy[4], t.xz[4], t.yy[4], t.yz[4], t.zz[4]],
        [4., 1., 2., 5., 3., 6.]
    );
    let mut dst = [99.; 9];
    tensor_response3_into(t, TensorResponse::Harris(1. / 32.), &mut dst).unwrap();
    assert_eq!(dst[4], 70. - 3375. / 32.);
    tensor_response3_into(t, TensorResponse::Forstner, &mut dst).unwrap();
    assert_eq!(dst[4], 70. / 15.);
    hessian_response3_into(t, HessianResponse::Blob, 1., &mut dst).unwrap();
    assert_eq!(dst[4], 70.);
    dst.fill(99.);
    let short = SymmetricMatrix3 {
        yz: &t.yz[..8],
        ..t
    };
    assert_eq!(
        tensor_response3_into(short, TensorResponse::Forstner, &mut dst),
        Err(ImageError::Buffer)
    );
    assert_eq!(
        hessian_response3_into(short, HessianResponse::Blob, 1., &mut dst),
        Err(ImageError::Buffer)
    );
    assert_eq!(dst, [99.; 9]);
}

#[test]
fn structure_tensor_validates_every_origin_before_writes() {
    let plan = StructureTensor::new(None, None).unwrap();
    let input: [f32; 27] = std::array::from_fn(|i| {
        2. * (i % 3) as f32 - 3. * (i / 3 % 3) as f32 + 5. * (i / 9) as f32
    });
    let src = Window::whole(&input, Shape::new([3; 3]).unwrap()).unwrap();
    let mut work = [99.; 27];
    let mut planes = [[77.; 9]; 6];
    for mismatch in 0..=6 {
        let mut i = 0;
        let dst = planes.each_mut().map(|p| {
            let z = if i == mismatch { 0 } else { 1 };
            i += 1;
            ViewMut::new(p, Shape::new([1, 3, 3]).unwrap())
                .unwrap()
                .at([z, 0, 0])
                .unwrap()
        });
        let result =
            plan.apply_windowed(src, &mut work, SymmetricMatrix3::from_upper_triangle(dst));
        if mismatch < 6 {
            assert_eq!(result, Err(ImageError::Layout));
            assert_eq!(planes, [[77.; 9]; 6]);
            assert_eq!(work, [99.; 27]);
        } else {
            result.unwrap();
            assert_eq!(planes.map(|p| p[4]), [4., -6., 10., 9., -15., 25.]);
        }
    }
}

#[test]
fn one_call_structure_tensor_matches_prepared_independent_planes() {
    use chunkprocessing::{structure_tensor_windowed_into, Shape, View};
    let dims = [3; 3];
    let input: [[f32; 9]; 3] = std::array::from_fn(|z| {
        std::array::from_fn(|i| 2. * (i % 3) as f32 - 3. * (i / 3) as f32 + 5. * z as f32)
    });
    let views = std::array::from_fn::<_, 3, _>(|z| {
        View::new(&input[z], Shape::new([1, 3, 3]).unwrap())
            .unwrap()
            .at([z as u64, 0, 0])
            .unwrap()
    });
    let src = Window::slabs(Shape::new(dims).unwrap(), 0, &views).unwrap();
    let mut field = [[77.; 10]; 6];
    let mut other = [[77.; 10]; 6];
    fn outputs(field: &mut [[f32; 10]; 6]) -> SymmetricMatrix3<ViewMut<'_, f32, 3>> {
        SymmetricMatrix3::from_upper_triangle(field.each_mut().map(|p| {
            ViewMut::new(p, Shape::new([1, 3, 3]).unwrap())
                .unwrap()
                .at([1, 0, 0])
                .unwrap()
        }))
    }
    let missing = Window::slabs(src.shape(), 0, &views[1..]).unwrap();
    assert_eq!(
        structure_tensor_windowed_into(missing, None, None, outputs(&mut field)),
        Err(ImageError::Coverage)
    );
    assert_eq!(field, [[77.; 10]; 6]);
    for (sigma, rho) in [
        (None, None),
        (Some((1., 1)), None),
        (None, Some((0.7, 1))),
        (Some((1., 1)), Some((0.7, 1))),
    ] {
        let filter = chunkprocessing::StructureTensor::new(sigma, rho).unwrap();
        let n = filter
            .workspace_len(src.shape(), outputs(&mut field).xx.region())
            .unwrap();
        let mut work = vec![0.; n];
        structure_tensor_windowed_into(src, sigma, rho, outputs(&mut field)).unwrap();
        filter
            .apply_windowed(src, &mut work, outputs(&mut other))
            .unwrap();
        assert_eq!(field, other);
        assert!(field.iter().all(|p| p[9] == 77.));
        if sigma.is_none() && rho.is_none() {
            assert_eq!(field.map(|p| p[4]), [4., -6., 10., 9., -15., 25.]);
        }
    }
}
