use chunkprocessing::{resampling::Mapping, Affine2, Affine3, ImageError, Point2, Point3, Vector3};
use std::f64::consts::{FRAC_PI_2, PI};

#[path = "../../../tests/support/allocations.rs"]
mod allocations;

#[test]
fn composed_map_samples_the_image_once() -> Result<(), ImageError> {
    use chunkprocessing::{
        resampling::{resample_into, Exterior, Interpolation, Options},
        Shape, View, ViewMut,
    };
    let shape = Shape::new([1, 2, 3])?;
    let src = View::new(&[1u8, 2, 3, 4, 5, 6], shape)?;
    let mut dst = [0; 6];
    let before = allocations::count();
    let flip = Affine3::mirror([1., 0., 0.])?.then(Affine3::translate([2., 0., 0.]));
    let options = Options {
        interpolation: Interpolation::Nearest,
        exterior: Exterior::Constant,
        fill: 0.,
    };
    resample_into(src, flip.into(), options, ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(dst, [3, 2, 1, 6, 5, 4]);
    assert_eq!(allocations::count(), before);
    Ok(())
}

#[test]
fn planar_constructors_and_composition() -> Result<(), ImageError> {
    let before = allocations::count();
    let p = Point2::from([4., 2.]);
    assert_eq!(Affine2::translate([3., -4.]).transform(p).xy(), [7., -2.]);
    assert_eq!(Affine2::scale([2., -3.]).transform(p).xy(), [8., -6.]);
    assert!(Affine2::scale([0., 1.]).inverse().is_err());
    let mirror = Affine2::mirror([1., 0.])?.then(Affine2::translate([2., 0.]));
    assert_eq!(mirror.transform(p).xy(), [-2., 2.]);
    let shear = Affine2::shear([[0., 2.], [-1., 0.]])?;
    assert_eq!(shear.transform(p).xy(), [8., -2.]);
    let rotation = Affine2::translate([-3., -2.])
        .then(Affine2::rotate(FRAC_PI_2)?)
        .then(Affine2::translate([3., 2.]));
    assert_eq!(rotation.transform(p).xy(), [3., 3.]);
    assert_eq!(Affine2::rotate(-PI)?.transform(p).xy(), [-4., -2.]);
    let Mapping::Affine(rows) = Mapping::from(rotation) else {
        panic!()
    };
    assert_eq!(
        rows,
        [[1., 0., 0., 0.], [0., 0., 1., -1.], [0., -1., 0., 5.]]
    );
    assert_eq!(before, allocations::count());
    Ok(())
}

#[test]
fn spatial_constructors_preserve_axes_and_handedness() -> Result<(), ImageError> {
    let p = Point3::from([1., 2., 3.]);
    assert_eq!(
        Affine3::translate([1., -2., -5.]).transform(p).xyz(),
        [2., 0., -2.]
    );
    assert_eq!(
        Affine3::scale([2., 3., 4.]).transform(p).xyz(),
        [2., 6., 12.]
    );
    let r = Affine3::rotate(Vector3([0., 0., 5.]), FRAC_PI_2)?;
    assert_eq!(r.transform(p).xyz(), [-2., 1., 3.]);
    let offset = Affine3::translate([5., -1., -2.]);
    assert_eq!(r.then(offset).transform(p).xyz(), [3., 0., 1.]);
    assert_eq!(offset.then(r).transform(p).xyz(), [-1., 6., 1.]);
    assert_eq!(
        Affine3::rotate([1., 0., 0.], -FRAC_PI_2)?
            .transform(p)
            .xyz(),
        [1., 3., -2.]
    );
    assert_eq!(
        Affine3::rotate([0., 1., 0.], PI)?.transform(p).xyz(),
        [-1., 2., -3.]
    );
    let mut shear = Affine3::shear([[0., 1., -2.], [3., 0., 1.], [4., -1., 0.]])?;
    shear.translation = [5., 6., 7.];
    assert_eq!(shear.transform(p).xyz(), [2., 14., 12.]);
    let Mapping::Affine(rows) = Mapping::from(shear) else {
        panic!()
    };
    assert_eq!(
        rows,
        [[1., -1., 4., 7.], [1., 1., 3., 6.], [-2., 1., 1., 5.]]
    );
    Ok(())
}

#[test]
fn arbitrary_axes_and_invalid_parameters() -> Result<(), ImageError> {
    let p = Point3::from([1., 0., 0.]);
    for s in [f64::from_bits(1), 1., f64::MAX] {
        let r = Affine3::rotate([s; 3], 2. * PI / 3.)?;
        let m = Affine3::mirror([s, -s, 0.])?;
        for (map, det) in [(r, 1.), (m, -1.)] {
            let q = map.transform(p);
            for (a, b) in q.xyz().into_iter().zip([0., 1., 0.]) {
                assert!((a - b).abs() < 1e-14);
            }
            assert!((map.linear.determinant() - det).abs() < 1e-14);
            for (a, b) in map.inverse()?.transform(q).xyz().into_iter().zip(p.xyz()) {
                assert!((a - b).abs() < 1e-14);
            }
        }
    }
    assert_eq!(Affine2::mirror([0.; 2]), Err(ImageError::Kernel));
    assert_eq!(Affine3::mirror([1., f64::NAN, 0.]), Err(ImageError::Kernel));
    assert_eq!(Affine2::rotate(f64::INFINITY), Err(ImageError::Kernel));
    assert_eq!(Affine3::rotate([0.; 3], 1.), Err(ImageError::Kernel));
    assert_eq!(
        Affine2::shear([[1., 0.], [1., 0.]]),
        Err(ImageError::Kernel)
    );
    assert_eq!(
        Affine2::shear([[0., f64::NAN], [1., 0.]]),
        Err(ImageError::Kernel)
    );
    Ok(())
}
