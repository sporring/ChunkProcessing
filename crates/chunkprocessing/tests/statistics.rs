use chunkprocessing::{statistics::Moments3, ImageError};

#[test]
fn three_component_state_is_ordered_and_checked() {
    let mut m = Moments3::default();
    let mut out = [77.; 9];
    m.update(chunkprocessing::Vector3([&[]; 3])).unwrap();
    assert!(m.covariance_into(&mut out).is_err());
    assert_eq!(out, [77.; 9]);
    m.update(chunkprocessing::Vector3([&[0.]; 3])).unwrap();
    m.update(chunkprocessing::Vector3([&[2.], &[4.], &[-2.]]))
        .unwrap();
    m.covariance_into(&mut out).unwrap();
    assert_eq!(out, [1., 2., -1., 2., 4., -2., -1., -2., 1.]);
    let a = [1.125, 7.3, 1e-6, -100., 1.];
    let b = [-0.1, 20., -3., 18., 0.];
    let mut one = Moments3::default();
    one.update(chunkprocessing::Vector3([&a, &b, &a])).unwrap();
    for cut in 0..=a.len() {
        let mut partial = Moments3::default();
        partial
            .update(chunkprocessing::Vector3([&a[..cut], &b[..cut], &a[..cut]]))
            .unwrap();
        partial
            .update(chunkprocessing::Vector3([&a[cut..], &b[cut..], &a[cut..]]))
            .unwrap();
        assert_eq!(partial, one);
    }
    one.count = u64::MAX;
    let before = one;
    assert_eq!(
        one.update(chunkprocessing::Vector3([&a, &b, &a])),
        Err(ImageError::Overflow)
    );
    assert_eq!(one, before);
    assert_eq!(
        one.update(chunkprocessing::Vector3([&a, &b, &a[..4]])),
        Err(ImageError::Buffer)
    );
    assert_eq!(one, before);
}
