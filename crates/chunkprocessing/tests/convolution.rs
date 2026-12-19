use chunkprocessing::{convolve_f32_plane_into, ConvolutionError};
use serde_json::{from_str, from_value, Value};

#[test]
fn float_windows_match_the_reference() {
    let cases: Vec<Value> =
        from_str(include_str!("../../../tests/fixtures/convolution-3d.json")).unwrap();
    for case in cases {
        if case["dtype"] != "float32" && case["id"] != "orientation" {
            continue;
        }
        let shape: [usize; 3] = from_value(case["shape_zyx"].clone()).unwrap();
        let k: [usize; 3] = from_value(case["kernel_shape_zyx"].clone()).unwrap();
        let src: Vec<f32> = from_value(case["input"].clone()).unwrap();
        let expected: Vec<f32> = from_value(case["expected"].clone()).unwrap();
        let weights: Vec<f32> = from_value(case["weights"].clone()).unwrap();
        let size = shape[1] * shape[2];
        let planes: Vec<_> = src.chunks_exact(size).map(<[f32]>::to_vec).collect();
        for z in 0..shape[0] {
            let start = z.saturating_sub(k[0] / 2);
            let stop = (z + 1 + k[0] / 2).min(shape[0]);
            let window: Vec<_> = planes[start..stop].iter().map(Vec::as_slice).collect();
            let mut out = vec![-99.; size + 2];
            convolve_f32_plane_into(shape, z, &window, k, &weights, &mut out[1..=size]).unwrap();
            assert_eq!(out[1..=size], expected[z * size..(z + 1) * size]);
            assert_eq!((out[0], out[size + 1]), (-99., -99.));
        }
    }
}

#[test]
fn singleton_clips_a_kernel_wider_than_the_image() {
    let mut dst = [0.];
    let mut taps = [1.; 125];
    taps[62] = 3.;
    convolve_f32_plane_into([1; 3], 0, &[&[4.]], [5; 3], &taps, &mut dst).unwrap();
    assert_eq!(dst, [12.]);
}

#[test]
fn invalid_requests_leave_destination_untouched() {
    let p: &[f32] = &[1., 2.];
    let mut dst = [99.; 2];
    let mut check = |shape, z, views: &[&[f32]], k, weights: &[f32], error| {
        assert_eq!(
            convolve_f32_plane_into(shape, z, views, k, weights, &mut dst),
            Err(error)
        );
        assert_eq!(dst, [99.; 2]);
    };
    use ConvolutionError::*;
    let shape = [3, 1, 2];
    check(shape, 1, &[p, p], [3, 1, 1], &[1.; 3], Window);
    check(shape, 0, &[&p[..1]], [1; 3], &[1.], Window);
    check(shape, 0, &[p], [2, 1, 1], &[1.; 2], Kernel);
    check(shape, 0, &[p], [3; 3], &[1.], Kernel);
    check(shape, 0, &[p], [1; 3], &[f32::NAN], Kernel);
    check(shape, 3, &[p], [1; 3], &[1.], Shape);
    check([1, usize::MAX, 2], 0, &[p], [1; 3], &[1.], Shape);
    check(shape, 0, &[p], [usize::MAX, 3, 1], &[], Kernel);
}
