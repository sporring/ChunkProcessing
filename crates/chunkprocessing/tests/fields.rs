#[path = "../../../tests/support/stretch.rs"]
mod stretching;
use chunkprocessing::Vector3;
use chunkprocessing::{ImageError, Shape, View, ViewMut};
use stretching::stretch;
#[path = "../../../tests/support/allocations.rs"]
mod allocations;

macro_rules! check_cross {
    ($name:ident,$t:ty,$e:expr) => {
        #[test]
        fn $name() {
            let e: $t = $e;
            let big = <$t>::MAX;
            let small = <$t>::MIN_POSITIVE;
            // Each column holds a separate input vector. Include cancellations
            // where one FMA would retain a residual of -e*e.
            let a: [[$t; 11]; 3] = [
                [1., 0., 0., 1., 0., 1.+e, big, small, <$t>::NAN, <$t>::INFINITY, 2.],
                [0., 1., 0., 2., 0., 1., 0., 0., 0., 0., 3.],
                [0., 0., 1., 3., 0., 0., 0., 0., 1., 0., 5.],
            ];
            let b: [[$t; 11]; 3] = [
                [0., 0., 1., -2., 2., 1., 0., 0., 1., 0., 7.],
                [1., 0., 0., -4., 1., 1.-e, 2., 0.5, 1., 1., 11.],
                [0., 1., 0., -6., 0., 0., 0., 0., 1., 0., 13.],
            ];
            let a = a.map(|v| v.to_vec());
            let b = b.map(|v| v.to_vec());
            let av = a.each_ref().map(Vec::as_slice);
            let bv = b.each_ref().map(Vec::as_slice);
            let mut out = [();3].map(|_| vec![99. as $t;13]);
            let mut rev = [[0. as $t;11];3];
            let before = allocations::count();
            Vector3(av).cross_fields_into(Vector3(bv), Vector3(out.each_mut().map(|d| &mut d[1..12]))).unwrap();
            Vector3(bv).cross_fields_into(Vector3(av), Vector3(rev.each_mut().map(|d| &mut d[..]))).unwrap();
            assert_eq!(before, allocations::count());
            let at = |i:usize| out.each_ref().map(|v|v[i+1]);
            assert_eq!(at(0),[0.,0.,1.]);
            assert_eq!(at(1),[1.,0.,0.]);
            assert_eq!(at(2),[0.,1.,0.]);
            for i in 3..6 { assert_eq!(at(i),[0.;3]); }
            assert_eq!(at(5)[2].to_bits(),0);
            assert_eq!(at(6)[2],<$t>::INFINITY);
            assert_eq!(at(7)[2],small/2.);
            assert!(at(8)[1].is_nan() && at(8)[2].is_nan());
            assert!(at(9)[1].is_nan());
            assert_eq!(at(9)[2],<$t>::INFINITY);
            assert_eq!(at(10),[-16.,9.,1.]);
            for j in 0..3 {
                assert_eq!((out[j][0],out[j][12]),(99.,99.));
                for i in 0..11 {
                    let x = at(i)[j];
                    assert!(x == -rev[j][i] || (x.is_nan() && rev[j][i].is_nan()));
                }
            }
            Vector3(av).cross_fields_into(Vector3(av), Vector3(rev.each_mut().map(|d| &mut d[..]))).unwrap();
            assert!(rev.iter().all(|d|d[..8].iter().all(|&x|x==0.)));
            Vector3::<&[$t]>([&[];3]).cross_fields_into(Vector3([&[];3]), Vector3([&mut [],&mut [],&mut []])).unwrap();
            for short in 0..9 {
                let mut dst = [[23. as $t;11];3];
                let mut all = [av,bv];
                let mut slices = dst.each_mut().map(|v|&mut v[..]);
                if short<6 {
                    let v = &mut all[short/3][short%3];
                    *v=&v[..10];
                } else {
                    for (i,d) in slices.iter_mut().enumerate() {
                        if short == 6+i { *d = &mut std::mem::take(d)[..10]; }
                    }
                }
                assert_eq!(Vector3(all[0]).cross_fields_into(Vector3(all[1]), Vector3(slices)), Err(ImageError::Buffer));
                assert_eq!(dst, [[23.;11];3]);
            }
        }
    };
}
check_cross!(cross_f32, f32, 2f32.powi(-13));
check_cross!(cross_f64, f64, 2f64.powi(-27));

#[test]
fn quantization_and_precision_counterexamples() {
    macro_rules! compare {
        ($src:expr,$end:expr,$direct:expr,$staged:expr) => {{
            let src = [$src];
            let mut mid = src;
            let mut direct = [$staged];
            let mut staged = [$direct];
            stretch(&src, [0., 1.], [0., $end], &mut direct).unwrap();
            stretch(&src, [0., 1.], [0., $end], &mut mid).unwrap();
            let cast_shape = Shape::new([staged.len() as u64]).unwrap();
            View::new(&mid, cast_shape)
                .unwrap()
                .saturating_cast_into(ViewMut::new(&mut staged, cast_shape).unwrap())
                .unwrap();
            assert_eq!((direct, staged), ([$direct], [$staged]));
        }};
    }
    compare!(1u8, 0.5, 0.5f32, 0f32);
    compare!(1u8, 500., 500u16, 255u16);
    compare!(1f32, 0.50000001, 1i32, 0i32);
    compare!(1f32, 0.1, 0.1f64, 0.1f32 as f64);
    let bounds = [1., 1. + 2f64.powi(-30)];
    assert!(stretch(&[1f32], bounds, [0., 1.], &mut [0f32]).is_err());
    stretch(&[1f32], bounds, [0., 1.], &mut [0i32]).unwrap();
}

#[test]
fn safe_fusion_at_ties_inverted_bounds_and_tails() {
    let src: Vec<_> = (0..=u16::MAX).collect();
    let mut mid = vec![0u16; src.len()];
    let mut direct = vec![0u8; src.len()];
    let mut staged = direct.clone();
    for out in [[255., 0.], [-200., 90000.], [0., 2048.]] {
        let before = allocations::count();
        stretch(&src, [0., 4096.], out, &mut mid).unwrap();
        let cast_shape = Shape::new([staged.len() as u64]).unwrap();
        View::new(&mid, cast_shape)
            .unwrap()
            .saturating_cast_into(ViewMut::new(&mut staged, cast_shape).unwrap())
            .unwrap();
        stretch(&src, [0., 4096.], out, &mut direct).unwrap();
        assert_eq!(allocations::count(), before);
        assert_eq!(direct, staged);
    }
}

#[test]
fn integer_store_clipping_checks_endpoint_residuals_and_tails() {
    // Includes huge offsets where the affine expression at hi need not
    // store the specified endpoint, and a scale that narrows to zero.
    let values = [
        f32::NEG_INFINITY,
        -1.,
        0.,
        0.5,
        1.,
        1.5,
        2.,
        3.,
        5.,
        8.,
        1e36,
        f32::INFINITY,
        f32::NAN,
    ];
    let x: [f32; 257] = std::array::from_fn(|i| values[i % values.len()]);
    for (input, output) in [
        ([0., 8.], [0., 255.]),
        ([0., 8.], [255., 0.]),
        ([0., 8.], [-1000., 999.]),
        ([0., 3.], [1e15, 0.]),
        ([0., 1e36], [1., 1. + 1e-12]),
        ([0., 8.], [11., 202.]),
        ([0., 8.], [0., 65535.]),
        ([0., 8.], [-32768., 32767.]),
    ] {
        let mut mid = [0f32; 257];
        stretch(&x, input, output, &mut mid).unwrap();
        macro_rules! compare {
            ($t:ty) => {{
                let mut expected = [0 as $t; 257];
                let mut actual = [0 as $t; 257];
                let cast_shape = Shape::new([expected.len() as u64]).unwrap();
                View::new(&mid, cast_shape)
                    .unwrap()
                    .saturating_cast_into(ViewMut::new(&mut expected, cast_shape).unwrap())
                    .unwrap();
                stretch(&x, input, output, &mut actual).unwrap();
                assert_eq!(actual, expected);
            }};
        }
        compare!(u8);
        compare!(i8);
        compare!(u16);
        compare!(i16);
    }
}
