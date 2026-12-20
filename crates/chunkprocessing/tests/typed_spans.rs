use chunkprocessing::{intensity::*, reductions::*, ImageError};
use serde_json::{from_value, Value};

#[test]
fn seeded_edges_are_split_invariant() {
    let v: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/typed-spans.json")).unwrap();
    let x: Vec<i32> = from_value(v["samples"].clone()).unwrap();
    let e: Vec<f64> = from_value(v["left_edges"].clone()).unwrap();
    for cut in 0..=x.len() {
        let mut b: Vec<u64> = from_value(v["seed"].clone()).unwrap();
        for part in [&x[..cut], &x[cut..]] {
            accumulate_binned_into(part, &e, &mut b).unwrap();
        }
        assert_eq!(from_value::<Vec<u64>>(v["counts"].clone()).unwrap(), b);
    }
    let mut b = [4, 7];
    for bad in [[0., 0.], [1., 0.], [f64::NAN, 0.], [1., f64::INFINITY]] {
        assert!(accumulate_binned_into(&[1u16], &bad, &mut b).is_err());
    }
    assert!(accumulate_binned_into(&[1u8], &[], &mut []).is_err());
    assert!(accumulate_binned_into(&[] as &[i16], &[0.], &mut b).is_err());
    assert_eq!(b, [4, 7]);
    accumulate_binned_into(
        &[f64::NAN, -f64::INFINITY, f64::INFINITY, 4.],
        &[0.],
        &mut b[..1],
    )
    .unwrap();
    assert_eq!(b, [5, 7]);
    binned_into(&[1.], &[0., 1.], &mut b).unwrap();
    assert_eq!(b, [0, 1]);
    assert_eq!(
        accumulate_binned_into(&[0i8], &[1.], &mut [u64::MAX]),
        Err(ImageError::Overflow)
    );
    accumulate_binned_into(&[16777217u32], &[0., 16777217.], &mut b).unwrap();
    assert_eq!(b, [0, 2]);
}

#[test]
fn exact_extrema_and_centered_sample_variance() {
    macro_rules! stats {
        ($($t:ty),*) => { $(
            let x = [0 as $t, 2 as $t, 4 as $t];
            for i in 0..=3 {
                let mut s = Statistics::of(&x[..i]);
                s.merge(Statistics::of(&x[i..])).unwrap();
                assert_eq!((s.count,s.min,s.max,s.sum,s.mean,s.variance()),(3,0.,4.,6.,2.,4.));
            }
            let mut s = [1.,2.,3.];
            accumulate_projection(&x,Projection::Square,&mut s).unwrap();
            assert_eq!(s,[1.,6.,19.]);
        )* };
    }
    stats!(u8, i8, u16, i16, i32, u32, f32, f64);
    let s = Statistics::of(&[i32::MIN, 16_777_217, i32::MAX]);
    assert_eq!(
        (s.min, s.max, s.sum),
        (-2147483648., 2147483647., 16777216.)
    );
    let s = Statistics::of(&[u32::MAX - 2, u32::MAX - 1, u32::MAX]);
    assert_eq!(s.variance(), 1.);
    let a = 1e15_f64;
    let s = Statistics::of(&[a, a + 0.125, a + 0.25]);
    assert_eq!((s.mean, s.variance()), (a + 0.125, 0.015625));
    let s = Statistics::of(&[f64::NAN, 4., f64::INFINITY]);
    assert_eq!((s.count, s.min, s.max), (3, 4., f64::INFINITY));
    assert!(s.mean.is_nan() && s.variance().is_nan());
    let s = Statistics::of(&[i16::MIN, i16::MAX]);
    assert_eq!(s.variance(), 65535. * 65535. / 2.);
    let mut a = vec![65535u16; 1_048_579];
    a[1] -= 1;
    let s = Statistics::of(&a);
    assert!((s.variance() - 1. / a.len() as f64).abs() < 1e-14);
}

#[test]
fn ordered_projection_rounds_the_term_first() {
    let mut sum = [-16777216f32];
    accumulate_projection(&[16777217i32], Projection::Identity, &mut sum).unwrap();
    assert_eq!(sum, [0.]);
    for op in [Projection::Abs, Projection::SqrtAbs, Projection::LogAbs] {
        accumulate_projection(&[-4i16], op, &mut sum).unwrap();
    }
    assert_eq!(sum, [6. + 5f64.ln() as f32]);
}

#[test]
fn exact_casts_and_fused_stretch() {
    let mut b = [0i8; 9];
    saturating_cast_into(
        &[
            f64::NEG_INFINITY,
            -128.5,
            -2.5,
            -1.5,
            0.5,
            1.5,
            126.5,
            f64::INFINITY,
            f64::NAN,
        ],
        &mut b,
    )
    .unwrap();
    assert_eq!(b, [-128, -128, -2, -2, 0, 2, 126, 127, 0]);
    let mut c = [0i32; 3];
    saturating_cast_into(&[16777217u32, 2147483648, u32::MAX], &mut c).unwrap();
    assert_eq!(c, [16777217, i32::MAX, i32::MAX]);
    let mut d = [0u32; 3];
    saturating_cast_into(&[i32::MIN, -1, 16777217], &mut d).unwrap();
    assert_eq!(d, [0, 0, 16777217]);
    let v: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/typed-spans.json")).unwrap();
    let ramp: Vec<u8> = from_value(v["ramp"].clone()).unwrap();
    let mut dst = [99u8; 8];
    stretch_into(&ramp, [0., 6.], [3., 0.], &mut dst).unwrap();
    assert_eq!(
        from_value::<Vec<u8>>(v["inverted_0_6_to_3_0"].clone()).unwrap(),
        dst.to_vec()
    );
    stretch_into(&ramp, [0., 6.], [42., 42.], &mut dst).unwrap();
    for bad in [
        [1., 1.],
        [2., 1.],
        [f64::NAN, 2.],
        [0., f64::INFINITY],
        [1., 1. + 1e-12],
        [-3e38, 3e38],
    ] {
        assert!(stretch_into(&ramp, bad, [0., 1.], &mut dst).is_err());
    }
    assert!(stretch_into(&ramp, [0., 1.], [0., f64::NAN], &mut dst).is_err());
    assert!(stretch_into(&ramp, [0., 1.], [0., 1.], &mut dst[..7]).is_err());
    assert_eq!(dst, [42; 8]);
    let mut f = [0f32; 3];
    stretch_into(
        &[f32::NEG_INFINITY, f32::NAN, f32::INFINITY],
        [1., 2.],
        [1., -1.],
        &mut f,
    )
    .unwrap();
    assert!(f[0] == 1. && f[1].is_nan() && f[2] == -1.);
    // The difference between fused and separately rounded results is one unit.
    stretch_into(
        &[4097f32],
        [0., 8192.],
        [-16785408., 16777216.],
        &mut f[..1],
    )
    .unwrap();
    assert_eq!(f[0], 1.);
}

#[test]
fn integer_and_float_tails_preserve_the_storage_rules() {
    // All UInt16 levels including both endpoints and a short SIMD tail.
    let mut x: Vec<_> = (0..=u16::MAX).collect();
    x.extend([0, 256, 65535]);
    let mut y = vec![0u16; x.len()];
    stretch_into(&x, [0., 65535.], [65535., 0.], &mut y).unwrap();
    assert!(x.iter().zip(&y).all(|(&a, &b)| b == 65535 - a));
    let mut z = vec![0i8; x.len()];
    saturating_cast_into(&x, &mut z).unwrap();
    assert!(x.iter().zip(z).all(|(&a, b)| b == a.min(127) as i8));

    let mut words = [0u32; 7];
    saturating_cast_into(
        &[
            f32::NAN,
            f32::NEG_INFINITY,
            -1.5,
            0.5,
            1.5,
            4294967296.,
            f32::INFINITY,
        ],
        &mut words,
    )
    .unwrap();
    assert_eq!(words, [0, 0, 0, 0, 2, u32::MAX, u32::MAX]);
    let mut dst = [0f32; 4];
    saturating_cast_into(&[f64::NAN, -0., f64::MAX, 16777217.], &mut dst).unwrap();
    assert!(dst[0].is_nan() && dst[1].is_sign_negative());
    assert_eq!(&dst[2..], &[f32::INFINITY, 16777216.]);
    let mut back = [0f64; 4];
    saturating_cast_into(&dst, &mut back).unwrap();
    assert!(back[0].is_nan() && back[1].is_sign_negative() && back[2].is_infinite());
    assert_eq!(back[3], 16777216.);
}
