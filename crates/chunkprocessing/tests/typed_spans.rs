#[path = "../../../tests/support/stretch.rs"]
mod stretching;
use chunkprocessing::{statistics::*, ImageError, Shape, View, ViewMut};
use serde_json::{from_value, Value};
use stretching::stretch;

#[path = "../../../tests/support/views.rs"]
#[allow(dead_code)]
mod views;
use views::line;
#[test]
fn seeded_edges_are_split_invariant() {
    let v: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/typed-spans.json")).unwrap();
    let x: Vec<i32> = from_value(v["samples"].clone()).unwrap();
    let e: Vec<f64> = from_value(v["left_edges"].clone()).unwrap();
    for cut in 0..=x.len() {
        let mut b: Vec<u64> = from_value(v["seed"].clone()).unwrap();
        for part in [&x[..cut], &x[cut..]] {
            if part.is_empty() {
                continue;
            }
            line(part).accumulate_binned_into(&e, &mut b).unwrap();
        }
        assert_eq!(from_value::<Vec<u64>>(v["counts"].clone()).unwrap(), b);
    }
    let mut b = [4, 7];
    for bad in [[0., 0.], [1., 0.], [f64::NAN, 0.], [1., f64::INFINITY]] {
        assert!(line(&[1u16]).accumulate_binned_into(&bad, &mut b).is_err());
    }
    assert!(line(&[1u8]).accumulate_binned_into(&[], &mut []).is_err());
    assert_eq!(Shape::new([0]), Err(ImageError::Extent));
    assert_eq!(b, [4, 7]);
    line(&[f64::NAN, -f64::INFINITY, f64::INFINITY, 4.])
        .accumulate_binned_into(&[0.], &mut b[..1])
        .unwrap();
    assert_eq!(b, [5, 7]);
    line(&[1.]).binned_into(&[0., 1.], &mut b).unwrap();
    assert_eq!(b, [0, 1]);
    assert_eq!(
        line(&[0i8]).accumulate_binned_into(&[1.], &mut [u64::MAX]),
        Err(ImageError::Overflow)
    );
    line(&[16777217u32])
        .accumulate_binned_into(&[0., 16777217.], &mut b)
        .unwrap();
    assert_eq!(b, [0, 2]);
    line(&[16777216u32, 16777217, u32::MAX])
        .binned_into(&[0., 16777217.], &mut b)
        .unwrap();
    assert_eq!(b, [1, 2]);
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
    let cast_shape = Shape::new([b.len() as u64]).unwrap();
    View::new(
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
        cast_shape,
    )
    .unwrap()
    .saturating_cast_into(ViewMut::new(&mut b, cast_shape).unwrap())
    .unwrap();
    assert_eq!(b, [-128, -128, -2, -2, 0, 2, 126, 127, 0]);
    let mut c = [0i32; 3];
    let cast_shape = Shape::new([c.len() as u64]).unwrap();
    View::new(&[16777217u32, 2147483648, u32::MAX], cast_shape)
        .unwrap()
        .saturating_cast_into(ViewMut::new(&mut c, cast_shape).unwrap())
        .unwrap();
    assert_eq!(c, [16777217, i32::MAX, i32::MAX]);
    let mut d = [0u32; 3];
    let cast_shape = Shape::new([d.len() as u64]).unwrap();
    View::new(&[i32::MIN, -1, 16777217], cast_shape)
        .unwrap()
        .saturating_cast_into(ViewMut::new(&mut d, cast_shape).unwrap())
        .unwrap();
    assert_eq!(d, [0, 0, 16777217]);
    let v: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/typed-spans.json")).unwrap();
    let ramp: Vec<u8> = from_value(v["ramp"].clone()).unwrap();
    let mut dst = [99u8; 8];
    stretch(&ramp, [0., 6.], [3., 0.], &mut dst).unwrap();
    assert_eq!(
        from_value::<Vec<u8>>(v["inverted_0_6_to_3_0"].clone()).unwrap(),
        dst.to_vec()
    );
    stretch(&ramp, [0., 6.], [42., 42.], &mut dst).unwrap();
    for bad in [
        [1., 1.],
        [2., 1.],
        [f64::NAN, 2.],
        [0., f64::INFINITY],
        [1., 1. + 1e-12],
        [-3e38, 3e38],
    ] {
        assert!(stretch(&ramp, bad, [0., 1.], &mut dst).is_err());
    }
    assert!(stretch(&ramp, [0., 1.], [0., f64::NAN], &mut dst).is_err());
    assert!(stretch(&ramp, [0., 1.], [0., 1.], &mut dst[..7]).is_err());
    assert_eq!(dst, [42; 8]);
    let mut f = [0f32; 3];
    stretch(
        &[f32::NEG_INFINITY, f32::NAN, f32::INFINITY],
        [1., 2.],
        [1., -1.],
        &mut f,
    )
    .unwrap();
    assert!(f[0] == 1. && f[1].is_nan() && f[2] == -1.);
    // The difference between fused and separately rounded results is one unit.
    stretch(
        &[4097f32],
        [0., 8192.],
        [-16785408., 16777216.],
        &mut f[..1],
    )
    .unwrap();
    assert_eq!(f[0], 1.);
}

#[test]
fn stretch_wide_unsigned_identity() {
    let v: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/typed-spans.json")).unwrap();
    let src: [u32; 5] = from_value(v["stretch_u32"].clone()).unwrap();
    let mut dst = [0u32; 5];
    let full = [0., f64::from(u32::MAX)];
    stretch(&src, full, full, &mut dst).unwrap();
    assert_eq!(dst, src);
}

#[test]
fn stretch_wide_signed_bounds() {
    let v: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/typed-spans.json")).unwrap();
    let src: [i32; 3] = from_value(v["stretch_i32"].clone()).unwrap();
    let mut dst = [0i32; 3];
    stretch(&src, [src[0].into(), src[2].into()], [1., -1.], &mut dst).unwrap();
    assert_eq!(dst, [1, 0, -1]);
}

#[test]
fn stretch_wide_float_bounds_and_scale() {
    let v: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/typed-spans.json")).unwrap();
    let src: [f64; 3] = from_value(v["stretch_f64"].clone()).unwrap();
    let mut dst = [0f64; 3];
    stretch(&src, [src[0], src[2]], [0., 1.], &mut dst).unwrap();
    assert_eq!(dst, [0., 0.5, 1.]);
    stretch(&[1., 2., 3.], [0., 3.], [0., 1.], &mut dst).unwrap();
    assert_eq!(dst, [1. / 3., 2. / 3., 1.]);
    stretch(&[-1e100, 0., 1e100], [-1e100, 1e100], [0., 2.], &mut dst).unwrap();
    assert_eq!(dst, [0., 1., 2.]);
}

#[test]
fn stretch_mixed_rounds_only_at_the_destination() {
    let m = u32::MAX;
    let src = [0, m - 3, m - 2, m - 1, m];
    let input = [f64::from(m - 2), f64::from(m)];
    for split in 0..=src.len() {
        let mut dst = [99u8; 7];
        if split > 0 {
            stretch(&src[..split], input, [0., 255.], &mut dst[1..1 + split]).unwrap();
        }
        if split < src.len() {
            stretch(&src[split..], input, [0., 255.], &mut dst[1 + split..6]).unwrap();
        }
        assert_eq!(dst, [99, 0, 0, 0, 128, 255, 99]);
    }
    let mut wide = [0u32; 3];
    stretch(&[0u8, 1, 2], [0., 2.], [16777216., 16777218.], &mut wide).unwrap();
    assert_eq!(wide, [16777216, 16777217, 16777218]);
    let mut real = [0f64; 3];
    stretch(&[0u16, 1, 3], [0., 3.], [0., 1.], &mut real).unwrap();
    assert_eq!(real, [0., 1. / 3., 1.]);

    let mut signed = [0i8; 7];
    let samples = [
        f64::NEG_INFINITY,
        -2.5,
        -1.5,
        0.5,
        0.500000001,
        f64::NAN,
        f64::INFINITY,
    ];
    stretch(&samples, [-256., 256.], [-256., 256.], &mut signed).unwrap();
    assert_eq!(signed, [-128, -2, -2, 0, 1, 0, 127]);
    let mut narrow = [0f32; 7];
    stretch(&samples, [-1., 1.], [1., -1.], &mut narrow).unwrap();
    assert!(narrow[5].is_nan());
    assert_eq!((narrow[0], narrow[6]), (1., -1.));
}

#[test]
fn stretch_endpoints_survive_cancellation_and_zero_scale() {
    // At hi the rounded affine expression yields zero, inside the output
    // interval. Clamping that value alone would miss the requested -1.
    let src = [0i32, 1, 2, 3];
    let mut dst = [0i32; 4];
    stretch(&src, [1., 2.], [1e20, -1.], &mut dst).unwrap();
    assert_eq!(dst, [i32::MAX, i32::MAX, -1, -1]);
    let mut small = [0i8; 4];
    stretch(&[0u8, 1, 2, 3], [1., 2.], [1e20, -1.], &mut small).unwrap();
    assert_eq!(small, [127, 127, -1, -1]);
    stretch(&src, [0., 2.], [3.5, 3.5], &mut small).unwrap();
    assert_eq!(small, [4; 4]);
}

#[test]
fn stretch_mixed_validates_before_writing() {
    let mut dst = [42u8; 2];
    for bad in [
        [1., 1.],
        [1., 0.],
        [0., f64::NAN],
        [-f64::MAX, f64::MAX],
        [0., f64::MIN_POSITIVE],
    ] {
        assert_eq!(
            stretch(&[0f64, 1.], bad, [0., 255.], &mut dst),
            Err(ImageError::Kernel)
        );
    }
    assert_eq!(
        stretch(&[1u16], [0., 1.], [0., 255.], &mut dst),
        Err(ImageError::Layout)
    );
    assert_eq!(dst, [42; 2]);
}

#[test]
fn stretch_wide_stores_saturate_without_wrapping() {
    let src = [
        f64::NEG_INFINITY,
        -2147483649.,
        -2147483646.5,
        0.5,
        2147483647.5,
        4294967293.5,
        4294967296.,
        f64::INFINITY,
        f64::NAN,
    ];
    let mut signed = [0i32; 9];
    let mut unsigned = [0u32; 9];
    let range = [-4294967296., 1e20];
    // Keep half ties exact in the subtraction while testing saturation beyond i64.
    for (a, b, bounds) in [(0, 3, [range[0], 0.]), (3, 9, [0., range[1]])] {
        stretch(&src[a..b], bounds, bounds, &mut signed[a..b]).unwrap();
        stretch(&src[a..b], bounds, bounds, &mut unsigned[a..b]).unwrap();
    }
    assert_eq!(
        signed,
        [
            i32::MIN,
            i32::MIN,
            -2147483646,
            0,
            i32::MAX,
            i32::MAX,
            i32::MAX,
            i32::MAX,
            0
        ]
    );
    assert_eq!(
        unsigned,
        [0, 0, 0, 0, 2147483648, 4294967294, u32::MAX, u32::MAX, 0]
    );
}

#[test]
fn stretch_scalar_matrix() {
    fn check<S: chunkprocessing::Scalar + TryFrom<u8>, D: chunkprocessing::Scalar>() {
        let src = [0, 1, 2, 3].map(|n| S::try_from(n).ok().unwrap());
        let mut dst = [D::default(); 4];
        stretch(&src, [0., 2.], [9., 3.], &mut dst).unwrap();
        assert_eq!(dst.map(Into::<f64>::into), [9., 6., 3., 3.]);
    }
    macro_rules! pairs {
        ($($s:ty),*) => {$(
            check::<$s,u8>(); check::<$s,i8>(); check::<$s,u16>(); check::<$s,i16>();
            check::<$s,u32>(); check::<$s,i32>(); check::<$s,f32>(); check::<$s,f64>();
        )*};
    }
    pairs!(u8, i8, u16, i16, u32, i32, f32, f64);
}

#[test]
fn integer_and_float_tails_preserve_the_storage_rules() {
    // All UInt16 levels including both endpoints and a short SIMD tail.
    let mut x: Vec<_> = (0..=u16::MAX).collect();
    x.extend([0, 256, 65535]);
    let mut y = vec![0u16; x.len()];
    stretch(&x, [0., 65535.], [65535., 0.], &mut y).unwrap();
    assert!(x.iter().zip(&y).all(|(&a, &b)| b == 65535 - a));
    // The affine step at hi leaves a positive residual that rounds to zero.
    // The odd denominator excludes half ties throughout the interval.
    stretch(&x, [0., 65535.], [100., 0.], &mut y).unwrap();
    assert!(x
        .iter()
        .zip(&y)
        .all(|(&a, &b)| u32::from(b) == ((65535 - u32::from(a)) * 100 + 32767) / 65535));
    let mut z = vec![0i8; x.len()];
    let cast_shape = Shape::new([z.len() as u64]).unwrap();
    View::new(&x, cast_shape)
        .unwrap()
        .saturating_cast_into(ViewMut::new(&mut z, cast_shape).unwrap())
        .unwrap();
    assert!(x.iter().zip(z).all(|(&a, b)| b == a.min(127) as i8));

    let mut words = [0u32; 7];
    let cast_shape = Shape::new([words.len() as u64]).unwrap();
    View::new(
        &[
            f32::NAN,
            f32::NEG_INFINITY,
            -1.5,
            0.5,
            1.5,
            4294967296.,
            f32::INFINITY,
        ],
        cast_shape,
    )
    .unwrap()
    .saturating_cast_into(ViewMut::new(&mut words, cast_shape).unwrap())
    .unwrap();
    assert_eq!(words, [0, 0, 0, 0, 2, u32::MAX, u32::MAX]);
    let mut dst = [0f32; 4];
    let cast_shape = Shape::new([dst.len() as u64]).unwrap();
    View::new(&[f64::NAN, -0., f64::MAX, 16777217.], cast_shape)
        .unwrap()
        .saturating_cast_into(ViewMut::new(&mut dst, cast_shape).unwrap())
        .unwrap();
    assert!(dst[0].is_nan() && dst[1].is_sign_negative());
    assert_eq!(&dst[2..], &[f32::INFINITY, 16777216.]);
    let mut back = [0f64; 4];
    let cast_shape = Shape::new([back.len() as u64]).unwrap();
    View::new(&dst, cast_shape)
        .unwrap()
        .saturating_cast_into(ViewMut::new(&mut back, cast_shape).unwrap())
        .unwrap();
    assert!(back[0].is_nan() && back[1].is_sign_negative() && back[2].is_infinite());
    assert_eq!(back[3], 16777216.);
}
