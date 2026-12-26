use chunkprocessing::{equalization::*, noise::*, ImageError};
use serde_json::{from_value, Value};

#[test]
fn same_coordinates_different_models_and_ordered_replay() {
    let v: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/replay.json")).unwrap();
    let x: Vec<f64> = from_value(v["input"].clone()).unwrap();
    let k: Vec<f64> = from_value(v["coordinates"].clone()).unwrap();
    let c: Vec<u64> = from_value(v["counts"].clone()).unwrap();
    let (mut p, mut r) = ([99; 3], [99; 2]);
    for (name, apply) in [
        (
            "sparse",
            equalize_keys_into::<f64>
                as fn(
                    &[f64],
                    &[f64],
                    &[u64],
                    &[u64],
                    &mut [u64],
                    &mut [f64],
                ) -> Result<(), ImageError>,
        ),
        ("binned", equalize_bins_into::<f64>),
    ] {
        for cut in 0..=3 {
            prepare_equalization(&c, &mut p, &mut r).unwrap();
            assert_eq!(p, [0, 2, 4]);
            let mut y = [99.; 3];
            for s in [0..cut, cut..3] {
                apply(&x[s.clone()], &k, &c, &p, &mut r, &mut y[s]).unwrap();
            }
            assert_eq!(y, from_value::<[f64; 3]>(v[name].clone()).unwrap());
            assert_eq!(r, if name == "sparse" { [0, 0] } else { [1, 0] });
        }
    }
    let mut dst = [0u16; 3];
    prepare_equalization(&c, &mut p, &mut r).unwrap();
    equalize_bins_into(&[0, 5, 0], &k, &c, &p, &mut r, &mut dst).unwrap();
    assert_eq!(
        dst,
        from_value::<[u16; 3]>(v["binned_u16"].clone()).unwrap()
    );
}

#[test]
fn sparse_gaps_tails_and_nonfinite_samples_do_not_consume_ranks() {
    let c = [2, 0, 2];
    let (mut p, mut r) = ([0; 4], [0; 3]);
    prepare_equalization(&c, &mut p, &mut r).unwrap();
    let nan = f64::from_bits(0xfff8000000000034);
    let x = [
        -1.,
        -0.,
        1.,
        2.,
        6.,
        10.,
        11.,
        nan,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut y = [0.; 10];
    let keys = [0., 2., 10.];
    equalize_keys_into(&x, &keys, &c, &p, &mut r, &mut y).unwrap();
    assert_eq!(y[..7], [2.5, 1.25, 3.75, 5., 6.25, 6.25, 7.5]);
    assert_eq!(r, [1, 0, 1]);
    assert_eq!(x.map(f64::to_bits)[7..], y.map(f64::to_bits)[7..]);
    r.fill(0);
    equalize_bins_into(&x, &keys, &c, &p, &mut r, &mut y).unwrap();
    assert_eq!(y[..7], [1.25, 3.75, 1.25, 5., 5., 6.25, 8.75]);
    assert_eq!(x.map(f64::to_bits)[7..], y.map(f64::to_bits)[7..]);
    let mut z = [0; 3];
    equalize_keys_into(&[-4i32, 3, 7], &[3], &[1], &[0, 1], &mut [0], &mut z).unwrap();
    assert_eq!(z, [3; 3]);
    let mut large = [0u32];
    equalize_keys_into(
        &[16_777_217u32],
        &[16_777_217],
        &[1],
        &[0, 1],
        &mut [0],
        &mut large,
    )
    .unwrap();
    assert_eq!(large, [16_777_217]);
}

#[test]
fn dense_signed_domain_and_final_rounding() {
    let mut c = [0; 256];
    c[0] = 2;
    c[255] = 2;
    let (mut p, mut r) = ([0; 257], [0; 256]);
    prepare_equalization(&c, &mut p, &mut r).unwrap();
    let mut dst = [0; 6];
    equalize_dense_into(&[-128i8, -128, 0, 127, 127, -128], &c, &p, &mut r, &mut dst).unwrap();
    assert_eq!(dst, [-96, -32, 0, 31, 95, -96]);
    // 0.50000001 would round to 0 via Float32.
    let mut e = chunkprocessing::reductions::Equalizer::new(&c, [0., 4.00000008]).unwrap();
    let mut d = [0];
    e.apply_into::<u8>(&[0], &mut d).unwrap();
    assert_eq!(d, [1]);
}

#[test]
fn invalid_models_are_atomic() {
    let (mut p, mut r) = ([77; 3], [88; 2]);
    assert_eq!(
        prepare_equalization(&[u64::MAX, 1], &mut p, &mut r),
        Err(ImageError::Overflow)
    );
    assert!(prepare_equalization(&[0, 0], &mut p, &mut r).is_err());
    assert!(prepare_equalization(&[1], &mut p, &mut r).is_err());
    assert_eq!((p, r), ([77; 3], [88; 2]));
    let mut d = [33.; 2];
    let c = [1, 2];
    prepare_equalization(&c, &mut p, &mut r).unwrap();
    for keys in [
        [2., 1.],
        [0., 0.],
        [1., f64::NAN],
        [1., f64::INFINITY],
        [-f64::MAX, f64::MAX],
    ] {
        assert!(equalize_keys_into(&[1., 2.], &keys, &c, &p, &mut r, &mut d).is_err());
        assert!(equalize_bins_into(&[1., 2.], &keys, &c, &p, &mut r, &mut d).is_err());
    }
    assert!(equalize_bins_into(&[1., 2.], &[0., 2.], &c, &[0, 2, 3], &mut r, &mut d).is_err());
    assert_eq!(r, [0; 2]);
    r[1] = 2;
    assert!(equalize_keys_into(&[1., 2.], &[0., 2.], &c, &p, &mut r, &mut d).is_err());
    assert_eq!((d, r), ([33.; 2], [0, 2]));
}

#[test]
fn stochastic_fields_depend_only_on_logical_indices() {
    let x = [3.5f64; 97];
    let origin = u32::MAX as u64 - 13;
    for op in 0..4 {
        let run = |seed, offset, y: &mut [f64]| {
            let a = &x[..y.len()];
            match op {
                0 => add_normal_into(a, 1., 2., seed, offset, y),
                1 => add_poisson_into(a, 3., seed, offset, y),
                2 => add_poisson_into(a, 300., seed, offset, y),
                _ => salt_and_pepper_into(a, 0.65, -9., 12., seed, offset, y),
            }
            .unwrap()
        };
        let mut a = [0.; 97];
        let mut b = [0.; 97];
        run(92, origin, &mut a);
        run(93, origin, &mut b);
        assert_ne!(a, b);
        for block in [1, 7, 32] {
            b.fill(0.);
            for (i, chunk) in b.chunks_mut(block).enumerate().rev() {
                run(92, origin + (i * block) as u64, chunk);
            }
            assert_eq!(a, b);
        }
    }
}

#[test]
fn noise_validation_identity_and_saturation() {
    let x = [-0., f64::from_bits(0xfff8000000000044), f64::INFINITY, 3.];
    let mut d = [11.; 4];
    assert!(add_normal_into(&x, 0., f64::NAN, 0, 0, &mut d).is_err());
    assert!(add_poisson_into(&x, 2f64.powi(40) + 1., 0, 0, &mut d).is_err());
    assert!(salt_and_pepper_into(&x, 0., f64::INFINITY, 0., 0, 0, &mut d).is_err());
    assert!(add_normal_into(&x, 1., 1., 1, u64::MAX - 2, &mut d).is_err());
    assert!(add_normal_into(&x, 1., 1., 1, 1, &mut d[..3]).is_err());
    assert_eq!(d, [11.; 4]);
    add_normal_into(&x, 7., 0., 1, 0, &mut d).unwrap();
    assert_eq!(x.map(f64::to_bits), d.map(f64::to_bits));
    add_poisson_into(&x, -1., 1, 0, &mut d).unwrap();
    assert_eq!(x.map(f64::to_bits), d.map(f64::to_bits));
    salt_and_pepper_into(&x, 0., 0., 1., 1, 0, &mut d).unwrap();
    assert_eq!(x.map(f64::to_bits), d.map(f64::to_bits));
    let mut b = [0u8; 2];
    salt_and_pepper_into(&[0, 0], 2., 2.5, 2.5, 0, u64::MAX - 1, &mut b).unwrap();
    assert_eq!(b, [2, 2]);
    add_normal_into(&[250, 251], 100., 1., 0, 0, &mut b).unwrap();
    assert_eq!(b, [255, 255]);
    add_poisson_into(&[250, 251], 1e6, 0, 0, &mut b).unwrap();
    assert_eq!(b, [255, 255]);
}

#[test]
fn noise_moments_and_distribution_boundaries() {
    let x = vec![5.; 120_000];
    let mut y = vec![0.; x.len()];
    let moments = |a: &[f64], mean: f64, var: f64| {
        let s = chunkprocessing::reductions::Statistics::of(a);
        assert!((s.mean - mean).abs() < 6. * (var / a.len() as f64).sqrt());
        assert!((s.variance() / var - 1.).abs() < 0.04);
    };
    add_normal_into(&x, -2., 3., 15, 0, &mut y).unwrap();
    moments(&y, 3., 9.);
    for lambda in [0.5, 9.99, 10., 30., 1e6, 2f64.powi(40)] {
        add_poisson_into(&x, lambda, 19, 0, &mut y).unwrap();
        assert!(y.iter().all(|v| *v >= 5. && v.fract() == 0.));
        moments(&y, lambda + 5., lambda);
        if lambda == 30. {
            // A rounded symmetric Gaussian can pass both mean and variance.
            // Poisson has third central moment lambda at the old cutoff.
            let mean = y.iter().sum::<f64>() / y.len() as f64;
            let third = y.iter().map(|v| (v - mean).powi(3)).sum::<f64>() / y.len() as f64;
            assert!((third - lambda).abs() < 9.);
        }
    }
    salt_and_pepper_into(&x, 0.5, -1., 8., 12, 0, &mut y).unwrap();
    for (level, expected) in [(-1., 30000), (8., 30000), (5., 60000)] {
        assert!(y.iter().filter(|&&v| v == level).count().abs_diff(expected) < 1100);
    }
}

#[test]
fn dense_rejects_bad_state_even_outside_the_active_values() {
    let mut c = [0u64; 256];
    c[0] = 1;
    let (mut p, mut r) = ([0; 257], [0; 256]);
    prepare_equalization(&c, &mut p, &mut r).unwrap();
    let mut dst = [77u8; 2];
    r[255] = 1;
    assert!(equalize_dense_into(&[0, 0], &c, &p, &mut r, &mut dst).is_err());
    r[255] = 0;
    c[1] = u64::MAX;
    c[2] = 1;
    p[2] = 0; // A wrapping sum alone would accept this malformed prefix.
    assert!(equalize_dense_into(&[0, 0], &c, &p, &mut r, &mut dst).is_err());
    assert_eq!(dst, [77; 2]);
    assert_eq!(r, [0; 256]);
}
