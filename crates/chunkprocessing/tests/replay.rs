use chunkprocessing::{noise::RandomGenerator, statistics::HistogramView, ImageError};
use serde_json::{from_value, Value};

#[path = "../../../tests/support/views.rs"]
mod views;
use views::{line, line_mut};
#[test]
fn same_coordinates_different_models_and_ordered_replay() {
    let v: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/replay.json")).unwrap();
    let x: Vec<f64> = from_value(v["input"].clone()).unwrap();
    let k: Vec<f64> = from_value(v["coordinates"].clone()).unwrap();
    let c: Vec<u64> = from_value(v["counts"].clone()).unwrap();
    let (mut p, mut r) = ([99; 3], [99; 2]);
    let h = HistogramView::explicit(&k, &c).unwrap();
    for name in ["sparse", "binned"] {
        for cut in 0..=3 {
            h.prepare_equalization(&mut p, &mut r).unwrap();
            assert_eq!(p, [0, 2, 4]);
            let mut y = [99.; 3];
            for s in [0..cut, cut..3] {
                if s.is_empty() {
                    continue;
                }
                if name == "sparse" {
                    h.equalize_keys_into(line(&x[s.clone()]), &p, &mut r, line_mut(&mut y[s]))
                        .unwrap();
                } else {
                    h.equalize_bins_into(line(&x[s.clone()]), &p, &mut r, line_mut(&mut y[s]))
                        .unwrap();
                }
            }
            assert_eq!(y, from_value::<[f64; 3]>(v[name].clone()).unwrap());
            assert_eq!(r, if name == "sparse" { [0, 0] } else { [1, 0] });
        }
    }
    let mut dst = [0u16; 3];
    h.prepare_equalization(&mut p, &mut r).unwrap();
    h.equalize_bins_into(line(&[0, 5, 0]), &p, &mut r, line_mut(&mut dst))
        .unwrap();
    assert_eq!(
        dst,
        from_value::<[u16; 3]>(v["binned_u16"].clone()).unwrap()
    );
}

#[test]
fn sparse_gaps_tails_and_nonfinite_samples_do_not_consume_ranks() {
    let c = [2, 0, 2];
    let (mut p, mut r) = ([0; 4], [0; 3]);
    let keys = [0., 2., 10.];
    let h = HistogramView::explicit(&keys, &c).unwrap();
    h.prepare_equalization(&mut p, &mut r).unwrap();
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
    h.equalize_keys_into(line(&x), &p, &mut r, line_mut(&mut y))
        .unwrap();
    assert_eq!(y[..7], [2.5, 1.25, 3.75, 5., 6.25, 6.25, 7.5]);
    assert_eq!(r, [1, 0, 1]);
    assert_eq!(x.map(f64::to_bits)[7..], y.map(f64::to_bits)[7..]);
    r.fill(0);
    h.equalize_bins_into(line(&x), &p, &mut r, line_mut(&mut y))
        .unwrap();
    assert_eq!(y[..7], [1.25, 3.75, 1.25, 5., 5., 6.25, 8.75]);
    assert_eq!(x.map(f64::to_bits)[7..], y.map(f64::to_bits)[7..]);
    let mut z = [0; 3];
    HistogramView::explicit(&[3], &[1])
        .and_then(|hist| {
            hist.equalize_keys_into(line(&[-4i32, 3, 7]), &[0, 1], &mut [0], line_mut(&mut z))
        })
        .unwrap();
    assert_eq!(z, [3; 3]);
    let mut large = [0u32];
    HistogramView::explicit(&[16_777_217], &[1])
        .and_then(|hist| {
            hist.equalize_keys_into(
                line(&[16_777_217u32]),
                &[0, 1],
                &mut [0],
                line_mut(&mut large),
            )
        })
        .unwrap();
    assert_eq!(large, [16_777_217]);
}

#[test]
fn dense_signed_domain_and_final_rounding() {
    let mut c = [0; 256];
    c[0] = 2;
    c[255] = 2;
    let (mut p, mut r) = ([0; 257], [0; 256]);
    let h = HistogramView::dense::<i8>(&c).unwrap();
    h.prepare_equalization(&mut p, &mut r).unwrap();
    let mut dst = [0; 6];
    h.equalize_dense_into(
        line(&[-128i8, -128, 0, 127, 127, -128]),
        &p,
        &mut r,
        line_mut(&mut dst),
    )
    .unwrap();
    assert_eq!(dst, [-96, -32, 0, 31, 95, -96]);
    // 0.50000001 would round to 0 via Float32.
    let mut e = HistogramView::dense::<u8>(&c)
        .unwrap()
        .equalizer([0., 4.00000008])
        .unwrap();
    let mut d = [0];
    e.apply(line(&[0u8]), line_mut(&mut d)).unwrap();
    assert_eq!(d, [1]);
}

#[test]
fn invalid_models_are_atomic() {
    let (mut p, mut r) = ([77; 3], [88; 2]);
    assert_eq!(
        HistogramView::integer(0, &[u64::MAX, 1])
            .and_then(|h| h.prepare_equalization(&mut p, &mut r)),
        Err(ImageError::Overflow)
    );
    assert!(HistogramView::integer(0, &[0, 0])
        .and_then(|h| h.prepare_equalization(&mut p, &mut r))
        .is_err());
    assert!(HistogramView::integer(0, &[1])
        .and_then(|h| h.prepare_equalization(&mut p, &mut r))
        .is_err());
    assert_eq!((p, r), ([77; 3], [88; 2]));
    let mut d = [33.; 2];
    let c = [1, 2];
    HistogramView::integer(0, &c)
        .and_then(|h| h.prepare_equalization(&mut p, &mut r))
        .unwrap();
    for keys in [
        [2., 1.],
        [0., 0.],
        [1., f64::NAN],
        [1., f64::INFINITY],
        [-f64::MAX, f64::MAX],
    ] {
        assert!(HistogramView::explicit(&keys, &c)
            .and_then(|hist| hist.equalize_keys_into(line(&[1., 2.]), &p, &mut r, line_mut(&mut d)))
            .is_err());
        assert!(HistogramView::explicit(&keys, &c)
            .and_then(|hist| hist.equalize_bins_into(line(&[1., 2.]), &p, &mut r, line_mut(&mut d)))
            .is_err());
    }
    assert!(HistogramView::explicit(&[0., 2.], &c)
        .and_then(|hist| hist.equalize_bins_into(
            line(&[1., 2.]),
            &[0, 2, 3],
            &mut r,
            line_mut(&mut d)
        ))
        .is_err());
    assert_eq!(r, [0; 2]);
    r[1] = 2;
    assert!(HistogramView::explicit(&[0., 2.], &c)
        .and_then(|hist| hist.equalize_keys_into(line(&[1., 2.]), &p, &mut r, line_mut(&mut d)))
        .is_err());
    assert_eq!((d, r), ([33.; 2], [0, 2]));
}

#[test]
fn generators_continue_or_replay_in_order() {
    let x = [3.5f64; 97];
    let origin = u32::MAX as u64 - 13;
    for op in 0..4 {
        let run = |rng: &mut RandomGenerator, y: &mut [f64]| {
            let a = &x[..y.len()];
            match op {
                0 => rng.add_normal_into(a, 1., 2., y),
                1 => rng.add_poisson_into(a, 3., y),
                2 => rng.add_poisson_into(a, 300., y),
                _ => rng.salt_and_pepper_into(a, 0.65, -9., 12., y),
            }
            .unwrap()
        };
        let mut a = [0.; 97];
        let mut b = [0.; 97];
        run(&mut RandomGenerator::seeded_at(92, origin), &mut a);
        run(&mut RandomGenerator::seeded_at(93, origin), &mut b);
        assert_ne!(a, b);
        for block in [1, 7, 32] {
            let mut rng = RandomGenerator::seeded_at(92, origin);
            for chunk in b.chunks_mut(block) {
                run(&mut rng, chunk);
            }
            assert_eq!(a, b);
            b.fill(0.);
            for (i, chunk) in b.chunks_mut(block).enumerate().rev() {
                run(
                    &mut RandomGenerator::seeded_at(92, origin + (i * block) as u64),
                    chunk,
                );
            }
            assert_eq!(a, b);
        }
    }
}

#[test]
fn one_sequence_across_distributions_and_failed_calls() {
    let mut rng = RandomGenerator::seeded(71);
    let mut y = [42u16; 23];
    let x = [7u16; 23];
    rng.add_normal_into(&x, 0., 1., &mut y).unwrap();
    rng.add_poisson_into(&x, 0., &mut y).unwrap();
    rng.add_normal_into(&x, 1., 0., &mut y).unwrap();
    rng.salt_and_pepper_into(&x, -1., 0., 1., &mut y).unwrap();
    assert!(rng.add_poisson_into(&x, f64::NAN, &mut y).is_err());
    assert!(rng.add_normal_into(&x, 1., 1., &mut y[..1]).is_err());
    assert_eq!(x, y);
    rng.add_poisson_into::<u16>(&[], 4., &mut []).unwrap();
    rng.salt_and_pepper_into(&x, 0.001, 0., 1., &mut y).unwrap();
    rng.add_poisson_into(&x, 11., &mut y).unwrap();
    let mut expected = [0; 23];
    RandomGenerator::seeded_at(71, 46)
        .add_poisson_into(&x, 11., &mut expected)
        .unwrap();
    assert_eq!(y, expected);
    let mut last = RandomGenerator::seeded_at(4, u64::MAX);
    assert_eq!(
        last.add_poisson_into(&x, 11., &mut y),
        Err(ImageError::Overflow)
    );
    last.add_poisson_into(&x[..1], 11., &mut y[..1]).unwrap();
    assert_eq!(
        last.add_poisson_into(&x[..1], 11., &mut y[..1]),
        Err(ImageError::Overflow)
    );
    last.add_poisson_into(&x, 0., &mut y).unwrap();
    assert_eq!(x, y);
}

#[test]
fn automatic_generator_can_be_reused() {
    let mut rng = RandomGenerator::new();
    let mut a = [0f64; 64];
    let mut b = a;
    rng.add_normal_into(&[0.; 64], 0., 1., &mut a).unwrap();
    rng.add_normal_into(&[0.; 64], 0., 1., &mut b).unwrap();
    assert_ne!(a, b);
    assert!(a.iter().chain(&b).all(|x| x.is_finite()));
}

#[test]
fn noise_validation_identity_and_saturation() {
    let x = [-0., f64::from_bits(0xfff8000000000044), f64::INFINITY, 3.];
    let mut d = [11.; 4];
    assert!(RandomGenerator::seeded(0)
        .add_normal_into(&x, 0., f64::NAN, &mut d)
        .is_err());
    assert!(RandomGenerator::seeded(0)
        .add_poisson_into(&x, 2f64.powi(40) + 1., &mut d)
        .is_err());
    assert!(RandomGenerator::seeded(0)
        .salt_and_pepper_into(&x, 0., f64::INFINITY, 0., &mut d)
        .is_err());
    assert!(RandomGenerator::seeded_at(1, u64::MAX - 2)
        .add_normal_into(&x, 1., 1., &mut d)
        .is_err());
    assert!(RandomGenerator::seeded_at(1, 1)
        .add_normal_into(&x, 1., 1., &mut d[..3])
        .is_err());
    assert_eq!(d, [11.; 4]);
    RandomGenerator::seeded(1)
        .add_normal_into(&x, 7., 0., &mut d)
        .unwrap();
    assert_eq!(x.map(f64::to_bits), d.map(f64::to_bits));
    RandomGenerator::seeded(1)
        .add_poisson_into(&x, -1., &mut d)
        .unwrap();
    assert_eq!(x.map(f64::to_bits), d.map(f64::to_bits));
    RandomGenerator::seeded(1)
        .salt_and_pepper_into(&x, 0., 0., 1., &mut d)
        .unwrap();
    assert_eq!(x.map(f64::to_bits), d.map(f64::to_bits));
    let mut b = [0u8; 2];
    RandomGenerator::seeded_at(0, u64::MAX - 1)
        .salt_and_pepper_into(&[0, 0], 2., 2.5, 2.5, &mut b)
        .unwrap();
    assert_eq!(b, [2, 2]);
    RandomGenerator::seeded(0)
        .add_normal_into(&[250, 251], 100., 1., &mut b)
        .unwrap();
    assert_eq!(b, [255, 255]);
    RandomGenerator::seeded(0)
        .add_poisson_into(&[250, 251], 1e6, &mut b)
        .unwrap();
    assert_eq!(b, [255, 255]);
}

#[test]
fn noise_moments_and_distribution_boundaries() {
    let x = vec![5.; 120_000];
    let mut y = vec![0.; x.len()];
    let moments = |a: &[f64], mean: f64, var: f64| {
        let s = chunkprocessing::statistics::Statistics::of(a);
        assert!((s.mean - mean).abs() < 6. * (var / a.len() as f64).sqrt());
        assert!((s.variance() / var - 1.).abs() < 0.04);
    };
    RandomGenerator::seeded(15)
        .add_normal_into(&x, -2., 3., &mut y)
        .unwrap();
    moments(&y, 3., 9.);
    for lambda in [0.5, 9.99, 10., 30., 1e6, 2f64.powi(40)] {
        RandomGenerator::seeded(19)
            .add_poisson_into(&x, lambda, &mut y)
            .unwrap();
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
    RandomGenerator::seeded(12)
        .salt_and_pepper_into(&x, 0.5, -1., 8., &mut y)
        .unwrap();
    for (level, expected) in [(-1., 30000), (8., 30000), (5., 60000)] {
        assert!(y.iter().filter(|&&v| v == level).count().abs_diff(expected) < 1100);
    }
}

#[test]
fn dense_rejects_bad_state_even_outside_the_active_values() {
    let mut c = [0u64; 256];
    c[0] = 1;
    let (mut p, mut r) = ([0; 257], [0; 256]);
    let h = HistogramView::dense::<u8>(&c).unwrap();
    h.prepare_equalization(&mut p, &mut r).unwrap();
    let mut dst = [77u8; 2];
    r[255] = 1;
    assert!(h
        .equalize_dense_into(line(&[0, 0]), &p, &mut r, line_mut(&mut dst))
        .is_err());
    r[255] = 0;
    c[1] = u64::MAX;
    c[2] = 1;
    p[2] = 0; // A wrapping sum alone would accept this malformed prefix.
    assert!(HistogramView::dense::<u8>(&c)
        .and_then(|h| h.equalize_dense_into(line(&[0, 0]), &p, &mut r, line_mut(&mut dst)))
        .is_err());
    assert_eq!(dst, [77; 2]);
    assert_eq!(r, [0; 256]);
}
