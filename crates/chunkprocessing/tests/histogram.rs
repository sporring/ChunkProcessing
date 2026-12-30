use chunkprocessing::{
    reductions::{Bins, HistogramView},
    ImageError::*,
};
#[path = "../../../tests/support/allocations.rs"]
mod allocations;

#[test]
fn signed_bins_and_lower_median() {
    // The sample median by averaging the middle pair would be -1.5.
    let counts = [2, 0, 0, 2];
    let keys = [-3., -2., -1., 0.];
    for h in [
        HistogramView::integer(-3, &counts).unwrap(),
        HistogramView::uniform(-3., 1., &counts).unwrap(),
        HistogramView::explicit(&keys, &counts).unwrap(),
        HistogramView::new(Bins::Integer { first: -3 }, &counts).unwrap(),
    ] {
        assert_eq!(h.total(), 4);
        assert_eq!(h.otsu_threshold(), Ok(-1.5));
        assert_eq!(h.moments_threshold(), Ok(-1.5));
        for (q, v) in [(0., -3.), (0.5, -3.), (0.51, 0.), (1., 0.)] {
            assert_eq!(h.quantile(q), Ok(v));
        }
        for q in [f64::NAN, -0.1, 1.1] {
            assert_eq!(h.quantile(q), Err(Kernel));
        }
    }
    let h = HistogramView::uniform(-0.25, 0.5, &[1, 1, 1]).unwrap();
    assert_eq!(h.otsu_threshold(), Ok(0.)); // first split wins the tie
    assert_eq!(h.quantile(0.5), Ok(0.25));
    let h = HistogramView::explicit(&[-8., -2., 1., 9.], &[1, 0, 5, 1]).unwrap();
    // Scores for the two occupied splits are 62²/6 and 57²/6 respectively.
    assert_eq!(h.otsu_threshold(), Ok(-3.5));
    assert_eq!(h.quantile(0.5), Ok(1.));
}

#[test]
fn checked_before_queries() {
    assert_eq!(HistogramView::integer(0, &[]).unwrap_err(), Kernel);
    assert_eq!(HistogramView::integer(0, &[0, 0]).unwrap_err(), Extent);
    assert_eq!(
        HistogramView::integer(0, &[u64::MAX, 1]).unwrap_err(),
        Overflow
    );
    assert_eq!(HistogramView::explicit(&[1.], &[1, 2]).unwrap_err(), Buffer);
    for keys in [[1., 1.], [2., 1.], [f64::NAN, 0.], [0., f64::INFINITY]] {
        assert_eq!(HistogramView::explicit(&keys, &[1, 0]).unwrap_err(), Kernel);
    }
    for (first, step) in [
        (0., 0.),
        (0., -1.),
        (f64::NAN, 1.),
        (0., f64::INFINITY),
        (f64::MAX, f64::MAX),
        (2f64.powi(53), 1.),
    ] {
        assert_eq!(
            HistogramView::uniform(first, step, &[0, 1]).unwrap_err(),
            Kernel
        );
    }
    for first in [i64::MAX, i64::MIN, 1 << 53, -(1 << 53) - 1] {
        assert_eq!(
            HistogramView::integer(first, &[1, 1]).unwrap_err(),
            Overflow
        );
    }
    let h = HistogramView::integer((1 << 53) - 1, &[0, u64::MAX]).unwrap();
    assert_eq!(h.total(), u64::MAX);
    assert_eq!(h.otsu_threshold(), Ok(2f64.powi(53)));
    assert_eq!(h.moments_threshold(), h.otsu_threshold());
    assert_eq!(h.quantile(1.), h.otsu_threshold());
    let extreme = HistogramView::explicit(&[-f64::MAX, f64::MAX], &[1, 1]).unwrap();
    assert_eq!(extreme.otsu_threshold(), Err(Overflow));
    assert_eq!(extreme.moments_threshold(), Err(Overflow));
}

#[test]
fn dense_i16_replay_and_estimators_do_not_allocate() {
    let mut counts = vec![0; 65536];
    counts[0] = 1;
    counts[65535] = 1;
    let mut prefix = vec![99; 65537];
    let mut ranks = vec![99; 65536];
    let before = allocations::count();
    let h = HistogramView::integer(-32768, &counts).unwrap();
    assert_eq!(h.otsu_threshold(), Ok(-0.5));
    assert_eq!(h.moments_threshold(), Ok(-0.5));
    assert_eq!(h.quantile(0.5), Ok(-32768.));
    assert_eq!(
        h.prepare_equalization(&mut prefix[1..], &mut ranks),
        Err(Buffer)
    );
    assert!(ranks.iter().chain(&prefix).all(|&x| x == 99));
    h.prepare_equalization(&mut prefix, &mut ranks).unwrap();
    assert_eq!(allocations::count(), before);
    assert_eq!(
        (prefix[0], prefix[1], prefix[65535], prefix[65536]),
        (0, 1, 1, 2)
    );
    assert!(ranks.iter().all(|&x| x == 0));
}

#[test]
fn median_rank_preserves_the_deciding_count_above_float_precision() {
    // At total 2^53+1 the central observation is the first in the second bin.
    let h = HistogramView::integer(0, &[1 << 52, (1 << 52) + 1]).unwrap();
    assert_eq!(h.quantile(0.5), Ok(1.));
    let even = HistogramView::integer(0, &[1 << 52, 1 << 52]).unwrap();
    assert_eq!(even.quantile(0.5), Ok(0.));
}

#[test]
fn raw_central_and_standardized_histogram_moments() {
    use chunkprocessing::reductions::{kurt, mean, skew, std, var};
    for h in [
        HistogramView::integer(0, &[3, 0, 1]).unwrap(),
        HistogramView::uniform(0., 0.5, &[3, 0, 0, 0, 1]).unwrap(),
        HistogramView::explicit(&[0., 2.], &[3, 1]).unwrap(),
    ] {
        let before = allocations::count();
        assert_eq!(h.moment(0, 0.), Ok(1.));
        assert_eq!(h.moment(1, 0.), Ok(0.5));
        assert_eq!(h.moment(2, 0.), Ok(1.));
        assert_eq!(h.moment(3, 0.5), Ok(0.75));
        assert_eq!(h.moment(5, 1.), Ok(-0.5));
        assert_eq!(h.moment(4, 0.5), h.central_moment(4));
        assert_eq!(mean!(h), Ok(0.5));
        assert_eq!(var!(h), Ok(0.75));
        assert_eq!(std!(h), Ok(0.75f64.sqrt()));
        assert!((skew!(h).unwrap() - 2. / 3f64.sqrt()).abs() < 1e-12);
        assert!((kurt!(h).unwrap() - 7. / 3.).abs() < 1e-12);
        assert_eq!(before, allocations::count());
        let mut calls = 0;
        let mut get = || {
            calls += 1;
            h
        };
        assert_eq!(var!(get()), Ok(0.75));
        assert_eq!(calls, 1);
    }
}

#[test]
fn histogram_moment_bounds_and_precision() {
    let h = HistogramView::integer(7, &[u64::MAX]).unwrap();
    assert_eq!(chunkprocessing::reductions::mean!(h), Ok(7.));
    assert_eq!(chunkprocessing::reductions::var!(h), Ok(0.));
    assert_eq!(chunkprocessing::reductions::std!(h), Ok(0.));
    assert_eq!(chunkprocessing::reductions::skew!(h), Err(Kernel));
    assert_eq!(chunkprocessing::reductions::kurt!(h), Err(Kernel));
    assert_eq!(h.moment(0, f64::NAN), Err(Kernel));
    assert_eq!(h.moment(2, f64::INFINITY), Err(Kernel));
    assert_eq!(h.moment(1024, 0.), Err(Overflow));
    let offset = HistogramView::integer((1 << 53) - 1, &[1, 1]).unwrap();
    assert_eq!(chunkprocessing::reductions::var!(offset), Ok(0.25));
    assert_eq!(chunkprocessing::reductions::skew!(offset), Ok(0.));
    assert_eq!(chunkprocessing::reductions::kurt!(offset), Ok(1.));
    for scale in [1e-140, 1e140] {
        let h = HistogramView::uniform(-scale, 2. * scale, &[1, 1]).unwrap();
        assert_eq!(chunkprocessing::reductions::skew!(h), Ok(0.));
        assert!((chunkprocessing::reductions::kurt!(h).unwrap() - 1.).abs() < 1e-12);
    }
}

#[test]
fn replay_uses_left_edges_without_materializing_coordinates(
) -> Result<(), chunkprocessing::ImageError> {
    let mut prefix = [0; 4];
    let mut rank = [0; 3];
    for h in [
        HistogramView::integer(-1, &[1, 2, 1])?,
        HistogramView::uniform(-1., 1., &[1, 2, 1])?,
        HistogramView::explicit(&[-1., 0., 1.], &[1, 2, 1])?,
    ] {
        h.prepare_equalization(&mut prefix, &mut rank)?;
        let mut dst = [99.; 6];
        h.equalize_bins_into(&[-2., -0.1, 0., 0.9, 1., 2.], &prefix, &mut rank, &mut dst)?;
        assert_eq!(dst, [-0.75, -0.75, -0.25, 0.25, 0.75, 0.75]);
        assert_eq!(rank, [0; 3]);
    }
    let h = HistogramView::uniform(0.1, 0.1, &[1; 4])?;
    let mut p = [0; 5];
    let mut r = [0; 4];
    h.prepare_equalization(&mut p, &mut r)?;
    let mut dst = [0.; 2];
    let edge = 0.1 + 2. * 0.1_f64;
    h.equalize_bins_into(&[edge.next_down(), edge], &p, &mut r, &mut dst)?;
    assert!(dst[0] < dst[1]);
    Ok(())
}

#[test]
fn dense_replay_rejects_mismatched_origins_before_mutation(
) -> Result<(), chunkprocessing::ImageError> {
    let counts = [2; 256];
    let unsigned = HistogramView::dense::<u8>(&counts)?;
    let mut p = [0; 257];
    let mut r = [0; 256];
    unsigned.prepare_equalization(&mut p, &mut r)?;
    let mut dst = [31i8];
    assert!(unsigned
        .equalize_dense_into(&[0], &p, &mut r, &mut dst)
        .is_err());
    let mut eq = unsigned.equalizer([0., 100.])?;
    assert!(eq.apply(&[0], &mut dst).is_err());
    assert_eq!(dst, [31]);
    assert_eq!(r, [0; 256]);
    assert!(HistogramView::dense::<i16>(&counts).is_err());
    Ok(())
}
