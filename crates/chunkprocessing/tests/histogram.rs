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
        assert_eq!(h.otsu(), Ok(-1.5));
        assert_eq!(h.moments(), Ok(-1.5));
        for (q, v) in [(0., -3.), (0.5, -3.), (0.51, 0.), (1., 0.)] {
            assert_eq!(h.quantile(q), Ok(v));
        }
        for q in [f64::NAN, -0.1, 1.1] {
            assert_eq!(h.quantile(q), Err(Kernel));
        }
    }
    let h = HistogramView::uniform(-0.25, 0.5, &[1, 1, 1]).unwrap();
    assert_eq!(h.otsu(), Ok(0.)); // first split wins the tie
    assert_eq!(h.quantile(0.5), Ok(0.25));
    let h = HistogramView::explicit(&[-8., -2., 1., 9.], &[1, 0, 5, 1]).unwrap();
    // Scores for the two occupied splits are 62²/6 and 57²/6 respectively.
    assert_eq!(h.otsu(), Ok(-3.5));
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
    assert_eq!(h.otsu(), Ok(2f64.powi(53)));
    assert_eq!(h.moments(), h.otsu());
    assert_eq!(h.quantile(1.), h.otsu());
    let extreme = HistogramView::explicit(&[-f64::MAX, f64::MAX], &[1, 1]).unwrap();
    assert_eq!(extreme.otsu(), Err(Overflow));
    assert_eq!(extreme.moments(), Err(Overflow));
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
    assert_eq!(h.otsu(), Ok(-0.5));
    assert_eq!(h.moments(), Ok(-0.5));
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
