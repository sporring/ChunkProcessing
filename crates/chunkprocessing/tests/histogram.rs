use chunkprocessing::{
    statistics::{Bins, HistogramView},
    ImageError::*,
    Shape, View, ViewMut,
};
#[path = "../../../tests/support/allocations.rs"]
mod allocations;

#[path = "../../../tests/support/views.rs"]
mod views;
use views::{line, line_mut};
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
        assert_eq!(h.mean(), Ok(0.5));
        assert_eq!(h.var(), Ok(0.75));
        assert_eq!(h.std(), Ok(0.75f64.sqrt()));
        assert!((h.skew().unwrap() - 2. / 3f64.sqrt()).abs() < 1e-12);
        assert!((h.kurt().unwrap() - 7. / 3.).abs() < 1e-12);
        assert_eq!(before, allocations::count());
        let mut calls = 0;
        let mut get = || {
            calls += 1;
            h
        };
        assert_eq!(get().var(), Ok(0.75));
        assert_eq!(calls, 1);
    }
}

#[test]
fn histogram_moment_bounds_and_precision() {
    let h = HistogramView::integer(7, &[u64::MAX]).unwrap();
    assert_eq!(h.mean(), Ok(7.));
    assert_eq!(h.var(), Ok(0.));
    assert_eq!(h.std(), Ok(0.));
    assert_eq!(h.skew(), Err(Kernel));
    assert_eq!(h.kurt(), Err(Kernel));
    assert_eq!(h.moment(0, f64::NAN), Err(Kernel));
    assert_eq!(h.moment(2, f64::INFINITY), Err(Kernel));
    assert_eq!(h.moment(1024, 0.), Err(Overflow));
    let offset = HistogramView::integer((1 << 53) - 1, &[1, 1]).unwrap();
    assert_eq!(offset.var(), Ok(0.25));
    assert_eq!(offset.skew(), Ok(0.));
    assert_eq!(offset.kurt(), Ok(1.));
    for scale in [1e-140, 1e140] {
        let h = HistogramView::uniform(-scale, 2. * scale, &[1, 1]).unwrap();
        assert_eq!(h.skew(), Ok(0.));
        assert!((h.kurt().unwrap() - 1.).abs() < 1e-12);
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
        h.equalize_bins_into(
            line(&[-2., -0.1, 0., 0.9, 1., 2.]),
            &prefix,
            &mut rank,
            line_mut(&mut dst),
        )?;
        assert_eq!(dst, [-0.75, -0.75, -0.25, 0.25, 0.75, 0.75]);
        assert_eq!(rank, [0; 3]);
    }
    let h = HistogramView::uniform(0.1, 0.1, &[1; 4])?;
    let mut p = [0; 5];
    let mut r = [0; 4];
    h.prepare_equalization(&mut p, &mut r)?;
    let mut dst = [0.; 2];
    let edge = 0.1 + 2. * 0.1_f64;
    h.equalize_bins_into(
        line(&[edge.next_down(), edge]),
        &p,
        &mut r,
        line_mut(&mut dst),
    )?;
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
        .equalize_dense_into(line(&[0]), &p, &mut r, line_mut(&mut dst))
        .is_err());
    let mut eq = unsigned.equalizer([0., 100.])?;
    assert!(eq.apply(line(&[0]), line_mut(&mut dst)).is_err());
    assert_eq!(dst, [31]);
    assert_eq!(r, [0; 256]);
    assert!(HistogramView::dense::<i16>(&counts).is_err());
    Ok(())
}

#[test]
fn view_counts_only_active_samples_and_accumulates_across_tiles() {
    let shape = Shape::new([2, 3]).unwrap();
    let dense = View::new(&[0u8, 1, 1, 2, 1, 2, 99], shape)
        .unwrap()
        .at([7, 13])
        .unwrap();
    let pitched = View::strided(&[0u8, 1, 1, 99, 99, 2, 1, 2, 99], shape, [5, 1])
        .unwrap()
        .at([9, 13])
        .unwrap();
    let mut bins = [71; 256];
    let mut expected = [0; 256];
    expected[..3].copy_from_slice(&[1, 3, 2]);
    for view in [dense, pitched] {
        let before = allocations::count();
        view.histogram_into(&mut bins).unwrap();
        assert_eq!(bins, expected);
        view.accumulate_histogram_into(&mut bins).unwrap();
        assert_eq!(bins, expected.map(|n| 2 * n));
        assert_eq!(allocations::count(), before);
        let mut bad = [6; 255];
        assert_eq!(view.histogram_into(&mut bad), Err(Buffer));
        assert_eq!(bad, [6; 255]);
        bins[2] = u64::MAX;
        assert_eq!(view.accumulate_histogram_into(&mut bins), Err(Overflow));
    }
}

#[test]
fn view_histograms_cover_signed_and_wide_samples_and_outer_gaps() {
    let mut bins = vec![0; 65536];
    let v = View::new(&[i16::MIN, -1, 0, i16::MAX], Shape::new([4]).unwrap()).unwrap();
    v.histogram_into(&mut bins).unwrap();
    for i in [0, 32767, 32768, 65535] {
        assert_eq!(bins[i], 1);
    }
    let mut data = [99u16; 30];
    for i in [0, 3, 7, 10, 16, 19, 23, 26] {
        data[i] = 65535;
    }
    let v = View::strided(&data, Shape::new([2, 2, 2, 1]).unwrap(), [16, 7, 3, 1])
        .unwrap()
        .at([8, 2, 4, 10])
        .unwrap();
    v.histogram_into(&mut bins).unwrap();
    assert_eq!(bins[65535], 8);
    assert_eq!(bins.iter().sum::<u64>(), 8);
    let shape = Shape::new([2, 1, 2]).unwrap();
    let v = View::strided(&[-128i8, 0, 9, 127, -128], shape, [3, 2, 1]).unwrap();
    v.histogram_into(&mut bins[..256]).unwrap();
    assert_eq!((bins[0], bins[128], bins[255]), (2, 1, 1));
    assert_eq!(bins[65535], 8);
}

#[test]
fn binned_view_checks_edges_before_writing_and_skips_padding() {
    let data = [-1., f64::NAN, 4., 99., f64::INFINITY, 5., 8., 99.];
    let v = View::strided(&data, Shape::new([2, 3]).unwrap(), [4, 1]).unwrap();
    let mut bins = [42; 3];
    let before = allocations::count();
    assert_eq!(v.binned_into(&[0., 2., 2.], &mut bins), Err(Kernel));
    assert_eq!(v.accumulate_binned_into(&[0.], &mut bins), Err(Buffer));
    assert_eq!(bins, [42; 3]);
    v.binned_into(&[0., 4., 5.], &mut bins).unwrap();
    assert_eq!(bins, [1, 1, 2]);
    v.accumulate_binned_into(&[0., 4., 5.], &mut bins).unwrap();
    assert_eq!(bins, [2, 2, 4]);
    bins[2] = u64::MAX;
    assert_eq!(
        v.accumulate_binned_into(&[0., 4., 5.], &mut bins),
        Err(Overflow)
    );
    assert_eq!(allocations::count(), before);
}

#[test]
fn equalization_walks_active_rows_in_order() -> Result<(), chunkprocessing::ImageError> {
    let shape = Shape::new([2, 2])?;
    let src = View::strided(&[0u8, 1, 77, 0, 1, 77], shape, [3, 1])?.at([4, 8])?;
    let mut counts = [0; 256];
    src.histogram_into(&mut counts)?;
    let h = HistogramView::dense::<u8>(&counts)?;
    let (mut prefix, mut rank) = ([0; 257], [0; 256]);
    h.prepare_equalization(&mut prefix, &mut rank)?;
    let mut eq = h.equalizer([0., 255.])?;
    let mut out = [42; 7];
    let wrong = Shape::new([1, 4])?;
    for op in 0..3 {
        for size in [wrong, shape] {
            out.fill(42);
            let dst = ViewMut::strided(&mut out, size, [4, 1])?.at([14, 3])?;
            let before = allocations::count();
            let result = match op {
                0 => h.equalize_dense_into(src, &prefix, &mut rank, dst),
                1 => HistogramView::equalize_prepared_dense_into(src, &prefix, &mut rank, dst),
                _ => eq.apply(src, dst),
            };
            assert_eq!(before, allocations::count());
            if size == wrong {
                assert_eq!(result, Err(Layout));
                assert_eq!(out, [42; 7]);
            } else {
                result?;
                assert_eq!(out, [32, 159, 42, 42, 96, 223, 42]);
            }
            assert_eq!(rank, [0; 256]);
        }
    }
    Ok(())
}

#[test]
fn binned_and_sparse_views_preserve_rank_across_planes() -> Result<(), chunkprocessing::ImageError>
{
    let h = HistogramView::explicit(&[0., 10.], &[2, 2])?;
    let (mut p, mut r) = ([0; 3], [0; 2]);
    let shape = Shape::new([2, 1, 2])?;
    let src = View::strided(&[0., 5., 10., 0., 10.], shape, [3, 2, 1])?;
    for sparse in [false, true] {
        h.prepare_equalization(&mut p, &mut r)?;
        let mut out = [-1.; 7];
        let dst = ViewMut::strided(&mut out, shape, [4, 2, 1])?;
        let before = allocations::count();
        if sparse {
            h.equalize_keys_into(src, &p, &mut r, dst)?;
            assert_eq!(out, [1.25, 5., -1., -1., 3.75, 6.25, -1.]);
            assert_eq!(r, [0, 1]);
        } else {
            h.equalize_bins_into(src, &p, &mut r, dst)?;
            assert_eq!(out, [1.25, 3.75, -1., -1., 1.25, 6.25, -1.]);
            assert_eq!(r, [1, 1]);
        }
        assert_eq!(before, allocations::count());
    }
    Ok(())
}
