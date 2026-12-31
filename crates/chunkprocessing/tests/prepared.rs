use chunkprocessing::statistics::HistogramView;

#[path = "../../../tests/support/views.rs"]
mod views;
use views::{line, line_mut};

macro_rules! check_stream {
    ($t:ty) => {{
        let bins = 1usize << <$t>::BITS;
        let mut counts = vec![0u64; bins];
        for i in (0..bins).step_by(13) {
            counts[i] = (i % 7 + 1) as u64;
        }
        counts[0] = 3;
        counts[bins - 1] = 2;
        let mut prefix = vec![0; bins + 1];
        let mut rank = vec![0; bins];
        for extreme in [false, true] {
            if extreme {
                counts.fill(0);
                counts[0] = u64::MAX - 2;
                counts[bins - 1] = 2;
            }
            let h = HistogramView::dense::<$t>(&counts).unwrap();
            h.prepare_equalization(&mut prefix, &mut rank).unwrap();
            if extreme {
                rank[0] = counts[0] - 1;
            }
            let mut reference_rank = rank.clone();
            for n in [
                0, 1, 16, 64, 257, 1024, 4096, 8191, 8192, 8193, 65536, 262144,
            ] {
                let src: Vec<$t> = (0..n)
                    .map(|i| match i % 7 {
                        0..=2 => <$t>::MIN,
                        3 => <$t>::MAX,
                        _ => (i * 197) as $t,
                    })
                    .collect();
                let mut expected = vec![0; n];
                if src.is_empty() {
                    // Views have positive extents. Empty spans are tested at the ABI.
                    assert_eq!(
                        chunkprocessing::Shape::new([n as u64]),
                        Err(chunkprocessing::ImageError::Extent)
                    );
                    assert_eq!(rank, reference_rank);
                    continue;
                }
                h.equalize_dense_into(
                    line(&src),
                    &prefix,
                    &mut reference_rank,
                    line_mut(&mut expected),
                )
                .unwrap();
                let mut actual = vec![7; n + 2];
                let mut start = 0;
                for size in [0, 1, 13, 257, 8191, 5, 8193, 113].into_iter().cycle() {
                    let end = (start + size).min(n);
                    if start == end {
                        continue;
                    }
                    HistogramView::equalize_prepared_dense_into(
                        line(&src[start..end]),
                        &prefix,
                        &mut rank,
                        line_mut(&mut actual[start + 1..end + 1]),
                    )
                    .unwrap();
                    start = end;
                    if start == n {
                        break;
                    }
                }
                assert_eq!(&actual[1..=n], expected);
                assert_eq!((actual[0], actual[n + 1]), (7, 7));
                assert_eq!(rank, reference_rank);
            }
        }
    }};
}

#[test]
fn prepared_matches_all_dense_types_and_partitions() {
    check_stream!(i16);
    check_stream!(u16);
    check_stream!(i8);
    check_stream!(u8);
}

#[test]
fn reject_invalid_accessed_state_only() {
    let mut prefix = [2; 257];
    prefix[0] = 0;
    prefix[256] = 3;
    let mut rank = [0; 256];
    let mut dst = [7; 4];
    HistogramView::equalize_prepared_dense_into(
        line(&[0u8, 0, 0, 1]),
        &prefix,
        &mut rank,
        line_mut(&mut dst),
    )
    .unwrap();
    assert_eq!(dst, [42, 128, 42, 170]);
    assert_eq!(rank[0], 1);
    let base = prefix;
    for (i, v) in [(0, 1), (256, 0), (1, 4), (2, 1)] {
        let mut bad = base;
        bad[i] = v;
        assert!(HistogramView::equalize_prepared_dense_into(
            line(&[1u8]),
            &bad,
            &mut rank,
            line_mut(&mut dst[..1])
        )
        .is_err());
    }
    assert!(HistogramView::equalize_prepared_dense_into(
        line(&[0u8]),
        &base[..256],
        &mut rank,
        line_mut(&mut dst[..1])
    )
    .is_err());
    assert!(HistogramView::equalize_prepared_dense_into(
        line(&[0u8]),
        &base,
        &mut rank[..255],
        line_mut(&mut dst[..1])
    )
    .is_err());
    assert!(HistogramView::equalize_prepared_dense_into(
        line(&[0u8]),
        &base,
        &mut rank,
        line_mut(&mut dst)
    )
    .is_err());
    prefix[50] = 99;
    rank[99] = 1;
    HistogramView::equalize_prepared_dense_into(
        line(&[0u8]),
        &prefix,
        &mut rank,
        line_mut(&mut dst[..1]),
    )
    .unwrap();
    assert!(HistogramView::equalize_prepared_dense_into(
        line(&[99u8]),
        &prefix,
        &mut rank,
        line_mut(&mut dst[..1])
    )
    .is_err());
    rank[0] = 2;
    assert!(HistogramView::equalize_prepared_dense_into(
        line(&[0u8]),
        &base,
        &mut rank,
        line_mut(&mut dst[..1])
    )
    .is_err());
    rank[0] = 0;
    dst.fill(9);
    assert!(HistogramView::equalize_prepared_dense_into(
        line(&[0u8, 99, 1, 0]),
        &base,
        &mut rank,
        line_mut(&mut dst)
    )
    .is_err());
    assert_eq!(rank[0], 1);
    assert_eq!(dst, [42, 9, 9, 9]);
}
