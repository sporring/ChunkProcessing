use chunkprocessing::{resampling::*, statistics::HistogramView, *};

#[path = "../../../tests/support/views.rs"]
mod views;
use views::{line, line_mut};
#[test]
fn exact_windows_and_classification() {
    let b = 1u64 << 53;
    let a = [b + 1, b];
    let last = [u64::MAX];
    let parts = [
        View::new(&a, Shape::new([1, 1, 2]).unwrap()).unwrap(),
        View::new(&last, Shape::new([1, 1, 1]).unwrap())
            .unwrap()
            .at([0, 0, 2])
            .unwrap(),
    ];
    let dims = Shape::new([1, 1, 3]).unwrap();
    let src = Window::slabs(dims, 2, &parts).unwrap();
    let mut dst = [0; 3];
    maximum_windowed_into(src, [true; 3], ViewMut::new(&mut dst, dims).unwrap()).unwrap();
    assert_eq!(dst, [b + 1, u64::MAX, u64::MAX]);
    minimum_windowed_into(src, [true; 3], ViewMut::new(&mut dst, dims).unwrap()).unwrap();
    assert_eq!(dst, [b; 3]);
    median::median_with_boundary_windowed_into(
        src,
        1,
        Boundary::Reflect,
        &mut [0; 3],
        ViewMut::new(&mut dst, dims).unwrap(),
    )
    .unwrap();
    assert_eq!(dst, [b + 1, b + 1, u64::MAX]);
    let mut labels = [0u32; 3];
    assert_eq!(
        morphology::label_windowed_into(
            src,
            1,
            &mut [0; 3],
            ViewMut::new(&mut labels, src.shape()).unwrap()
        ),
        Ok(1)
    );
    assert_eq!(labels, [1; 3]);
    let mut d = [0.; 3];
    morphology::edt_with_workspace_into(
        View::new(&[i64::MIN, 0, i64::MAX], dims).unwrap(),
        &mut [[0.; 3]; 3],
        ViewMut::new(&mut d, dims).unwrap(),
    )
    .unwrap();
    assert_eq!(d, [1., 0., 1.]);
}

#[test]
fn exact_points() {
    let x = [0., f64::from_bits(0.5f64.to_bits() - 1), 0.5, 1., -0.01];
    let y = [0.; 5];
    let src = [i64::MIN, i64::MAX];
    let mut dst = [77; 5];
    let run = |op, points, dst: &mut [i64]| {
        resample_into(
            View::new(&src, Shape::new([1, 1, 2]).unwrap()).unwrap(),
            points,
            Options {
                interpolation: op,
                exterior: Exterior::Constant,
                fill: 0.,
            },
            ViewMut::new(dst, Shape::new([1, 1, 5]).unwrap()).unwrap(),
        )
    };
    let points = Mapping::Points(None, &y, &x);
    run(Interpolation::Linear, points, &mut dst).unwrap();
    assert_eq!(dst, [i64::MIN, -1024, -1, i64::MAX, 0]);
    run(Interpolation::Nearest, points, &mut dst).unwrap();
    assert_eq!(dst, [i64::MIN, i64::MIN, i64::MAX, i64::MAX, 0]);
    let old = dst;
    assert!(run(
        Interpolation::Nearest,
        Mapping::Zoom { grid: false },
        &mut dst
    )
    .is_err());
    assert!(run(
        Interpolation::Linear,
        Mapping::Points(None, &y, &[f64::NAN; 5]),
        &mut dst
    )
    .is_err());
    assert_eq!(dst, old);
}

#[test]
fn exact_sparse_replay() {
    let b = 1u64 << 53;
    let mut rank = [0; 2];
    let mut dst = [77; 3];
    for (i, x) in [b + 1, b, b + 1].iter().enumerate() {
        HistogramView::explicit(&[b, b + 1], &[2, 2])
            .and_then(|hist| {
                hist.equalize_keys_into(
                    line(&[*x]),
                    &[0, 2, 4],
                    &mut rank,
                    line_mut(&mut dst[i..i + 1]),
                )
            })
            .unwrap();
    }
    assert_eq!(dst, [b + 1, b, b + 1]);
    assert_eq!(rank, [1, 0]);
    for keys in [[b, b], [b + 1, b]] {
        assert!(HistogramView::explicit(&keys, &[2, 2])
            .and_then(|hist| hist.equalize_keys_into(
                line(&[b; 3]),
                &[0, 2, 4],
                &mut rank,
                line_mut(&mut dst)
            ))
            .is_err());
        assert_eq!(rank, [1, 0]);
        assert_eq!(dst, [b + 1, b, b + 1]);
    }
    let mut signed = [0; 3];
    let ends = [i64::MIN, i64::MAX];
    HistogramView::explicit(&ends, &[1, 1])
        .and_then(|hist| {
            hist.equalize_keys_into(
                line(&[ends[0], 0, ends[1]]),
                &[0, 1, 2],
                &mut [0; 2],
                line_mut(&mut signed),
            )
        })
        .unwrap();
    assert_eq!(signed, [-(1 << 62), 0, (1 << 62) - 1]);
    let u = u64::MAX;
    let mut very_large = [u - 2, 0];
    HistogramView::explicit(&[0, u], &[u - 1, 1])
        .and_then(|hist| {
            hist.equalize_keys_into(
                line(&[0, 1, u]),
                &[0, u - 1, u],
                &mut very_large,
                line_mut(&mut dst),
            )
        })
        .unwrap();
    assert_eq!(dst, [u - 1, 1 << 63, u - 1]);
    assert_eq!(very_large, [0, 0]);
    HistogramView::explicit(&[1i64, 2, 3], &[1, 0, 1])
        .and_then(|hist| {
            hist.equalize_keys_into(
                line(&[1, 2, 3]),
                &[0, 1, 1, 2],
                &mut [0; 3],
                line_mut(&mut signed),
            )
        })
        .unwrap();
    assert_eq!(signed, [2, 2, 2]);
}

#[test]
fn keep_direct_float32_rounding_witnesses_distinct() {
    // These are host conversion probes. The image kernels preserve the integer.
    let s = (1i64 << 62) + (1i64 << 38) + 1;
    let u = (1u64 << 63) + (1u64 << 39) + 1;
    for x in [s, -s] {
        assert_eq!(
            (x as f32) as i64,
            x.signum() * ((1i64 << 62) + (1i64 << 39))
        );
        assert_ne!(x as f32, x as f64 as f32);
    }
    assert_eq!((u as f32) as u64, (1u64 << 63) + (1u64 << 40));
    assert_ne!(u as f32, u as f64 as f32);
    let mut dst = [0; 2];
    View::new(&[u - 1, u], Shape::new([2]).unwrap())
        .unwrap()
        .compare_into(
            u,
            Comparison::GreaterOrEqual,
            ViewMut::new(&mut dst, Shape::new([2]).unwrap()).unwrap(),
        )
        .unwrap();
    assert_eq!(dst, [0, 1]);
}

#[test]
fn singleton_and_invalid_sparse_state() {
    let v = u64::MAX;
    let mut rank = [0];
    let mut dst = [99; 3];
    for (p, r) in [([1, 1], 0), ([0, 0], 0), ([0, 2], 0), ([0, 1], 1)] {
        rank[0] = r;
        assert!(HistogramView::explicit(&[v], &[1])
            .and_then(|hist| hist.equalize_keys_into(
                line(&[1, 2, 3]),
                &p,
                &mut rank,
                line_mut(&mut dst)
            ))
            .is_err());
        assert_eq!(rank, [r]);
        assert_eq!(dst, [99; 3]);
    }
    rank.fill(0);
    HistogramView::explicit(&[v], &[1])
        .and_then(|hist| {
            hist.equalize_keys_into(line(&[0, v, 1]), &[0, 1], &mut rank, line_mut(&mut dst))
        })
        .unwrap();
    assert_eq!(dst, [v; 3]);
    assert_eq!(rank, [0]);
}
