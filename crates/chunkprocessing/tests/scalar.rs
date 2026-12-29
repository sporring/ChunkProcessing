use chunkprocessing::*;
use serde_json::Value;

#[test]
fn signed_windows_across_owner_boundaries() {
    let f: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/scalar-types.json")).unwrap();
    let row = |name: &str| {
        f[name]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap() as i16)
            .collect::<Vec<_>>()
    };
    let data = row("input");
    let parts = [
        View::new(&data[..2], Shape::new([1, 1, 2]).unwrap()).unwrap(),
        View::new(&data[2..], Shape::new([1, 1, 3]).unwrap())
            .unwrap()
            .at([0, 0, 2])
            .unwrap(),
    ];
    let shape = Shape::new([1, 1, 5]).unwrap();
    let win = Window::slabs(shape, 2, &parts).unwrap();
    let mut dst = [0i16; 5];
    maximum_windowed_into(win, [true; 3], ViewMut::new(&mut dst, shape).unwrap()).unwrap();
    assert_eq!(dst.as_slice(), row("maximum"));
    minimum_windowed_into(win, [true; 3], ViewMut::new(&mut dst, shape).unwrap()).unwrap();
    assert_eq!(dst.as_slice(), row("minimum"));
    correlate_wide_windowed_into(
        win,
        View::new(&[0f32, 1., 2.], Shape::new([1, 1, 3]).unwrap()).unwrap(),
        ViewMut::new(&mut dst, shape).unwrap(),
    )
    .unwrap();
    assert_eq!(dst.as_slice(), row("correlation"));
    let mut mask = [0; 5];
    threshold_windowed_into(
        win,
        6,
        Comparison::GreaterOrEqual,
        ViewMut::new(&mut mask, shape).unwrap(),
    )
    .unwrap();
    assert_eq!(mask.map(i16::from).as_slice(), row("inclusive"));
}

#[test]
fn wide_correlation_crosses_blocks_and_preserves_partial_rows() {
    let src = (0..140).map(|i| u32::MAX - 300 + i).collect::<Vec<_>>();
    let mut dst = [0; 134];
    correlate_wide_windowed_into(
        Window::whole(&src, Shape::new([1, 1, 140]).unwrap()).unwrap(),
        View::new(&[0.5f32, 0., 0.5], Shape::new([1, 1, 3]).unwrap()).unwrap(),
        ViewMut::new(&mut dst, Shape::new([1, 1, 134]).unwrap())
            .unwrap()
            .at([0, 0, 3])
            .unwrap(),
    )
    .unwrap();
    assert_eq!(&dst[..], &src[3..137]);
}

#[test]
fn wide_correlation_fuses_before_the_typed_store() {
    // (1+2^-27)(1-2^-27) - 1 = -2^-54. Split products lose the residual.
    let e = 2f64.powi(-27);
    let mut out = [0.; 3];
    correlate_wide_windowed_into(
        Window::whole(&[1., 1. + e, 0.], Shape::new([1, 1, 3]).unwrap()).unwrap(),
        View::new(&[-1., 1. - e, 0.], Shape::new([1, 1, 3]).unwrap()).unwrap(),
        ViewMut::new(&mut out, Shape::new([1, 1, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(out[1], -e * e);

    // In binary64 the second integer product alone loses its low bit.
    let w = 8_388_609f32;
    let input = [1i32 << 30, (1 << 30) + 1, 0];
    let mut ints = [0; 3];
    correlate_wide_windowed_into(
        Window::whole(&input, Shape::new([1, 1, 3]).unwrap()).unwrap(),
        View::new(&[-w, w, 0.], Shape::new([1, 1, 3]).unwrap()).unwrap(),
        ViewMut::new(&mut ints, Shape::new([1, 1, 3]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(ints[1], 8_388_609);
}

#[test]
fn wide_fma_respects_partial_rows_and_x_seams() {
    for w in [1usize, 2, 3, 7, 63, 64, 65, 66, 97, 135] {
        let shape = [2, 3, w as u64];
        let flat: Vec<_> = (0..6 * w).map(|i| (i % 37) as f64 / 19. - 0.3).collect();
        let tile = 5usize;
        let mut views = Vec::new();
        for x in (0..w).step_by(tile) {
            views.push(
                View::strided(
                    &flat[x..],
                    Shape::new([2, 3, (w - x).min(tile) as u64]).unwrap(),
                    [3 * w, w, 1],
                )
                .unwrap()
                .at([0, 0, x as u64])
                .unwrap(),
            );
        }
        let grid = Window::grid(
            Shape::new(shape).unwrap(),
            Shape::new([2, 3, tile as u64]).unwrap(),
            &views,
        )
        .unwrap();
        for kw in [1usize, 3, 7, 9] {
            let kernel: Vec<_> = (0..3 * 3 * kw).map(|i| (i % 7) as f64 / 9. - 0.3).collect();
            for x0 in [0, w / 3] {
                let width = w - 2 * x0;
                let mut expected = vec![0.; width];
                for (p, v) in expected.iter_mut().enumerate() {
                    for (i, &k) in kernel.iter().enumerate() {
                        let z = (i / (3 * kw)).wrapping_sub(1);
                        let x = (x0 + p + i % kw).wrapping_sub(kw / 2);
                        if z < 2 && x < w {
                            *v = flat[(z * 3 + i / kw % 3) * w + x].mul_add(k, *v);
                        }
                    }
                }
                for src in [
                    Window::whole(&flat, Shape::new(shape).unwrap()).unwrap(),
                    grid,
                ] {
                    let mut out = vec![77.; width + 2];
                    correlate_wide_windowed_into(
                        src,
                        View::new(&kernel, Shape::new([3, 3, kw as u64]).unwrap()).unwrap(),
                        ViewMut::new(
                            &mut out[1..=width],
                            Shape::new([1, 1, width as u64]).unwrap(),
                        )
                        .unwrap()
                        .at([0, 1, x0 as u64])
                        .unwrap(),
                    )
                    .unwrap();
                    assert_eq!(&out[1..=width], expected);
                    assert_eq!((out[0], out[width + 1]), (77., 77.));
                }
            }
        }
    }
}
