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
        ImageView::new(&data[..2], [1, 1, 2]).unwrap(),
        ImageView::new(&data[2..], [1, 1, 3])
            .unwrap()
            .at([0, 0, 2])
            .unwrap(),
    ];
    let shape = [1, 1, 5];
    let win = Window::slabs(Shape::new(shape).unwrap(), 2, &parts).unwrap();
    let mut dst = [0i16; 5];
    maximum_into(win, [true; 3], ImageViewMut::new(&mut dst, shape).unwrap()).unwrap();
    assert_eq!(dst.as_slice(), row("maximum"));
    minimum_into(win, [true; 3], ImageViewMut::new(&mut dst, shape).unwrap()).unwrap();
    assert_eq!(dst.as_slice(), row("minimum"));
    correlate_wide_into(
        win,
        ImageView::new(&[0f32, 1., 2.], [1, 1, 3]).unwrap(),
        ImageViewMut::new(&mut dst, shape).unwrap(),
    )
    .unwrap();
    assert_eq!(dst.as_slice(), row("correlation"));
    let mut mask = [0; 5];
    threshold_window_into(
        win,
        6,
        Comparison::GreaterOrEqual,
        ImageViewMut::new(&mut mask, shape).unwrap(),
    )
    .unwrap();
    assert_eq!(mask.map(i16::from).as_slice(), row("inclusive"));
}

#[test]
fn wide_correlation_crosses_blocks_and_preserves_partial_rows() {
    let src = (0..140).map(|i| u32::MAX - 300 + i).collect::<Vec<_>>();
    let mut dst = [0; 134];
    correlate_wide_into(
        Window::whole(&src, [1, 1, 140]).unwrap(),
        ImageView::new(&[0.5f32, 0., 0.5], [1, 1, 3]).unwrap(),
        ImageViewMut::new(&mut dst, [1, 1, 134])
            .unwrap()
            .at([0, 0, 3])
            .unwrap(),
    )
    .unwrap();
    assert_eq!(&dst[..], &src[3..137]);
}
