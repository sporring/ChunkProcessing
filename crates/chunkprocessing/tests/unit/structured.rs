use super::*;

thread_local! {
    pub(super) static FIRST_PIXELS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[test]
fn sparse_rows_do_not_evict_each_other_between_x_blocks() {
    for w in [64, 65, 257, 1024, 4096] {
        let shape = [2, 7, w];
        let src: Vec<_> = (0..14 * w).map(|p| (p * 7 % 200 + 10) as u8).collect();
        for operation in [Opening, Closing, WhiteTophat, BlackTophat] {
            let plan = Neighborhood {
                offsets: &[[0, -1, 0], [0, 1, 0]],
                mode: Mode::Nearest,
                cval: 0,
            };
            assert_eq!(
                plan.structured_workspace_len(
                    operation,
                    Shape::new(shape.map(|n| n as u64)).unwrap()
                )
                .unwrap(),
                2 * w
            );
            // Complete first pass, then independent reversed spatial offsets.
            let opening = matches!(operation, Opening | WhiteTophat);
            let above = |p: usize| if (p / w).is_multiple_of(7) { p } else { p - w };
            let below = |p: usize| if p / w % 7 == 6 { p } else { p + w };
            let pass = |image: &[i16], dilate: bool| -> Vec<i16> {
                (0..image.len())
                    .map(|p| {
                        if dilate {
                            (image[below(p)] + 1).max(image[above(p)] + 3)
                        } else {
                            (image[above(p)] - 1).min(image[below(p)] - 3)
                        }
                    })
                    .collect()
            };
            let input: Vec<_> = src.iter().copied().map(i16::from).collect();
            let filtered = pass(&pass(&input, !opening), opening);
            for wide in [false, true] {
                let mut out = vec![0; src.len()];
                FIRST_PIXELS.set(0);
                if wide {
                    plan.structured_wide(
                        View::new(&src, shape.map(|n| n as u64)).unwrap(),
                        operation,
                        &[1, 3],
                        &mut vec![0; 2 * w],
                        ViewMut::new(&mut out, shape.map(|n| n as u64)).unwrap(),
                    )
                    .unwrap();
                } else {
                    plan.structured(
                        View::new(&src, shape.map(|n| n as u64)).unwrap(),
                        operation,
                        &[1., 3.],
                        &mut vec![0; 2 * w],
                        ViewMut::new(&mut out, shape.map(|n| n as u64)).unwrap(),
                    )
                    .unwrap();
                }
                for ((&x, &f), v) in input.iter().zip(&filtered).zip(out) {
                    let expected = match operation {
                        WhiteTophat => x - f,
                        BlackTophat => f - x,
                        _ => f,
                    };
                    assert_eq!(
                        v,
                        if wide {
                            expected.clamp(0, 255) as u8
                        } else {
                            expected as u8
                        }
                    );
                }
                let pixels = FIRST_PIXELS.get();
                if wide && operation == Opening {
                    eprintln!(
                        "width {w}, first-pass pixels {pixels}, full rows {}",
                        pixels / w
                    );
                }
                assert!(pixels <= 28 * w, "width {w} built {} full rows", pixels / w);
            }
        }
    }
}

#[test]
fn full_support_on_two_rows_has_only_one_scratch_row() {
    // All physical rows are needed. Repeating the same vote with another
    // X shift should neither evict the resident row nor lose typed wrapping.
    for w in [65, 257, 1024] {
        let shape = [1, 2, w];
        let src: Vec<_> = (0..2 * w).map(|i| (i * 53) as u8).collect();
        let offsets = [[0, 0, 0], [0, 1, -1], [0, 1, 2]];
        let heights = [2, 19, -3];
        let plan = Neighborhood {
            offsets: &offsets,
            mode: Mode::Wrap,
            cval: 0,
        };
        let mut out = vec![0; 2 * w];
        assert_eq!(
            plan.structured_workspace_len(Opening, Shape::new(shape.map(|n| n as u64)).unwrap())
                .unwrap(),
            w
        );
        for wide in [false, true] {
            FIRST_PIXELS.set(0);
            if wide {
                plan.structured_wide(
                    View::new(&src, shape.map(|n| n as u64)).unwrap(),
                    Opening,
                    &heights,
                    &mut vec![0; w],
                    ViewMut::new(&mut out, shape.map(|n| n as u64)).unwrap(),
                )
                .unwrap();
            } else {
                plan.structured(
                    View::new(&src, shape.map(|n| n as u64)).unwrap(),
                    Opening,
                    &heights.map(|x| x as f64),
                    &mut vec![0; w],
                    ViewMut::new(&mut out, shape.map(|n| n as u64)).unwrap(),
                )
                .unwrap();
            }
            let at = |y: usize, x: usize| (y % 2) * w + x % w;
            let erosion = |y, x| {
                let v = (i64::from(src[at(y, x)]) - 2)
                    .min(i64::from(src[at(y + 1, x + w - 1)]) - 19)
                    .min(i64::from(src[at(y + 1, x + 2)]) + 3);
                if wide {
                    v
                } else {
                    i64::from(v as u8)
                }
            };
            for y in 0..2 {
                for x in 0..w {
                    let v = (erosion(y, x) + 2)
                        .max(erosion(y + 1, x + 1) + 19)
                        .max(erosion(y + 1, x + w - 2) - 3);
                    assert_eq!(
                        out[at(y, x)],
                        if wide { v.clamp(0, 255) as u8 } else { v as u8 }
                    );
                }
            }
            // One resident row plus at most two input blocks per shifted
            // vote, allowing a third when wrapping across a partial tail.
            assert!(FIRST_PIXELS.get() <= 2 * (w + 6 * w.div_ceil(64) * 64));
        }
    }
}

#[test]
fn shifted_votes_share_adjacent_blocks_of_the_extra_row() {
    let offsets: Vec<_> = (-1..=1)
        .flat_map(|y| (-15..=15).map(move |x| [0, y, x]))
        .collect();
    let plan = Neighborhood {
        offsets: &offsets,
        mode: Mode::Wrap,
        cval: 0u16,
    };
    let shape = [1, 2, 1024];
    let mut dst = [0; 2048];
    let heights: Vec<_> = (0..93).map(|h| h - 46).collect();
    FIRST_PIXELS.set(0);
    plan.structured_wide(
        View::new(&[100; 2048], shape.map(|n| n as u64)).unwrap(),
        Opening,
        &heights,
        &mut [0; 1024],
        ViewMut::new(&mut dst, shape.map(|n| n as u64)).unwrap(),
    )
    .unwrap();
    // A constant loses the maximum height during erosion and regains it in dilation.
    assert_eq!(dst, [100; 2048]);
    let pixels = FIRST_PIXELS.get();
    eprintln!("full 3 × 31 support, first-pass pixels {pixels}");
    assert!(
        pixels <= 4 * dst.len(),
        "evaluated {pixels} first-pass pixels"
    );
}

#[test]
fn dense_cube_reuses_reflected_rows_on_two_planes() {
    let offsets: Vec<_> = (-1..=1)
        .flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [z, y, x])))
        .collect();
    let plan = Neighborhood {
        offsets: &offsets,
        mode: Mode::Reflect,
        cval: 0f32,
    };
    let shape = [2, 11, 257];
    let mut dst = vec![0.; shape.iter().product()];
    let heights: Vec<_> = (0..27).map(|h| f64::from(h) / 4.).collect();
    FIRST_PIXELS.set(0);
    plan.structured(
        View::new(&vec![42.; dst.len()], shape.map(|n| n as u64)).unwrap(),
        Opening,
        &heights,
        &mut vec![
            0.;
            plan.structured_workspace_len(
                Opening,
                Shape::new(shape.map(|n| n as u64)).unwrap()
            )
            .unwrap()
        ],
        ViewMut::new(&mut dst, shape.map(|n| n as u64)).unwrap(),
    )
    .unwrap();
    assert!(dst.iter().all(|&x| x == 42.));
    assert!(FIRST_PIXELS.get() <= 6 * dst.len());
}
