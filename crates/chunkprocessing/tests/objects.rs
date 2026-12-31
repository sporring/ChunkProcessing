use chunkprocessing::{morphology::*, *};

#[test]
fn late_bridge_and_corner() {
    let a = [255, 0, 1, 0, 0, 0, 0, 1, 0];
    let b = [1, 0, 1, 0, 0, 0, 0, 0, 0];
    let c = [1, 1, 1, 0, 0, 0, 0, 0, 1];
    let parts: [_; 3] = std::array::from_fn(|i| {
        View::new([&a, &b, &c][i], Shape::new([1, 3, 3]).unwrap())
            .unwrap()
            .at([i as u64, 0, 0])
            .unwrap()
    });
    let shape = Shape::new([3; 3]).unwrap();
    let src = Window::slabs(shape, 0, &parts).unwrap();
    let mut dst = [77; 27];
    let mut work = [0; 15];
    assert_eq!(
        connected_components_windowed_into(
            src,
            &mut work[..14],
            ViewMut::new(&mut dst, src.shape()).unwrap()
        ),
        Err(ImageError::Workspace)
    );
    assert_eq!(dst, [77; 27]);
    assert_eq!(
        connected_components_windowed_into(
            src,
            &mut work,
            ViewMut::new(&mut dst, src.shape()).unwrap()
        )
        .unwrap(),
        3
    );
    assert_eq!(
        dst,
        [1, 0, 1, 0, 0, 0, 0, 2, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 3]
    );
    let mut output = [0; 27];
    remove_small_objects_windowed_into(src, 1, &mut dst, &mut work, &mut [0; 15], &mut output)
        .unwrap();
    assert_eq!((output[0], output[7], output[26]), (255, 0, 0));
    let mut solid = [1; 27];
    solid[13] = 0;
    for escape in [false, true] {
        if escape {
            solid[22] = 0;
        }
        fill_holes_windowed_into(
            Window::whole(&solid, Shape::new([3; 3]).unwrap()).unwrap(),
            2,
            7,
            &mut dst,
            &mut work,
            &mut [0; 15],
            &mut output,
        )
        .unwrap();
        assert_eq!(output[13], if escape { 0 } else { 7 });
    }
}
#[test]
fn distance_brute_force_and_slab_seams() {
    let shape = Shape::new([5, 3, 7]).unwrap();
    for kind in 0..4 {
        let a: Vec<u8> = (0..105)
            .map(|i| match kind {
                0 => 0,
                1 => 255,
                2 => u8::from(i == 52),
                _ => u8::from(i * 13 % 17 < 4),
            })
            .collect();
        let coords = |i: usize| [(i / 21) as i32, (i / 7 % 3) as i32, (i % 7) as i32];
        let parts: Vec<_> = a
            .as_chunks::<21>()
            .0
            .iter()
            .enumerate()
            .map(|(i, p)| {
                View::new(p, Shape::new([1, 3, 7]).unwrap())
                    .unwrap()
                    .at([i as u64, 0, 0])
                    .unwrap()
            })
            .collect();
        for r in 1..=4usize {
            let mut work = DistanceWorkspace::new(shape, 2, r).unwrap();
            let mut dst = [99.; 105];
            for z in (0usize..5).step_by(2) {
                let end = (z + 2).min(5);
                let src =
                    Window::slabs(shape, 0, &parts[z.saturating_sub(r)..(end + r).min(5)]).unwrap();
                work.signed_windowed_into(
                    src,
                    ViewMut::new(
                        &mut dst[21 * z..],
                        Shape::new([(end - z) as u64, 3, 7]).unwrap(),
                    )
                    .unwrap()
                    .at([z as u64, 0, 0])
                    .unwrap(),
                )
                .unwrap();
            }
            for (i, &v) in dst.iter().enumerate() {
                let p = coords(i);
                let mut d = if a[i] != 0 {
                    (p[0] + 1).min(5 - p[0]).pow(2)
                } else {
                    i32::MAX
                };
                for j in 0..a.len() {
                    if a[i] != a[j] {
                        d = d.min(
                            p.into_iter()
                                .zip(coords(j))
                                .map(|(u, v)| (u - v).pow(2))
                                .sum(),
                        );
                    }
                }
                if d >= (r * r) as i32 {
                    assert!(v.is_nan())
                } else {
                    assert_eq!(v, (d as f32).sqrt() * if a[i] != 0 { -1. } else { 1. });
                }
            }
        }
    }
}

#[test]
fn shared_reference_labels() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/label-bridge.json")).unwrap();
    let bytes: Vec<u8> = serde_json::from_value(fixture["mask"].clone()).unwrap();
    let expected: Vec<u32> = serde_json::from_value(fixture["labels"].clone()).unwrap();
    let dims: [u64; 3] = serde_json::from_value(fixture["shape_zyx"].clone()).unwrap();
    for depth in 1..=3 {
        let parts: Vec<_> = bytes
            .chunks(depth * 9)
            .enumerate()
            .map(|(i, s)| {
                View::new(s, Shape::new([(s.len() / 9) as u64, 3, 3]).unwrap())
                    .unwrap()
                    .at([(i * depth) as u64, 0, 0])
                    .unwrap()
            })
            .collect();
        let data = Window::slabs(Shape::new(dims).unwrap(), 0, &parts).unwrap();
        let mut labels = [0; 27];
        connected_components_windowed_into(
            data,
            &mut [0; 15],
            ViewMut::new(&mut labels, data.shape()).unwrap(),
        )
        .unwrap();
        assert_eq!(labels.as_slice(), expected);
    }
}

#[test]
fn object_filters_use_inclusive_limits_and_preserve_unselected_bytes() -> Result<(), ImageError> {
    let shape = Shape::new([3, 3, 4])?;
    let mut mask = [37u8; 36];
    mask[17] = 0;
    mask[18] = 0;
    mask[0] = 0;
    let src = View::new(&mask, shape)?;
    let mut out = [99; 37];
    fill_holes(src, 1, 4, ViewMut::new(&mut out, shape)?)?;
    assert_eq!(out[..36], mask);
    let mut expected = mask;
    expected[17..19].fill(4);
    fill_holes(src, 2, 4, ViewMut::new(&mut out, shape)?)?;
    assert_eq!(out[..36], expected);
    let mut labels = [91; 36];
    let mut parents = [92; 19];
    let mut sizes = [93; 19];
    out.fill(99);
    assert_eq!(
        fill_holes_with_workspace_into(
            src,
            2,
            0,
            &mut labels,
            &mut parents,
            &mut sizes,
            ViewMut::new(&mut out, shape)?
        ),
        Err(ImageError::Kernel)
    );
    assert_eq!(
        remove_small_objects(src, u32::MAX, ViewMut::new(&mut out, shape)?),
        Err(ImageError::Kernel)
    );
    assert_eq!(out, [99; 37]);
    assert_eq!(labels, [91; 36]);
    assert_eq!(parents, [92; 19]);
    assert_eq!(sizes, [93; 19]);
    fill_holes_with_workspace_into(
        src,
        2,
        4,
        &mut labels,
        &mut parents,
        &mut sizes,
        ViewMut::new(&mut out, shape)?,
    )?;
    assert_eq!(out[..36], expected);
    assert_eq!(out[36], 99);
    let line = Shape::new([1, 1, 4])?;
    let src = View::new(&[7, 0, 3, 5], line)?;
    for (limit, expected) in [(0, [7, 0, 3, 5]), (1, [0, 0, 3, 5]), (2, [0; 4])] {
        remove_small_objects(src, limit, ViewMut::new(&mut out, line)?)?;
        assert_eq!(out[..4], expected);
    }
    fill_holes(src, 1, 8, ViewMut::new(&mut out, line)?)?;
    assert_eq!(out[..4], [7, 0, 3, 5]);
    Ok(())
}
