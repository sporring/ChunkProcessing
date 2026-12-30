use chunkprocessing::*;
use serde_json::{from_str, from_value, Value};

#[test]
fn touching_regions_share_no_samples() -> Result<(), ImageError> {
    let shape = Shape::new([2; 3])?;
    let center = Region::new([2; 3], shape)?;
    assert_eq!(center.end(), [4; 3]);
    // All six faces, twelve edges and eight corners of the central box.
    for z in [0, 2, 4] {
        for y in [0, 2, 4] {
            for x in [0, 2, 4] {
                let neighbor = Region::new([z, y, x], shape)?;
                if neighbor != center {
                    assert_eq!(center.intersection(neighbor), None);
                    assert_eq!(neighbor.intersection(center), None);
                }
            }
        }
    }
    let overlapping = Region::new([3; 3], shape)?;
    let voxel = Region::new([3; 3], Shape::new([1; 3])?)?;
    assert_eq!(center.intersection(overlapping), Some(voxel));
    assert_eq!(overlapping.intersection(center), Some(voxel));
    Ok(())
}

#[test]
fn geometry_and_borders_do_not_require_the_domain_to_fit_in_memory() {
    assert!(Shape::new([]).is_err());
    assert!(Shape::new([1; 5]).is_err());
    assert!(Shape::new([1, 0]).is_err());
    let m = u64::MAX;
    let domain = Shape::new([m, 10]).unwrap();
    assert!(domain.elements().is_err());
    assert!(Region::new([m - 1], Shape::new([2]).unwrap()).is_err());
    let a = Region::new([m - 5, 1], Shape::new([4, 3]).unwrap()).unwrap();
    let b = Region::new([m - 3, 2], Shape::new([3, 4]).unwrap()).unwrap();
    assert_eq!(
        a.intersection(b),
        Some(Region::new([m - 3, 2], Shape::new([2, 2]).unwrap()).unwrap())
    );
    assert_eq!(
        a.intersection(Region::new([m - 1, 1], Shape::new([1, 1]).unwrap()).unwrap()),
        None
    );
    let halo = Halo::new([2, 4], [5, 1]);
    let expanded = a.expand(halo, domain).unwrap();
    assert_eq!(expanded.origin(), [m - 7, 0]);
    assert_eq!(expanded.end(), [m, 5]);
    assert_eq!(expanded.shape().elements().unwrap(), 35);
    assert!(a.expand(halo, Shape::new([3, 5]).unwrap()).is_err());
    assert_eq!(
        (-5..=7)
            .map(|p| Boundary::<f64>::Reflect.map(p, 3).unwrap())
            .collect::<Vec<_>>(),
        [1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1]
    );
    assert_eq!(Boundary::<f64>::Reflect.map(i128::MIN, 1), Some(0));
    assert_eq!(Boundary::<f64>::Reflect.map(m as i128, m), Some(m - 1));
    assert_eq!(Boundary::<f64>::Reflect.map(0, 0), None);
    assert_eq!(Boundary::<f64>::default().map(-1, 4), None);
    assert_eq!(Boundary::<f64>::default().map(4, 4), None);
    assert_eq!(Boundary::<f64>::default().map(3, 4), Some(3));
}

#[test]
fn checked_storage_and_regions() {
    assert!(View::new(&[1, 2], Shape::new([1, 3]).unwrap()).is_err());
    assert!(View::new(&[1u16], Shape::new([u64::MAX, 2]).unwrap()).is_err());
    assert!(View::strided(&[0; 8], Shape::new([2, 3]).unwrap(), [2, 1]).is_err());
    assert!(View::strided(&[0; 8], Shape::new([2, 2]).unwrap(), [4, 2]).is_err());
    assert!(
        ViewMut::strided(&mut [0u16; 8], Shape::new([2, 3]).unwrap(), [usize::MAX, 1]).is_err()
    );
    assert!(ViewMut::strided(&mut [0u16; 7], Shape::new([2, 3]).unwrap(), [5, 1]).is_err());
    assert!(View::new(&[1], Shape::new([1]).unwrap())
        .unwrap()
        .at([u64::MAX])
        .is_err());
    let pixels = [12u16, 14, 16, 88, 88, 20, 22, 24, 88, 88];
    let view = View::strided(&pixels, Shape::new([2, 3]).unwrap(), [5, 1])
        .unwrap()
        .at([5, 1])
        .unwrap();
    assert_eq!(view.region().end(), [7, 4]);
    assert!(Window::singleton(Shape::new([6, 4]).unwrap(), view).is_err());
    let win = Window::singleton(Shape::new([8, 5]).unwrap(), view).unwrap();
    assert_eq!(win.region(), view.region());
    assert_eq!(win.shape().extents(), [8, 5]);
    assert_eq!(win.row_from([6, 2]).unwrap(), &[22, 24]);
    assert_eq!(win.row_from([6, 2]).unwrap().as_ptr(), pixels[6..].as_ptr());
    for point in [[5, 0], [4, 1], [6, 4], [7, 1]] {
        assert!(win.row_from(point).is_none());
    }
    let mut dst = [99; 10];
    let out = ViewMut::strided(&mut dst[1..], Shape::new([2, 3]).unwrap(), [5, 1])
        .unwrap()
        .at([5, 1])
        .unwrap();
    assert_eq!(out.region(), view.region());
    win.compare_into(16, Comparison::GreaterOrEqual, out)
        .unwrap();
    assert_eq!(dst, [99, 0, 0, 1, 99, 99, 1, 1, 1, 99]);
    let mut strict = [7; 6];
    win.compare_into(
        16,
        Comparison::Greater,
        ViewMut::new(&mut strict, Shape::new([2, 3]).unwrap())
            .unwrap()
            .at([5, 1])
            .unwrap(),
    )
    .unwrap();
    assert_eq!(strict, [0, 0, 0, 1, 1, 1]);
}

#[test]
fn malformed_tables_and_incomplete_halos_leave_output_untouched() {
    let shape = Shape::new([5]).unwrap();
    let a = View::new(&[1u16, 2], Shape::new([2]).unwrap()).unwrap();
    let b = a.at([2]).unwrap();
    let c = a.at([3]).unwrap();
    assert!(Window::<u16, 1>::slabs(shape, 0, &[]).is_err());
    assert!(Window::slabs(shape, 1, &[a]).is_err());
    for pair in [[a, c], [b, a], [b, c], [a, a]] {
        assert!(Window::slabs(shape, 0, &pair).is_err());
    }
    let v = View::new(&[1u16, 2], Shape::new([1, 2]).unwrap()).unwrap();
    assert!(Window::slabs(Shape::new([2, 3]).unwrap(), 0, &[v, v.at([1, 1]).unwrap()]).is_err());
    assert!(Shape::new([0])
        .and_then(|cell| Window::grid(shape, cell, std::slice::from_ref(&a)))
        .is_err());
    assert!(Window::grid(shape, Shape::new([2]).unwrap(), &[a, c]).is_err());
    assert!(Window::grid(shape, Shape::new([2]).unwrap(), &[a, b, b]).is_err());
    assert!(Window::grid(shape, Shape::new([3]).unwrap(), &[a]).is_err());
    let mut out = [77; 2];
    let one = [b];
    for win in [
        Window::singleton(shape, b).unwrap(),
        Window::slabs(shape, 0, &one).unwrap(),
    ] {
        for origin in [0, 2, 4] {
            let target = ViewMut::new(&mut out, Shape::new([2]).unwrap())
                .unwrap()
                .at([origin])
                .unwrap();
            assert!(maximum_windowed_into(win, [true], target).is_err());
            assert_eq!(out, [77; 2]);
        }
    }
}

#[test]
fn row_from_stops_at_the_current_view_even_in_shared_storage() -> Result<(), ImageError> {
    let data = [1u8, 2, 3, 4, 5];
    let parts = [
        View::new(&data[..3], Shape::new([1, 3])?)?,
        View::new(&data[3..], Shape::new([1, 2])?)?.at([0, 3])?,
    ];
    let window = Window::slabs(Shape::new([1, 5])?, 1, &parts)?;
    let first = window.row_from([0, 1]).unwrap();
    assert_eq!(first, &data[1..3]);
    assert_eq!(first.as_ptr(), data[1..].as_ptr());
    let next = window.row_from([0, 1 + first.len() as u64]).unwrap();
    assert_eq!(next, &data[3..]);
    assert_eq!(next.as_ptr(), data[3..].as_ptr());
    assert!(window.row_from([0, 5]).is_none());
    Ok(())
}

#[test]
fn singleton_borrows_a_strided_subvolume_like_one_slab_or_grid_cell() -> Result<(), ImageError> {
    let domain = Shape::new([4, 4, 6])?;
    let cell = Shape::new([2, 2, 3])?;
    let pixels = std::array::from_fn::<_, 20, _>(|i| i as u16);
    let view = View::strided(&pixels, cell, [12, 5, 1])?.at([2, 2, 3])?;
    let views = [view];
    for win in [
        Window::singleton(domain, view)?,
        Window::slabs(domain, 0, &views)?,
        Window::grid(domain, cell, &views)?,
    ] {
        assert_eq!(win.shape(), domain);
        assert_eq!(win.region(), view.region());
        assert_eq!(win.row_from([3, 3, 3]), Some(&pixels[17..20]));
        assert_eq!(
            win.row_from([3, 3, 3]).unwrap().as_ptr(),
            pixels[17..].as_ptr()
        );
        assert!(win.row_from([1, 3, 3]).is_none());
    }
    Ok(())
}

#[test]
fn high_origin_and_singleton_window() {
    let shape = Shape::new([u64::MAX]).unwrap();
    let data = [1u16, 4, 2, 9, 3];
    let base = u64::MAX - 5;
    let v = View::new(&data, Shape::new([5]).unwrap())
        .unwrap()
        .at([base])
        .unwrap();
    let list = [v];
    let splits = [
        View::new(&data[..3], Shape::new([3]).unwrap())
            .unwrap()
            .at([base])
            .unwrap(),
        View::new(&data[3..], Shape::new([2]).unwrap())
            .unwrap()
            .at([base + 3])
            .unwrap(),
    ];
    for win in [
        Window::singleton(shape, v).unwrap(),
        Window::slabs(shape, 0, &list).unwrap(),
        Window::slabs(shape, 0, &splits).unwrap(),
    ] {
        assert_eq!(
            win.row_from([base + 3]).unwrap().as_ptr(),
            data[3..].as_ptr()
        );
        let mut out = [0; 4];
        maximum_windowed_into(
            win,
            [true],
            ViewMut::new(&mut out, Shape::new([4]).unwrap())
                .unwrap()
                .at([base + 1])
                .unwrap(),
        )
        .unwrap();
        assert_eq!(out, [4, 9, 9, 9]);
    }
}

#[test]
fn explicit_axes_keep_frames_independent() {
    let data = [1, 3, 2, 1, 2, 4, 8, 6, 7, 5, 4, 3];
    let dims = Shape::new([2, 1, 2, 3]).unwrap();
    let dense = Window::whole(&data, dims).unwrap();
    let frames = [0, 1].map(|i| {
        View::new(&data[i * 6..], Shape::new([1, 1, 2, 3]).unwrap())
            .unwrap()
            .at([i as u64, 0, 0, 0])
            .unwrap()
    });
    let slabs = Window::slabs(dense.shape(), 0, &frames).unwrap();
    for (axes, expected) in [
        (
            [false, true, true, true],
            [3, 4, 4, 3, 4, 4, 8, 8, 7, 8, 8, 7],
        ),
        ([true; 4], [8, 8, 7, 8, 8, 7, 8, 8, 7, 8, 8, 7]),
        ([false; 4], data),
    ] {
        for src in [dense, slabs] {
            let mut dst = [0; 12];
            maximum_windowed_into(src, axes, ViewMut::new(&mut dst, dims).unwrap()).unwrap();
            assert_eq!(dst, expected);
        }
    }
    let mut padded = [77; 8];
    maximum_windowed_into(
        Window::whole(&data[..6], Shape::new([2, 3]).unwrap()).unwrap(),
        [false, true],
        ViewMut::strided(&mut padded, Shape::new([2, 3]).unwrap(), [4, 1]).unwrap(),
    )
    .unwrap();
    assert_eq!(padded, [3, 3, 3, 77, 2, 4, 4, 77]);
}

fn points(shape: [u64; 3]) -> impl Iterator<Item = [u64; 3]> {
    (0..shape[0])
        .flat_map(move |z| (0..shape[1]).flat_map(move |y| (0..shape[2]).map(move |x| [z, y, x])))
}
fn index([_, h, w]: [u64; 3], [z, y, x]: [u64; 3]) -> usize {
    ((z * h + y) * w + x) as usize
}

#[test]
fn shared_maximum_fixtures() {
    let cases: Vec<Value> = from_str(include_str!("../../../tests/fixtures/maximum.json")).unwrap();
    for c in cases {
        let s: [u64; 3] = from_value(c["shape_zyx"].clone()).unwrap();
        let mut src = vec![0; Shape::new(s).unwrap().elements().unwrap()];
        let expected: Vec<u16> = if c["input"].is_array() {
            src = from_value(c["input"].clone()).unwrap();
            from_value(c["expected"].clone()).unwrap()
        } else {
            let p = from_value(c["impulse_zyx"].clone()).unwrap();
            let [lo, hi]: [[u64; 3]; 2] = from_value(c["expected_box_zyx"].clone()).unwrap();
            let value = from_value(c["value"].clone()).unwrap();
            src[index(s, p)] = value;
            points(s)
                .map(|q| {
                    if (0..3).all(|a| lo[a] <= q[a] && q[a] < hi[a]) {
                        value
                    } else {
                        0
                    }
                })
                .collect()
        };
        let mut dst = vec![99; src.len()];
        maximum_windowed_into(
            Window::whole(&src, Shape::new(s).unwrap()).unwrap(),
            [true; 3],
            ViewMut::new(&mut dst, Shape::new(s).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(dst, expected);
        if c["id"] == "seam" {
            grid_check(&src, s, [1, 2, 3], &expected);
        }
    }
}

fn grid_check(src: &[u16], s: [u64; 3], cell: [u64; 3], expected: &[u16]) {
    let count = std::array::from_fn(|a| s[a].div_ceil(cell[a]));
    let parts: Vec<_> = points(count)
        .map(|p| {
            let origin = std::array::from_fn(|a| p[a] * cell[a]);
            let extent = std::array::from_fn(|a| cell[a].min(s[a] - origin[a]));
            let buf: Vec<_> = points(extent)
                .map(|q| src[index(s, std::array::from_fn(|a| origin[a] + q[a]))])
                .collect();
            (origin, extent, buf)
        })
        .collect();
    let mut views: Vec<_> = parts
        .iter()
        .map(|(o, e, b)| {
            View::new(b, Shape::new(*e).unwrap())
                .unwrap()
                .at(*o)
                .unwrap()
        })
        .collect();
    let shape = Shape::new(s).unwrap();
    let grid = Window::grid(shape, Shape::new(cell).unwrap(), &views).unwrap();
    let mut full = vec![0; src.len()];
    maximum_windowed_into(grid, [true; 3], ViewMut::new(&mut full, shape).unwrap()).unwrap();
    assert_eq!(full, expected);
    for (o, e, b) in &parts {
        assert_eq!(grid.row_from(*o).unwrap().as_ptr(), b.as_ptr());
        let output = Region::new(*o, Shape::new(*e).unwrap()).unwrap();
        let need = output.expand(Halo::new([1; 3], [1; 3]), shape).unwrap();
        let local: Vec<_> = views
            .iter()
            .copied()
            .filter(|v| v.region().intersection(need).is_some())
            .collect();
        let mut tile = vec![0; b.len()];
        maximum_windowed_into(
            Window::grid(shape, Shape::new(cell).unwrap(), &local).unwrap(),
            [true; 3],
            ViewMut::new(&mut tile, Shape::new(*e).unwrap())
                .unwrap()
                .at(*o)
                .unwrap(),
        )
        .unwrap();
        for (i, p) in points(*e).enumerate() {
            assert_eq!(
                tile[i],
                expected[index(s, std::array::from_fn(|a| p[a] + o[a]))]
            );
        }
    }
    views.swap(1, 2);
    assert!(Window::grid(shape, Shape::new(cell).unwrap(), &views).is_err());
    views.swap(1, 2);
    views.remove(13);
    assert!(Window::grid(shape, Shape::new(cell).unwrap(), &views).is_err());
}

#[test]
fn partition_invariance_on_each_axis() {
    let s = [4, 5, 7];
    let src: Vec<u16> = points(s)
        .map(|p| ((index(s, p) * 83 + 19) % 257) as u16)
        .collect();
    let expected: Vec<_> = points(s)
        .map(|p| {
            points(s)
                .filter(|q| (0..3).all(|a| p[a].abs_diff(q[a]) <= 1))
                .map(|q| src[index(s, q)])
                .max()
                .unwrap()
        })
        .collect();
    grid_check(&src, s, [1, 2, 3], &expected);
    grid_check(&src, s, [2, 3, 2], &expected);
    for axis in 0..3 {
        for split in 1..s[axis] {
            let blocks = [(0, split), (split, s[axis] - split)].map(|(start, len)| {
                let mut ext = s;
                ext[axis] = len;
                let mut origin = [0; 3];
                origin[axis] = start;
                let data: Vec<_> = points(ext)
                    .map(|mut p| {
                        p[axis] += start;
                        src[index(s, p)]
                    })
                    .collect();
                (origin, ext, data)
            });
            let views = blocks.each_ref().map(|(o, e, b)| {
                View::new(b, Shape::new(*e).unwrap())
                    .unwrap()
                    .at(*o)
                    .unwrap()
            });
            let win = Window::slabs(Shape::new(s).unwrap(), axis, &views).unwrap();
            // Crop across the seam or start inside the second owner.
            let mut mask = [9; 2 * 3 * 6];
            let dst = ViewMut::strided(&mut mask, Shape::new([2, 3, 5]).unwrap(), [18, 6, 1])
                .unwrap()
                .at([1; 3])
                .unwrap();
            win.compare_into(129, Comparison::Greater, dst).unwrap();
            for p in points([2, 3, 6]) {
                let v = if p[2] == 5 {
                    9
                } else {
                    u8::from(src[index(s, p.map(|x| x + 1))] > 129)
                };
                assert_eq!(mask[index([2, 3, 6], p)], v);
            }
            let mut out = vec![88; src.len()];
            maximum_windowed_into(
                win,
                [true; 3],
                ViewMut::new(&mut out, Shape::new(s).unwrap()).unwrap(),
            )
            .unwrap();
            assert_eq!(out, expected);
        }
    }
}

#[test]
fn maximum_full_rows_match_direct_boxes_for_all_spatial_axis_masks() {
    for width in [
        1u64, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 513,
    ] {
        let s = [3, 4, width];
        let pixels: Vec<_> = (0..12 * width)
            .map(|i| ((i * 7919) ^ (i * 271)) as u16)
            .collect();
        let split = width.div_ceil(2);
        let parts: Vec<_> = (0..width)
            .step_by(split as usize)
            .map(|x| {
                View::strided(
                    &pixels[x as usize..],
                    Shape::new([3, 4, split.min(width - x)]).unwrap(),
                    [(4 * width) as usize, width as usize, 1],
                )
                .unwrap()
                .at([0, 0, x])
                .unwrap()
            })
            .collect();
        let dense = Window::whole(&pixels, Shape::new(s).unwrap()).unwrap();
        let slabs = Window::slabs(Shape::new(s).unwrap(), 2, &parts).unwrap();
        for bits in 0..8 {
            let axes = std::array::from_fn(|i| bits & (1 << i) != 0);
            let radii = axes.map(u64::from);
            let mut out = vec![99; (12 * (width + 1)) as usize];
            for src in [dense, slabs] {
                out.fill(99);
                let pitch = width as usize + 1;
                let dst = ViewMut::strided(&mut out, Shape::new(s).unwrap(), [4 * pitch, pitch, 1])
                    .unwrap();
                maximum_windowed_into(src, axes, dst).unwrap();
                for p in points(s) {
                    let range =
                        |i: usize| p[i].saturating_sub(radii[i])..(p[i] + 1 + radii[i]).min(s[i]);
                    let mut expected = 0;
                    for z in range(0) {
                        for y in range(1) {
                            for x in range(2) {
                                expected = expected.max(pixels[index(s, [z, y, x])]);
                            }
                        }
                    }
                    assert_eq!(
                        out[index([3, 4, width + 1], p)],
                        expected,
                        "{p:?}, {axes:?}"
                    );
                }
                assert!(out.chunks_exact(pitch).all(|row| row[pitch - 1] == 99));
            }
        }
    }
}

#[test]
fn shared_sources_across_parallel_disjoint_rows() {
    let data = [1, 4, 2, 9, 3, 7, 8, 2];
    let input = Window::whole(&data, Shape::new([2, 4]).unwrap()).unwrap();
    let mut dst = [0; 8];
    std::thread::scope(|scope| {
        for (i, row) in dst.chunks_mut(4).enumerate() {
            scope.spawn(move || {
                maximum_windowed_into(
                    input,
                    [true; 2],
                    ViewMut::new(row, Shape::new([1, 4]).unwrap())
                        .unwrap()
                        .at([i as u64, 0])
                        .unwrap(),
                )
                .unwrap()
            });
        }
    });
    assert_eq!(dst, [7, 8, 9, 9, 7, 8, 9, 9]);
}

#[test]
fn uneven_z_owners_with_clipped_output_and_pitched_rows() {
    // All coordinates are global, even though no allocation holds the domain.
    let z0 = u64::MAX - 7;
    let domain = Shape::new([u64::MAX, 4, 9]).unwrap();
    let sample = |z: usize, y: usize, x: usize| ((z * 113 + y * 23 + x * 17) % 211) as u16;
    for pitch in [9, 13] {
        let parts = [(0, 2), (2, 1), (3, 3), (6, 1)];
        let owners: Vec<_> = parts
            .iter()
            .map(|&(start, depth)| {
                let mut data = vec![u16::MAX; depth * 4 * pitch + 19];
                for z in 0..depth {
                    for y in 0..4 {
                        for x in 0..9 {
                            data[(z * 4 + y) * pitch + x] = sample(start + z, y, x);
                        }
                    }
                }
                data
            })
            .collect();
        let views: Vec<_> = parts
            .iter()
            .zip(&owners)
            .map(|(&(start, depth), data)| {
                View::strided(
                    data,
                    Shape::new([depth as u64, 4, 9]).unwrap(),
                    [4 * pitch, pitch, 1],
                )
                .unwrap()
                .at([z0 + start as u64, 0, 0])
                .unwrap()
            })
            .collect();
        let src = Window::slabs(domain, 0, &views).unwrap();
        for (start, depth) in [(1usize, 4usize), (2, 1), (5, 2)] {
            let origin = [z0 + start as u64, 0, 0];
            let dims = Shape::new([depth as u64, 4, 9]).unwrap();
            let mut mask = vec![99; depth * 4 * pitch + 3];
            let dst = ViewMut::strided(&mut mask, dims, [4 * pitch, pitch, 1])
                .unwrap()
                .at(origin)
                .unwrap();
            src.compare_into(103, Comparison::GreaterOrEqual, dst)
                .unwrap();
            for minimum in [false, true] {
                let mut out = vec![999; depth * 4 * pitch + 3];
                let dst = ViewMut::strided(&mut out, dims, [4 * pitch, pitch, 1])
                    .unwrap()
                    .at(origin)
                    .unwrap();
                if minimum {
                    minimum_windowed_into(src, [true; 3], dst)
                } else {
                    maximum_windowed_into(src, [true; 3], dst)
                }
                .unwrap();
                for i in 0..out.len() {
                    let (z, y, x) = (start + i / (4 * pitch), i / pitch % 4, i % pitch);
                    if z >= start + depth || x >= 9 {
                        assert_eq!((mask[i], out[i]), (99, 999));
                        continue;
                    }
                    assert_eq!(mask[i], u8::from(sample(z, y, x) >= 103));
                    let mut expected = if minimum { u16::MAX } else { 0 };
                    for k in z - 1..=(z + 1).min(6) {
                        for j in y.saturating_sub(1)..=(y + 1).min(3) {
                            for l in x.saturating_sub(1)..=(x + 1).min(8) {
                                let v = sample(k, j, l);
                                expected = if minimum {
                                    expected.min(v)
                                } else {
                                    expected.max(v)
                                };
                            }
                        }
                    }
                    assert_eq!(out[i], expected);
                }
            }
        }
        let mut untouched = [99; 36];
        let first = ViewMut::new(&mut untouched, Shape::new([1, 4, 9]).unwrap())
            .unwrap()
            .at([z0, 0, 0])
            .unwrap();
        assert_eq!(
            maximum_windowed_into(src, [true; 3], first),
            Err(ImageError::Coverage)
        );
        assert_eq!(untouched, [99; 36]);
    }
}

#[test]
fn equal_and_short_final_slabs_index_relative_to_coverage() {
    let a = [10, 11, 12, 13];
    let b = [20, 21, 22, 23];
    let c = [30, 31, 32, 33];
    for tail in [1, 2] {
        let start = u64::MAX - 4 - tail;
        let views = [&a, &b, &c].map(|p| {
            let i = (p[0] / 10 - 1) as u64;
            View::new(
                p,
                Shape::new([if i == 2 { tail } else { 2 }, 1, 2]).unwrap(),
            )
            .unwrap()
            .at([start + 2 * i, 0, 0])
            .unwrap()
        });
        let src = Window::slabs(Shape::new([u64::MAX, 1, 2]).unwrap(), 0, &views).unwrap();
        for (i, p) in [&a, &b, &c].iter().enumerate() {
            for z in 0..if i == 2 { tail } else { 2 } {
                let row = src.row_from([start + 2 * i as u64 + z, 0, 0]).unwrap();
                assert_eq!(row.as_ptr(), p[2 * z as usize..].as_ptr());
            }
        }
        assert!(src.row_from([start - 1, 0, 0]).is_none());
    }
}
