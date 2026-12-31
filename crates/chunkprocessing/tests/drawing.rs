use chunkprocessing::{
    geometry::{CriticalPoint, Draw},
    Curve, Line, Point2, Point3, Shape, SurfaceMesh, Triangle, ViewMut,
};

fn p(x: f64, y: f64, z: f64) -> Point3<f64> {
    Point3 { x, y, z }
}

#[test]
fn closed_cells_and_guard_pixels() {
    let mut dst = [9u16; 14];
    let shape = Shape::new([2, 4]).unwrap();
    let mut paint = |x| {
        Point2 { x, y: 0.5 }.draw_into(2, ViewMut::strided(&mut dst[1..], shape, [6, 1]).unwrap())
    };
    paint(0.5_f64.next_down()).unwrap();
    paint(2.5_f64.next_up()).unwrap();
    assert_eq!(dst, [9, 2, 9, 9, 2, 9, 9, 2, 9, 9, 2, 9, 9, 9]);
    Point2 { x: 1.5, y: 0.5 }
        .draw_into(3, ViewMut::strided(&mut dst[1..], shape, [6, 1]).unwrap())
        .unwrap();
    assert_eq!(dst, [9, 2, 3, 3, 2, 9, 9, 2, 3, 3, 2, 9, 9, 9]);
    let mut xy = [0; 9];
    Point2 { x: 1usize, y: 1 }
        .draw_into(
            1,
            ViewMut::new(&mut xy, Shape::new([3, 3]).unwrap()).unwrap(),
        )
        .unwrap();
    assert_eq!(xy, [0, 0, 0, 0, 1, 0, 0, 0, 0]);
    xy.fill(0);
    let curve = Curve {
        segments: vec![Line {
            a: Point2 { x: 0., y: 0. },
            b: Point2 { x: 2., y: 2. },
        }],
    };
    curve
        .draw_into(
            1,
            ViewMut::new(&mut xy, Shape::new([3, 3]).unwrap()).unwrap(),
        )
        .unwrap();
    assert_eq!(xy, [1, 1, 0, 1, 1, 1, 0, 1, 1]);
}

#[test]
fn positions_and_slab_seams() {
    let mut image = [false; 24];
    let shape = Shape::new([2, 3, 4]).unwrap();
    let pt = CriticalPoint {
        position: p(1.5, 0.5, 0.5),
        ..Default::default()
    };
    pt.draw_into(true, ViewMut::new(&mut image, shape).unwrap())
        .unwrap();
    assert_eq!(image.iter().filter(|v| **v).count(), 8);
    let point = Point3 {
        x: 1usize,
        y: 0,
        z: 0,
    };
    point
        .draw_into(false, ViewMut::new(&mut image, shape).unwrap())
        .unwrap();
    assert!(!image[1]);
    let tri = Triangle {
        a: p(-1., 0., 0.5),
        b: p(3., 0., 0.5),
        c: p(-1., 4., 0.5),
    };
    let mesh = SurfaceMesh {
        triangles: vec![tri],
    };
    let mut dst = [0u8; 24];
    mesh.draw_into(7, ViewMut::new(&mut dst, shape).unwrap())
        .unwrap();
    assert_eq!(&dst[..12], &[7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 0]);
    assert_eq!(&dst[12..], &dst[..12]);
    let mut tiled = [0; 24];
    for z in 0..2 {
        for x in [0, 2] {
            let tile = ViewMut::strided(
                &mut tiled[12 * z + x..],
                Shape::new([1, 3, 2]).unwrap(),
                [12, 4, 1],
            )
            .unwrap()
            .at([z as u64, 0, x as u64])
            .unwrap();
            mesh.triangles[..].draw_into(7, tile).unwrap();
        }
    }
    assert_eq!(tiled, dst);
}

#[test]
fn invalid_last_item_does_not_modify_destination() {
    let shape = Shape::new([1, 2, 3]).unwrap();
    let mut image = [9; 6];
    for x in [f64::NAN, f64::INFINITY, 1e30] {
        assert!([p(0., 0., 0.), p(x, 0., 0.)]
            .draw_into(1, ViewMut::new(&mut image, shape).unwrap())
            .is_err());
    }
    let empty: [Point3<f64>; 0] = [];
    empty
        .draw_into(1, ViewMut::new(&mut image, shape).unwrap())
        .unwrap();
    p(-0.5_f64.next_up(), 0., 0.)
        .draw_into(1, ViewMut::new(&mut image, shape).unwrap())
        .unwrap();
    assert!(p(0., 0., 0.)
        .draw_into(
            1,
            ViewMut::new(&mut image, shape)
                .unwrap()
                .at([1 << 52, 0, 0])
                .unwrap()
        )
        .is_err());
    assert_eq!(image, [9; 6]);
}

// Independent exact integer separating-axis test. Scale by two for half-cell faces.
type V = [i64; 3];
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn cross([a, b, c]: V, [x, y, z]: V) -> V {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}
fn intersects([a, b, c]: [V; 3], center: V) -> bool {
    let axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let edges = [sub(a, b), sub(b, c), sub(c, a)];
    let test = |axis: V| {
        let r: i64 = axis.map(i64::abs).iter().sum();
        let q = [a, b, c].map(|v| {
            sub(v, center)
                .into_iter()
                .zip(axis)
                .map(|(x, y)| 2 * x * y)
                .sum::<i64>()
        });
        q.iter().any(|&v| v <= r) && q.iter().any(|&v| v >= -r)
    };
    axes.into_iter().all(test)
        && test(cross(edges[0], edges[1]))
        && edges
            .into_iter()
            .all(|e| axes.into_iter().all(|axis| test(cross(e, axis))))
}

#[test]
fn compare_integer_geometry_to_exact_cell_intersections() {
    let mut state = 123u32;
    let mut point = || {
        std::array::from_fn(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 16) % 12) as i64 - 4
        })
    };
    let shape = Shape::new([3, 4, 5]).unwrap();
    for i in 0..300 {
        let a = point();
        let b = if i % 17 == 0 { a } else { point() };
        let c = if i % 2 == 0 { a } else { point() };
        let want: [bool; 60] = std::array::from_fn(|j| {
            intersects(
                [a, b, c],
                [(j % 5) as i64, (j / 5 % 4) as i64, (j / 20) as i64],
            )
        });
        for [x, y, z] in [[a, b, c], [c, b, a], [b, c, a]] {
            let [u, v, w] = [x, y, z].map(|[x, y, z]| p(x as f64, y as f64, z as f64));
            let mut got = [false; 60];
            Triangle { a: u, b: v, c: w }
                .draw_into(true, ViewMut::new(&mut got, shape).unwrap())
                .unwrap();
            assert_eq!(got, want, "triangle {x:?} {y:?} {z:?}");
            if a == c && a == x {
                got.fill(false);
                Line { a: u, b: v }
                    .draw_into(true, ViewMut::new(&mut got, shape).unwrap())
                    .unwrap();
                assert_eq!(got, want, "segment {x:?} {y:?}");
            }
        }
    }
}

#[test]
fn order_checks_keep_long_primitives_and_skip_sort_on_sorted_input() {
    use chunkprocessing::geometry::{ZOrder, ZSpan};
    let segment = |a, b| Line {
        a: p(0., 0., a),
        b: p(0., 0., b),
    };
    let mut curve = Curve {
        segments: vec![segment(3., 4.), segment(8.5, -1.), segment(2., 1.5)],
    };
    let span = curve.z_order().unwrap();
    assert_eq!(
        span,
        ZSpan {
            first_plane: -1,
            end_plane: 10,
            is_sorted: false
        }
    );
    assert_eq!(
        curve.sort_by_z_in_place().unwrap(),
        ZSpan {
            is_sorted: true,
            ..span
        }
    );
    assert_eq!(
        curve.segments,
        [segment(8.5, -1.), segment(2., 1.5), segment(3., 4.)]
    );
    let original = curve.clone();
    assert!(curve.sort_by_z_in_place().unwrap().is_sorted);
    assert_eq!(curve, original);
    let mut dst = [0];
    curve
        .draw_into(
            1,
            ViewMut::new(&mut dst, Shape::new([1; 3]).unwrap())
                .unwrap()
                .at([9, 0, 0])
                .unwrap(),
        )
        .unwrap();
    assert_eq!(dst, [1]);
    let mut pts = [p(0., 0., 3.), p(0., 0., 1.), p(0., 0., f64::INFINITY)];
    let before = pts;
    assert!(pts.sort_by_z_in_place().is_err());
    assert_eq!(pts, before);
}

#[test]
fn detector_to_two_planes_without_sorting() {
    use chunkprocessing::{geometry::zero_surface_plane_into, View};
    let src: [[f64; 12]; 4] =
        std::array::from_fn(|z| std::array::from_fn(|i| if (i + z) % 2 == 0 { 3. } else { -1. }));
    let shape = Shape::new([4, 3, 4]).unwrap();
    let mut whole = [0u8; 48];
    View::new(src.as_flattened(), shape)
        .unwrap()
        .zero_surface()
        .unwrap()
        .draw_into(1, ViewMut::new(&mut whole, shape).unwrap())
        .unwrap();
    let mut lower = vec![0u8; 12];
    let mut upper = vec![0u8; 12];
    let mut faces = [Triangle::default(); 12];
    for z in 0..3 {
        upper.fill(0);
        let mut next = Some(0);
        let views = [z, z + 1].map(|i| View::new(&src[i], Shape::new([3, 4]).unwrap()).unwrap());
        while let Some(first) = next {
            let batch =
                zero_surface_plane_into(views, p(0., 0., z as f64), first, &mut faces).unwrap();
            let written = &faces[..batch.written];
            for (i, dst) in [(z, &mut lower), (z + 1, &mut upper)] {
                written
                    .draw_into(
                        1,
                        ViewMut::new(dst, Shape::new([1, 3, 4]).unwrap())
                            .unwrap()
                            .at([i as u64, 0, 0])
                            .unwrap(),
                    )
                    .unwrap();
            }
            next = batch.next_cell;
        }
        assert_eq!(lower, whole[z * 12..(z + 1) * 12]);
        std::mem::swap(&mut lower, &mut upper);
    }
    assert_eq!(lower, whole[36..]);
}
