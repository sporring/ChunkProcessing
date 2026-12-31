use chunkprocessing::{geometry::*, linear_algebra::Transform, *};
fn p(x: f64, y: f64) -> Point2<f64> {
    Point2 { x, y }
}
fn q(x: f64, y: f64, z: f64) -> Point3<f64> {
    Point3 { x, y, z }
}
fn line<P>(a: P, b: P) -> Line<P> {
    Line { a, b }
}
fn face(a: Point3<f64>, b: Point3<f64>, c: Point3<f64>) -> Triangle<f64> {
    Triangle { a, b, c }
}

#[test]
fn signed_plane_and_borrowed_rows() {
    let shape = Shape::new([2, 3]).unwrap();
    let src = [-1., 3., 3., -1., 3., 3.];
    let c = View::new(&src, shape).unwrap().zero_lines().unwrap();
    assert_eq!(c.segments.len(), 2);
    let mut pts: Vec<_> = c.segments.iter().flat_map(|l| [l.a, l.b]).collect();
    pts.sort_by(|a, b| a.y.total_cmp(&b.y));
    assert_eq!(
        pts,
        [p(0.25, 0.), p(0.25, 0.25), p(0.25, 0.25), p(0.25, 1.)]
    );
    let mut dst = [Line::default(); 5];
    let top = vec![-1., 3., 3.];
    let bottom = top.clone();
    assert_eq!(
        zero_lines_rows_into([&top, &bottom], p(0., 0.), &mut dst),
        Ok(2)
    );
    assert_eq!(dst[..2], c.segments);
    assert_eq!(dst[2..], [Line::default(); 3]);
    assert_eq!(
        zero_lines_rows_into([&top[..2], &bottom[..2]], p(4., 8.), &mut dst[..2]),
        Ok(2)
    );
    assert_eq!(dst[0].a.x, 4.25);
    for scale in [1e-300, f64::MAX / 3.5] {
        let c = View::new(&src.map(|v| v * scale), shape)
            .unwrap()
            .zero_lines()
            .unwrap();
        assert_eq!(c.segments.len(), 2);
        assert!((c.segments[0].a.x - 0.25).abs() < 1e-15);
    }
    let saddle = View::new(&[1, -1, -1, 1], Shape::new([2, 2]).unwrap())
        .unwrap()
        .zero_lines()
        .unwrap();
    assert_eq!(saddle.segments.len(), 2);
    for l in saddle.segments {
        assert!((l.a.x - l.a.y) * (l.b.x - l.b.y) > 0.);
    }
    assert_eq!(p(2., 3.).yx(), [3., 2.]);
}

#[test]
fn open_surface_matches_each_resumed_plane_batch() {
    let s = Shape::new([3, 3, 4]).unwrap();
    let data: Vec<_> = (0..36)
        .map(|i| if i % 4 == 0 { -1e-250 } else { 3e-250 })
        .collect();
    let mesh = View::new(&data, s).unwrap().zero_surface().unwrap();
    assert!((mesh.triangles.surface_area([1.; 3]).unwrap() - 4.).abs() < 1e-12);
    for t in &mesh.triangles {
        for v in [t.a, t.b, t.c] {
            assert!((v.x - 0.25).abs() < 1e-14);
        }
    }
    let mut stream = Vec::new();
    for z in 0..2 {
        let planes = [
            data[12 * z..12 * z + 12].to_vec(),
            data[12 * z + 12..12 * z + 24].to_vec(),
        ];
        let views = planes
            .each_ref()
            .map(|a| View::new(a, Shape::new([3, 4]).unwrap()).unwrap());
        let mut start = 0;
        loop {
            let mut dst = [Triangle::default(); 13];
            let batch =
                zero_surface_plane_into(views, q(0., 0., z as f64), start, &mut dst[..12]).unwrap();
            assert_eq!(dst[12], Triangle::default());
            stream.extend_from_slice(&dst[..batch.written]);
            if let Some(next) = batch.next_cell {
                assert!(next > start);
                start = next;
            } else {
                break;
            }
        }
    }
    assert_eq!(stream, mesh.triangles);
    for v in [-1, 0, 1] {
        assert!(View::new(&[v; 36], s)
            .unwrap()
            .zero_surface()
            .unwrap()
            .triangles
            .is_empty());
    }
    assert!(View::new(&[-1, 1, -1, 1], Shape::new([1, 2, 2]).unwrap())
        .unwrap()
        .zero_surface()
        .unwrap()
        .triangles
        .is_empty());
    let tied = View::new(&[-1, 0, -1, 0, -1, 0, -1, 0], Shape::new([2; 3]).unwrap())
        .unwrap()
        .zero_surface()
        .unwrap();
    assert_eq!(tied.triangles.len(), 2);
    assert_eq!(tied.triangles.surface_area([1.; 3]).unwrap(), 1.);
}

#[test]
fn invalid_batches() {
    let mut dst = [Line::default(); 2];
    let o = p(0., 0.);
    assert!(zero_lines_rows_into([&[1., 2.], &[0.]], o, &mut dst).is_err());
    assert!(zero_lines_rows_into([&[-1., 1.]; 2], o, &mut dst[..1]).is_err());
    assert!(zero_lines_rows_into([&[-1., 1.]; 2], p(0., 0.5), &mut dst).is_err());
    assert!(zero_lines_rows_into([&[f64::NAN, 1.]; 2], o, &mut dst).is_err());
    assert_eq!(dst, [Line::default(); 2]);
    let mut faces = [Triangle::default(); 12];
    let v = View::new(&[-1, 1, -1, 1], Shape::new([2, 2]).unwrap()).unwrap();
    assert!(zero_surface_plane_into([v, v], Point3::default(), 1, &mut faces).is_err());
    assert!(zero_surface_plane_into([v, v], Point3::default(), 0, &mut faces[..11]).is_err());
    assert_eq!(faces, [Triangle::default(); 12]);
}

#[test]
fn closed_segments_and_transverse_faces() {
    let a = line(p(0., 0.), p(2., 1.));
    let b = line(p(1., -1.), p(1., 1.));
    assert_eq!(intersect_lines(a, b), Some(p(1., 0.5)));
    assert_eq!(intersect_lines(a, line(a.b, b.b)), Some(a.b));
    assert_eq!(intersect_lines(a, a), None);
    assert_eq!(intersect_lines(a, line(p(3., 0.), p(3., 4.))), None);
    assert_eq!(
        intersect_curves(&[a, b], &[a, b]).collect::<Vec<_>>(),
        [p(1., 0.5); 2]
    );
    let t = face(q(0., 0., 0.), q(2., 0., 0.), q(0., 2., 0.));
    let u = face(q(0.5, 0., -1.), q(0.5, 0., 1.), q(0.5, 3., 0.));
    let v = line(q(0.5, 0.25, -2.), q(0.5, 0.25, 1.));
    assert_eq!(intersect_line_triangle(v, t), Some(q(0.5, 0.25, 0.)));
    assert_eq!(intersect_line_surface(v, &[u, t]).count(), 1);
    assert_eq!(intersect_line_triangle(line(v.a, t.a), t), Some(t.a));
    assert_eq!(intersect_line_triangle(line(t.a, t.b), t), None);
    assert_eq!(
        intersect_line_triangle(line(q(2., 2., 1.), q(2., 2., -1.)), t),
        None
    );
    let expected = line(q(0.5, 0., 0.), q(0.5, 1.5, 0.));
    assert_eq!(intersect_triangles(t, u), Some(expected));
    assert_eq!(intersect_triangles(u, t), Some(expected));
    assert_eq!(intersect_triangles(t, t), None);
    assert_eq!(intersect_triangles(t, face(t.a, t.a, t.b)), None);
    assert_eq!(
        intersect_triangles(t, face(t.a, q(0., 0., 1.), q(1., 1., 1.))),
        None
    );
    assert_eq!(
        intersect_surfaces(&[t, u], &[u]).collect::<Vec<_>>(),
        [expected]
    );
}

#[test]
fn affine_cartesian_coordinates() {
    let mut c = Curve {
        segments: vec![line(p(2., 1.), p(3., 2.))],
    };
    let ptr = c.segments.as_ptr();
    c.transform_in_place([[0., -1., 1.], [1., 0., 2.]]);
    assert_eq!(c.segments, [line(p(0., 4.), p(-1., 5.))]);
    assert_eq!(ptr, c.segments.as_ptr());
    let mut mesh = SurfaceMesh {
        triangles: vec![face(q(0., 0., 0.), q(2., 0., 0.), q(0., 1., 0.))],
    };
    let rows = [[2., 0., 0., 1.], [0., 3., 0., -2.], [0., 0., 1., 4.]];
    mesh.transform_in_place(rows);
    assert_eq!(mesh.triangles[0].a, q(1., -2., 4.));
    assert_eq!(mesh.triangles.surface_area([1.; 3]).unwrap(), 6.);
    let mut ls = [line(q(1., 1., 1.), q(0., 0., 0.))];
    ls[..].transform_in_place(rows);
    assert_eq!(ls[0], line(q(3., 1., 5.), mesh.triangles[0].a));
}

fn check_closed(faces: &[Triangle<f64>]) {
    let mut edges = std::collections::BTreeMap::new();
    for &Triangle { a, b, c } in faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let a = u.xyz().map(f64::to_bits);
            let b = v.xyz().map(f64::to_bits);
            assert_ne!(a, b);
            let e = edges.entry((a.min(b), a.max(b))).or_insert((0, 0));
            if a < b {
                e.0 += 1
            } else {
                e.1 += 1
            }
        }
    }
    assert!(edges.values().all(|&n| n == (1, 1)), "{edges:?}");
}

#[test]
fn separate_caps_close_all_binary_cubes_without_padding() {
    let s = Shape::new([2; 3]).unwrap();
    for mask in 0..256 {
        let data: [u8; 8] = std::array::from_fn(|i| ((mask >> i) & 1) as u8);
        let v = View::new(&data, s).unwrap();
        let mut open = v.marching_tetrahedra(0.35).unwrap();
        let caps = v.surface_caps(0.35).unwrap();
        if mask == 255 || mask == 0 {
            assert!(open.is_empty());
        }
        if mask == 255 {
            assert_eq!(caps.surface_area([1.; 3]).unwrap(), 6.);
        }
        for t in &caps {
            assert!((0..3).any(|axis| [0., 1.]
                .iter()
                .any(|&value| [t.a, t.b, t.c].iter().all(|p| p.xyz()[axis] == value))));
        }
        open.extend(caps);
        check_closed(&open);
    }
}

#[test]
fn measured_area_excludes_caps_and_streaming_avoids_seam_caps() {
    use SurfaceFace::*;
    let a = [-1., 3., 5., -1., 3., 5., -1., 3., 5.];
    let pixels = a.repeat(3);
    let v = View::new(&pixels, Shape::new([3; 3]).unwrap()).unwrap();
    let mut open = v.marching_tetrahedra(0.).unwrap();
    assert_eq!(open, v.zero_surface().unwrap().triangles);
    assert_eq!(open.surface_area([1.; 3]).unwrap(), 4.);
    assert!(open
        .iter()
        .all(|t| t.a.x == 0.25 && t.b.x == 0.25 && t.c.x == 0.25));
    let caps = v.surface_caps(0.).unwrap();
    assert_eq!(caps.surface_area([1.; 3]).unwrap(), 18.);
    let plane = View::new(&a, Shape::new([3; 2]).unwrap()).unwrap();
    let mut streamed = Vec::new();
    for z in 0..2 {
        let mut dst = [Triangle::default(); 5];
        for face in [MinX, MaxX, MinY, MaxY, if z == 0 { MinZ } else { MaxZ }] {
            let mut first = 0;
            loop {
                let b = surface_caps_plane_into(
                    [plane, plane],
                    q(0., 0., z as f64),
                    0.,
                    face,
                    first,
                    &mut dst[..4],
                )
                .unwrap();
                assert_eq!(dst[4], Triangle::default());
                streamed.extend_from_slice(&dst[..b.written]);
                let Some(next) = b.next_cell else { break };
                first = next;
            }
        }
    }
    assert_eq!(streamed, caps);
    open.extend(caps);
    check_closed(&open);
}

#[test]
fn oblique_cut_and_hole_continue_across_multiple_cells() {
    let shape = Shape::new([3, 4, 5]).unwrap();
    let data: [f64; 60] = std::array::from_fn(|i| {
        (i % 5) as f64 + (i / 5 % 4) as f64 * 2. + (i / 20) as f64 * 3. - 6.7
    });
    let src = View::new(&data, shape).unwrap();
    let mut faces = src.marching_tetrahedra(0.).unwrap();
    for t in &faces {
        for p in [t.a, t.b, t.c] {
            assert!((p.x + 2. * p.y + 3. * p.z - 6.7).abs() < 1e-12);
        }
    }
    let probe = line(q(1., 1., 0.), q(1., 1., 2.));
    let hit = intersect_line_surface(probe, &faces).next().unwrap();
    assert!((hit.z - 3.7 / 3.).abs() < 1e-12);
    faces.extend(src.surface_caps(0.).unwrap());
    check_closed(&faces);

    // A square column of negative samples passes through a positive block.
    // The Z caps should have holes at the column, even at internal tile boundaries.
    let bore: [i16; 60] = std::array::from_fn(|i| {
        if i % 5 == 2 && (1..=2).contains(&(i / 5 % 4)) {
            -1
        } else {
            1
        }
    });
    let src = View::new(&bore, shape).unwrap();
    let mut faces = src.marching_tetrahedra(0.).unwrap();
    let caps = src.surface_caps(0.).unwrap();
    let ray = |x| line(q(x, 1.5, -1.), q(x, 1.5, 3.));
    assert_eq!(intersect_line_surface(ray(2.), &caps).count(), 0);
    assert_eq!(intersect_line_surface(ray(0.25), &caps).count(), 2);
    faces.extend(caps);
    check_closed(&faces);
}

#[test]
fn face_clipping_rejects_bad_batches_before_writing() {
    let s = Shape::new([2, 3]).unwrap();
    let v = View::new(&[1.; 6], s).unwrap();
    let mut dst = [Triangle::default(); 4];
    for (n, first, origin, iso) in [
        (3, 0, q(0., 0., 0.), 0.),
        (4, 2, q(0., 0., 0.), 0.),
        (4, 0, q(0., 0., 0.5), 0.),
        (4, 0, q(0., 0., 0.), f64::NAN),
    ] {
        assert!(surface_caps_plane_into(
            [v, v],
            origin,
            iso,
            SurfaceFace::MinZ,
            first,
            &mut dst[..n]
        )
        .is_err());
    }
    assert_eq!(dst, [Triangle::default(); 4]);
}
