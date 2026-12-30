use chunkprocessing::{geometry::*, Line, Point2, Point3, Shape, Triangle, View};

#[test]
fn grid_polarity_and_continuations() {
    let shape = Shape::new([5, 4, 6]).unwrap();
    let mut image = [0f32; 120];
    let expected = [
        Point3 { x: 1, y: 1, z: 1 },
        Point3 { x: 4, y: 2, z: 1 },
        Point3 { x: 4, y: 2, z: 3 },
    ];
    for (p, v) in expected.iter().zip([4., -5., 6.]) {
        image[p.z * 24 + p.y * 6 + p.x] = v;
    }
    let src = View::new(&image, shape).unwrap();
    let adjacent = View::new(&[0.; 120], shape).unwrap();
    use CriticalKind::*;
    assert_eq!(src.fast_extrema(Unknown, 4.).unwrap(), expected);
    assert_eq!(src.fast_extrema(Minimum, -4.).unwrap(), [expected[1]]);
    assert_eq!(
        src.fast_extrema(Maximum, 4.).unwrap(),
        [expected[0], expected[2]]
    );
    for scale in [false, true] {
        let run = |first, dst: &mut [Point3<usize>]| {
            if scale {
                src.scale_extrema_into(None, Some(adjacent), 4., first, dst)
            } else {
                src.fast_extrema_into(Unknown, 4., first, dst)
            }
        };
        let mut dst = [Point3::default(); 2];
        let mut first = 0;
        for (i, next) in [Some(1), Some(8), None].into_iter().enumerate() {
            let b = run(first, &mut dst[..1]).unwrap();
            assert_eq!(
                b,
                ExtremaBatch {
                    written: 1,
                    next_cell: next
                }
            );
            assert_eq!(dst, [expected[i], Point3::default()]);
            first = next.unwrap_or(0);
        }
        let guard = dst;
        assert!(run(24, &mut dst).is_err());
        assert!(run(0, &mut []).is_err());
        assert_eq!(dst, guard);
    }
    for kind in [Degenerate, Saddle] {
        let mut dst = expected;
        assert!(src.fast_extrema_into(kind, 0., 0, &mut dst).is_err());
        assert!(src.fast_extrema(kind, 0.).is_err());
        let mut offsets = [-1; 8];
        assert!(fast_extrema_plane_into(
            [&image[..24]; 3],
            Shape::new([4, 6]).unwrap(),
            kind,
            0.,
            &mut offsets
        )
        .is_err());
        assert_eq!(offsets, [-1; 8]);
        assert_eq!(dst, expected);
    }
    let mut a = [0.; 6];
    let p = Point3 {
        x: 2.,
        y: 1.,
        z: 2.,
    };
    src.hessian_at_into(p, &mut a).unwrap();
    assert_eq!(a, src.hessian_at(p).unwrap().into_array());
}

fn compare<T: Copy + Default + PartialEq + std::fmt::Debug>(
    capacity: usize,
    expected: &[T],
    run: impl Fn(usize, &mut [T]) -> Result<MeshBatch, chunkprocessing::ImageError>,
) {
    let mut out = vec![T::default(); capacity + 1];
    let mut start = 0;
    let mut seen = 0;
    loop {
        out.fill(T::default());
        let b = run(start, &mut out[..capacity]).unwrap();
        assert_eq!(out[..b.written], expected[seen..seen + b.written]);
        assert!(out[b.written..].iter().all(|v| *v == T::default()));
        seen += b.written;
        let Some(next) = b.next_cell else { break };
        assert!(next > start);
        start = next;
    }
    assert_eq!(seen, expected.len());
    assert!(run(usize::MAX, &mut out).is_err());
    assert!(run(0, &mut []).is_err());
}

#[test]
fn geometry_batches_match_whole_results_across_rows_layers_and_faces() {
    for dims in [[1, 1, 1], [4, 1, 3], [2, 3, 4], [5, 4, 7]] {
        let shape = Shape::new(dims).unwrap();
        let data: Vec<_> = (0..shape.elements().unwrap())
            .map(|i| (i * 37 % 13) as i32 - 6)
            .collect();
        let src = View::new(&data, shape).unwrap();
        for cap in [12, 13, 35] {
            compare(cap, &src.zero_surface().unwrap().triangles, |c, d| {
                src.zero_surface_into(c, d)
            });
            compare(cap, &src.marching_tetrahedra(1.).unwrap(), |c, d| {
                src.marching_tetrahedra_into(1., c, d)
            });
            compare(cap, &src.marching_tetrahedra_padded(1.).unwrap(), |c, d| {
                src.marching_tetrahedra_padded_into(1., c, d)
            });
        }
        for cap in [4, 5, 20] {
            compare(cap, &src.surface_caps(0.).unwrap(), |c, d| {
                src.surface_caps_into(0., c, d)
            });
        }
        let xy = View::new(&data, Shape::new([dims[1], dims[2]]).unwrap()).unwrap();
        for cap in [2, 3, 9] {
            compare(cap, &xy.zero_lines().unwrap().segments, |c, d| {
                xy.zero_lines_into(c, d)
            });
        }
    }
}

#[test]
fn intersections_resume_after_each_pair_without_losing_repeated_hits() {
    let p = |x, y| Point2 { x, y };
    let a = [Line {
        a: p(0., 0.),
        b: p(2., 2.),
    }; 2];
    let b = [
        a[0],
        Line {
            a: p(0., 2.),
            b: p(2., 0.),
        },
    ];
    let mut dst = [Point2::default(); 1];
    for (start, next) in [(0, Some(2)), (2, None)] {
        assert_eq!(
            intersect_lines_into(&a, &b, start, &mut dst).unwrap(),
            IntersectionBatch {
                written: 1,
                next_pair: next
            }
        );
        assert_eq!(dst, [p(1., 1.)]);
    }
    assert_eq!(
        intersect_lines_into(&a, &[], 0, &mut dst).unwrap().written,
        0
    );
    assert!(intersect_lines_into(&a, &b, 4, &mut dst).is_err());
    assert!(intersect_lines_into(&a, &b, 0, &mut []).is_err());
    let q = |x, y, z| Point3 { x, y, z };
    let tri = Triangle {
        a: q(0., 0., 0.),
        b: q(2., 0., 0.),
        c: q(0., 2., 0.),
    };
    let other = Triangle {
        a: q(0.5, 0., -1.),
        b: q(0.5, 0., 1.),
        c: q(0.5, 1., 0.),
    };
    let mut point = [Point3::default()];
    let line = Line {
        a: other.a,
        b: other.b,
    };
    assert_eq!(
        intersect_line_surface_into(&[line], &[tri], 0, &mut point)
            .unwrap()
            .written,
        1
    );
    assert_eq!(point, [q(0.5, 0., 0.)]);
    let mut segment = [Line::default()];
    assert_eq!(
        intersect_surfaces_into(&[tri], &[other], 0, &mut segment)
            .unwrap()
            .written,
        1
    );
    assert_eq!(segment[0], intersect_triangles(tri, other).unwrap());
}
