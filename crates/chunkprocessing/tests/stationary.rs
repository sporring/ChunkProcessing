use chunkprocessing::{geometry::*, Matrix3, *};

fn field(dims: [usize; 3], f: impl Fn(f64, f64, f64) -> f64) -> Vec<f64> {
    let [d, h, w] = dims;
    (0..d * h * w)
        .map(|i| f((i % w) as f64, (i / w % h) as f64, (i / w / h) as f64))
        .collect()
}
fn near(a: [f64; 3], b: [f64; 3]) {
    for (x, y) in a.into_iter().zip(b) {
        assert!((x - y).abs() < 1e-12, "{a:?} {b:?}");
    }
}
#[test]
fn off_grid_minimum_maximum_and_saddle_without_a_discrete_peak() {
    for (s, k, e) in [
        (1_f64, CriticalKind::Minimum, [6., 4., 2.]),
        (-1., CriticalKind::Maximum, [-2., -4., -6.]),
        (2., CriticalKind::Saddle, [4., 2., -6.]),
    ] {
        let d = field([4; 3], |x, y, z| {
            s.signum()
                * ((x - 1.25).powi(2)
                    + 2. * (y - 1.5).powi(2)
                    + if s == 2. { -3. } else { 3. } * (z - 1.75).powi(2))
        });
        let v = View::new(&d, Shape::new([4; 3]).unwrap()).unwrap();
        let hits = v.extrema().unwrap();
        assert_eq!(hits.len(), 1);
        near(hits[0].position.xyz(), [1.25, 1.5, 1.75]);
        near(hits[0].eigenvalues, e);
        assert_eq!(hits[0].kind, k);
        assert_eq!(
            v.hessian_at(hits[0].position).unwrap().trace(),
            e.iter().sum::<f64>()
        );
    }
}
#[test]
fn coupled_quadratic_and_shared_faces() {
    let shape = Shape::new([6, 7, 8]).unwrap();
    for center in [
        [2., 3., 2.],
        [1., 1., 1.],
        [6., 5., 4.],
        [1.5, 1.5, 1.5],
        [1.25, 1.75, 2.5],
        [3.3, 2.7, 1.1],
    ] {
        for scale in [1., 1e-140, 1e140] {
            let d = field([6, 7, 8], |x, y, z| {
                let [x, y, z] = [x - center[0], y - center[1], z - center[2]];
                scale * (2. * x * x + x * y + 2. * y * y + z * z)
            });
            let src = View::new(&d, shape).unwrap();
            let points = src.extrema().unwrap();
            assert_eq!(points.len(), 1, "{center:?}, {scale} {points:?}");
            let a = points[0];
            near(a.position.xyz(), center);
            near(a.eigenvalues.map(|e| e / scale), [5., 3., 2.]);
            let m = src.hessian_at(a.position).unwrap();
            for (x, y) in m.into_array().into_iter().zip([4., 1., 0., 4., 0., 2.]) {
                assert!((x / scale - y).abs() < 1e-12);
            }
            let mut streamed = Vec::new();
            for z in 1..=3 {
                let parts: Vec<_> = d
                    .as_chunks::<56>()
                    .0
                    .iter()
                    .skip(z - 1)
                    .take(4)
                    .map(|p| p.to_vec())
                    .collect();
                let win = PlaneWindow::from_owners(shape, z - 1, &parts).unwrap();
                let mut start = 0;
                loop {
                    let mut dst = [CriticalPoint::default(); 7];
                    let b = win.extrema_plane_into(z, start, &mut dst[..6]).unwrap();
                    assert_eq!(dst[6], CriticalPoint::default());
                    if b.written > 0 {
                        assert_eq!(win.hessian_plane_at(a.position).unwrap(), m);
                    }
                    streamed.extend_from_slice(&dst[..b.written]);
                    let Some(next) = b.next_cell else { break };
                    assert!(next > start);
                    start = next;
                }
            }
            assert_eq!(streamed, points);
        }
    }
}
#[test]
fn singular_flat_and_invalid() {
    let shape = Shape::new([4; 3]).unwrap();
    for d in [
        vec![1.; 64],
        field([4; 3], |x, y, _| (x - 1.5).powi(2) + (y - 1.5).powi(2)),
    ] {
        let v = View::new(&d, shape).unwrap();
        assert!(v.extrema().unwrap().is_empty());
        assert!(v.hessian_at(Point3::default()).is_err());
        let rows: [&[f64]; 3] = [&[0f64; 16]; 3];
        let w = PlaneWindow::new(shape, 0, &rows).unwrap();
        let mut out = [CriticalPoint::default(); 6];
        assert!(w.extrema_plane_into(1, 0, &mut out).is_err());
        assert!(v.extrema_into(0, &mut out[..5]).is_err());
        assert!(v.extrema_into(1, &mut out).is_err());
        assert_eq!(out, [CriticalPoint::default(); 6]);
    }
    assert!(View::new(&[f32::NAN; 64], shape)
        .unwrap()
        .extrema()
        .is_err());
    assert!(View::new(&[0u8; 27], Shape::new([3; 3]).unwrap())
        .unwrap()
        .extrema()
        .unwrap()
        .is_empty());
}
#[test]
fn matrices() {
    let m = SymmetricMatrix3::from_array([4., 1., 2., 5., 3., 6.]);
    assert_eq!(m.trace(), 15.);
    assert_eq!(m.determinant(), 70.);
    let a = [[1., 2., 3.], [0., 1., 4.], [5., 6., 0.]];
    assert_eq!(Matrix3(a).trace(), 2.);
    assert_eq!(Matrix3(a).determinant(), 1.);
}

#[test]
fn varying_curvature_can_be_degenerate_at_an_isolated_gradient_zero() {
    // x samples 0,2,-2,6 have centered slopes -1 and 2, and curvatures
    // -6 and 12. At x=4/3 both interpolants vanish.
    let v = field([4; 3], |x, y, z| {
        [0., 2., -2., 6.][x as usize] + (y - 1.5).powi(2) + (z - 1.5).powi(2)
    });
    let src = View::new(&v, Shape::new([4; 3]).unwrap()).unwrap();
    let hits = src.extrema().unwrap();
    assert_eq!(hits.len(), 1);
    let point = hits[0];
    near(point.position.xyz(), [4. / 3., 1.5, 1.5]);
    near(point.eigenvalues, [2., 2., 0.]);
    assert_eq!(point.kind, CriticalKind::Degenerate);
}

#[test]
fn interpolation_reproduces_linear_hessian_of_a_cubic() {
    let v = field([6, 7, 8], |x, y, z| {
        x * x * y + 2. * x * z * z + 3. * y * y * z + x * y * z
    });
    let src = View::new(&v, Shape::new([6, 7, 8]).unwrap()).unwrap();
    for [x, y, z] in [
        [2.3, 1.7, 2.4],
        [2.5, 3.8, 1.9],
        [1.5, 4.2, 3.1],
        [6., 5., 4.],
    ] {
        let h = src.hessian_at(Point3 { x, y, z }).unwrap();
        near([h.xx, h.xy, h.xz], [2. * y, 2. * x + z, 4. * z + y]);
        near([h.yy, h.yz, h.zz], [6. * z, 6. * y + x, 4. * x]);
    }
}
