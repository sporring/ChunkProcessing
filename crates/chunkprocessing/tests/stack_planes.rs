use chunkprocessing::{derivatives::*, morphology::*, resampling::*, *};
use Interpolation::*;

#[path = "../../../tests/support/views.rs"]
#[allow(dead_code)]
mod views;
use views::line;
#[test]
fn explicit_spacing_pair_and_euler() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/stack-planes.json")).unwrap();
    let row = |key: &str| serde_json::from_value::<Vec<i16>>(fixture[key].clone()).unwrap();
    let a = row("lower");
    let b = row("upper");
    let s = Shape::new([1, 3]).unwrap();
    let t = Shape::new([1, 6]).unwrap();
    let mut out = [99; 6];
    for (mode, key) in [(Nearest, "nearest_xy_z"), (Linear, "half_xy_z")] {
        resize_pair_into(
            [View::new(&a, s).unwrap(), View::new(&b, s).unwrap()],
            [0.5, 1.],
            0.5,
            mode,
            ViewMut::new(&mut out, t).unwrap(),
        )
        .unwrap();
        assert_eq!(out.as_slice(), row(key));
    }
    resample_plane_into(
        View::new(&a, s).unwrap(),
        [0.5, 1.],
        Linear,
        ViewMut::new(&mut out, t).unwrap(),
    )
    .unwrap();
    assert_eq!(out, [0, 0, 1, 2, 2, 0]);
    for (inverse, key) in [(true, "inverse_shift"), (false, "shift")] {
        euler_plane_into(
            View::new(&a, s).unwrap(),
            EulerPlane {
                center: [1.5, 0.],
                radians: 0.,
                translation: [1., 0.],
                inverse,
            },
            Linear,
            ViewMut::new(&mut out[..3], s).unwrap(),
        )
        .unwrap();
        assert_eq!(&out[..3], row(key));
    }
    let one = Shape::new([1, 1]).unwrap();
    resample_plane_into(
        View::new(&[7i16], one).unwrap(),
        [0.5, 1.],
        Linear,
        ViewMut::new(&mut out, t).unwrap(),
    )
    .unwrap();
    assert_eq!(out, [7, 0, 0, 0, 0, 0]);
    for invalid in [0., -1., f64::INFINITY, f64::NAN, f64::MAX] {
        assert!(resample_plane_into(
            View::new(&a, s).unwrap(),
            [invalid, 1.],
            Linear,
            ViewMut::new(&mut out, t).unwrap()
        )
        .is_err());
    }
    assert!(resize_pair_into(
        [View::new(&a, s).unwrap(), View::new(&a, s).unwrap()],
        [1., 1.],
        1.1,
        Nearest,
        ViewMut::new(&mut out, t).unwrap()
    )
    .is_err());
    assert_eq!(out, [7, 0, 0, 0, 0, 0]);
    let mut q = [0u32; 3];
    let u = [u32::MAX, 0, 3];
    resize_pair_into(
        [View::new(&u, s).unwrap(), View::new(&u, s).unwrap()],
        [1., 1.],
        0.75,
        Linear,
        ViewMut::new(&mut q, s).unwrap(),
    )
    .unwrap();
    assert_eq!(q, u);
    let mut f = [0.; 3];
    euler_plane_into(
        View::new(&[1.1f64, 2., 3.], s).unwrap(),
        EulerPlane {
            center: [0.; 2],
            radians: 0.,
            translation: [-0.5, 0.],
            inverse: false,
        },
        Nearest,
        ViewMut::new(&mut f, s).unwrap(),
    )
    .unwrap();
    assert_eq!(f, [1.1, 2., 3.]);
}

#[test]
fn borrowed_signed_distance() {
    let shape = Shape::new([7, 2, 3]).unwrap();
    let (n, l) = distance_scratch_for(shape, 2, 2).unwrap();
    assert_eq!((n, l), (36, 18));
    let mut f = vec![-3.; n + 1];
    let mut line = vec![-4.; l + 1];
    let mut data = [[0u8; 6]; 7];
    data[3][0] = 255;
    let planes = data.each_ref().map(|p| &p[..]);
    for batch in [1, 2] {
        for z in (0usize..7).step_by(batch) {
            let end = (z + batch).min(7);
            let mut out = [[99.; 7]; 2];
            let mut views = out.each_mut().map(|p| &mut p[..6]);
            signed_distance_slab_into(
                &planes[z.saturating_sub(2)..7.min(end + 2)],
                shape,
                2,
                z as u64,
                &mut f,
                &mut line,
                &mut views[..end - z],
            )
            .unwrap();
            for (i, p) in out[..end - z].iter().enumerate() {
                assert_eq!(p[6], 99.);
                for (j, &v) in p[..6].iter().enumerate() {
                    let sq = (z + i).abs_diff(3).pow(2) + (j / 3).pow(2) + (j % 3).pow(2);
                    if sq >= 4 {
                        assert!(v.is_nan());
                    } else {
                        assert_eq!(v, if sq == 0 { -1. } else { (sq as f32).sqrt() });
                    }
                }
            }
        }
    }
    assert_eq!((f[n], line[l]), (-3., -4.));
    let mut out = [77.; 6];
    assert!(signed_distance_slab_into(
        &planes[1..5],
        shape,
        2,
        3,
        &mut f,
        &mut line,
        &mut [&mut out]
    )
    .is_err());
    assert!(signed_distance_slab_into(
        &planes[1..6],
        shape,
        2,
        3,
        &mut f[..29],
        &mut line,
        &mut [&mut out]
    )
    .is_err());
    assert_eq!(out, [77.; 6]);
    assert!(distance_scratch_for(shape, 0, 1).is_err());
    assert!(distance_scratch_for(shape, 1, usize::MAX).is_err());
}

#[test]
fn stencil_composition() {
    for s in [[1, 1, 1], [2, 1, 4], [3, 4, 1], [5, 7, 9], [3, 5, 131]] {
        let [d, h, w] = s;
        for kind in 0..3 {
            let pixels = (0..d * h * w)
                .map(|i| {
                    let (x, y, z) = ((i % w) as f32, (i / w % h) as f32, (i / w / h) as f32);
                    match kind {
                        0 => {
                            x * x
                                + 2. * y * y
                                + 3. * z * z
                                + x * y
                                + 2. * x * z
                                + 3. * y * z
                                + 4. * x
                                - 7. * y
                                + 2. * z
                        }
                        1 => f32::from(i == d * h * w / 2),
                        _ => ((i * 97 % 79) as f32 - 29.1) * 1.12345,
                    }
                })
                .collect::<Vec<_>>();
            let planes = pixels.chunks_exact(w * h).collect::<Vec<_>>();
            for z in 0..d {
                let slab = &planes[z.saturating_sub(1)..(z + 2).min(d)];
                let src = chunkprocessing::PlaneWindow::new(
                    chunkprocessing::Shape::new(s.map(|n| n as u64)).unwrap(),
                    z.saturating_sub(1),
                    slab,
                )
                .unwrap();
                let mut g: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; h * w]);
                let mut hessian =
                    SymmetricMatrix3::from_array(std::array::from_fn(|_| vec![0.; h * w]));
                let mut l = vec![0.; h * w];
                gradient_plane_into(src, z, Vector3(g.each_mut().map(Vec::as_mut_slice))).unwrap();
                hessian_plane_into(src, z, hessian.as_mut_slices()).unwrap();
                let m = hessian.into_array();
                laplacian_plane_into(src, z, [&mut l]).unwrap();
                let axis = |p: &[&[f32]], a: Axis, second: bool| {
                    let mut r = vec![0.; h * w];
                    convolve_axis_plane_into(
                        chunkprocessing::PlaneWindow::new(
                            chunkprocessing::Shape::new(s.map(|n| n as u64)).unwrap(),
                            if a == Axis::Z { z.saturating_sub(1) } else { z },
                            p,
                        )
                        .unwrap(),
                        z,
                        a,
                        if second {
                            &[1., -2., 1.]
                        } else {
                            &[0.5, 0., -0.5]
                        },
                        &mut r,
                    )
                    .unwrap();
                    r
                };
                for (i, a) in [Axis::X, Axis::Y, Axis::Z].into_iter().enumerate() {
                    let p = if a == Axis::Z { slab } else { &planes[z..=z] };
                    assert_eq!(g[i], axis(p, a, false));
                    assert_eq!(m[[0, 3, 5][i]], axis(p, a, true));
                }
                assert_eq!(m[1], axis(&[&g[0]], Axis::Y, false));
                for (i, a) in [(2, Axis::X), (4, Axis::Y)] {
                    let work = slab
                        .iter()
                        .map(|p| axis(&[p], a, false))
                        .collect::<Vec<_>>();
                    assert_eq!(
                        m[i],
                        axis(
                            &work.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                            Axis::Z,
                            false
                        )
                    );
                }
                for (j, v) in l.iter().enumerate() {
                    assert_eq!(*v, m[0][j] + m[3][j] + m[5][j]);
                }
                if kind == 0 && z == 2 && d == 5 {
                    let j = 2 * w + 2;
                    assert_eq!(
                        m.iter().map(|p| p[j]).collect::<Vec<_>>(),
                        [2., 1., 2., 4., 3., 6.]
                    );
                    // d/dx = 2x + y + 2z + 4.
                    assert_eq!(g[0][j], 14.);
                }
            }
        }
    }
}

#[test]
fn additive_counts() {
    let mut bins = vec![0; 65536];
    bins[0] = 4;
    for _ in 0..2 {
        line(&[i16::MIN, -1, 0, i16::MAX])
            .accumulate_histogram_into(&mut bins)
            .unwrap();
    }
    assert_eq!(
        [bins[0], bins[32767], bins[32768], bins[65535]],
        [6, 2, 2, 2]
    );
    assert_eq!(Shape::new([0]), Err(ImageError::Extent));
    bins[1] = u64::MAX;
    assert_eq!(
        line(&[1u16]).accumulate_histogram_into(&mut bins),
        Err(ImageError::Overflow)
    );
    assert!(line(&[1u8]).accumulate_histogram_into(&mut bins).is_err());
    assert_eq!(bins[1], u64::MAX);
}
