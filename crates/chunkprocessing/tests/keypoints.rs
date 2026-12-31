use chunkprocessing::types::Point3;
use chunkprocessing::Shape;
use chunkprocessing::Vector3;
use chunkprocessing::View;
use chunkprocessing::ViewMut;
use chunkprocessing::{
    convolve_xy_plane_into,
    derivatives::gradient_plane_with_boundary_into,
    derivatives::{forstner_response3_into, harris_response3_into},
    geometry::{fast_extrema_plane_into, CriticalKind},
    Axis,
    Boundary::*,
};
use chunkprocessing::{PlaneWindow, SymmetricMatrix3};

fn score_into(
    src: SymmetricMatrix3<&[f32]>,
    harris_k: Option<f32>,
    dst: &mut [f32],
) -> Result<(), chunkprocessing::ImageError> {
    match harris_k {
        Some(k) => harris_response3_into(src, k, dst),
        None => forstner_response3_into(src, dst),
    }
}

#[test]
fn determinant_trace_and_cutoff() {
    let fixtures: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/keypoints.json")).unwrap();
    let score = |a: [f32; 6], kind| {
        let mut out = [-77.; 3];
        score_into(
            SymmetricMatrix3::from_array(a.each_ref().map(std::slice::from_ref)),
            kind,
            &mut out[1..2],
        )
        .unwrap();
        assert_eq!([out[0], out[2]], [-77.; 2]);
        out[1]
    };
    for case in fixtures.as_array().unwrap() {
        let a = std::array::from_fn(|i| case["tensor"][i].as_f64().unwrap() as f32);
        let det = case["det"].as_f64().unwrap();
        let trace = case["trace"].as_f64().unwrap();
        assert_eq!(score(a, Some(1. / 32.)), (det - trace.powi(3) / 32.) as f32);
        assert_eq!(
            score(a, None),
            if trace == 0. {
                0.
            } else {
                (det / trace) as f32
            }
        );
    }
    // At fixed trace the identity maximizes the PSD determinant.
    let identity = [1., 0., 0., 1., 0., 1.];
    assert!(score(identity, Some(0.04)) < 0.);
    assert!(score(identity, Some(0.005)) > 0.);
    assert_eq!(score([1.1; 6], Some(0.)), 0.);
    let at = 1e-12f32;
    // The xy term gives a nonzero determinant even at the exact cutoff.
    let cutoff = |t| score([0., 1., 0., 0., 0., t], None);
    assert_eq!(cutoff(at), 0.);
    assert_eq!(cutoff(at.next_up()), -1.);
    assert_eq!(cutoff(-1.), 0.);
    assert!(cutoff(f32::NAN).is_nan());
    let mut dst = [77.; 2];
    assert!(forstner_response3_into(SymmetricMatrix3::from_array([&[1.]; 6]), &mut dst).is_err());
    assert_eq!(dst, [77.; 2]);
    forstner_response3_into(SymmetricMatrix3::from_array([&[]; 6]), &mut []).unwrap();
}

#[test]
fn independent_expanded_determinant_and_partial_batches() {
    let data: [[f32; 137]; 6] = std::array::from_fn(|k| {
        std::array::from_fn(|i| {
            let v = ((i * 43 + k * 17 + i * k * 7) % 101) as f32 / 101. - 0.5;
            if matches!(k, 0 | 3 | 5) {
                v + 1.5
            } else {
                v
            }
        })
    });
    for kind in [Some(0.04), None] {
        let mut all = [0.; 137];
        let mut split = [0.; 137];
        score_into(
            SymmetricMatrix3::from_array(data.each_ref().map(|a| a.as_slice())),
            kind,
            &mut all,
        )
        .unwrap();
        for (i, dst) in split.chunks_mut(13).enumerate() {
            score_into(
                SymmetricMatrix3::from_array(
                    data.each_ref().map(|a| &a[i * 13..i * 13 + dst.len()]),
                ),
                kind,
                dst,
            )
            .unwrap();
        }
        assert_eq!(all.map(f32::to_bits), split.map(f32::to_bits));
        for (i, &value) in all.iter().enumerate() {
            let v = data.each_ref().map(|x| f64::from(x[i]));
            let [a, b, c, d, e, f] = v;
            let det = a * d * f + 2. * b * c * e - a * e * e - d * c * c - f * b * b;
            let t = a + d + f;
            let scale = 6. * v.into_iter().map(f64::abs).fold(0., f64::max).powi(3);
            let (expected, bound) = match kind {
                Some(k) => (
                    det - f64::from(k) * t.powi(3),
                    scale + f64::from(k) * t.powi(3),
                ),
                None => (det / t, scale / t),
            };
            assert!((expected - f64::from(value)).abs() <= 32. * f64::from(f32::EPSILON) * bound);
        }
    }
}

#[test]
fn strict_threshold_ties_nonfinite_and_capacity() {
    let mut p = [[0.; 9]; 3];
    let mut indices = [-1; 3];
    p[1][4] = 1.;
    let peaks = |p: &[[f32; 9]; 3], t, dst: &mut [i32]| {
        fast_extrema_plane_into(
            p.each_ref().map(|v| v.as_slice()),
            Shape::new([3, 3]).unwrap(),
            CriticalKind::Maximum,
            t,
            dst,
        )
        .unwrap()
    };
    assert_eq!(peaks(&p, 1., &mut indices[1..]), 1);
    assert_eq!(indices, [-1, 4, -1]);
    assert_eq!(peaks(&p, 1f64.next_up(), &mut indices), 0);
    assert_eq!(peaks(&p, f64::NAN, &mut indices), 0);
    for j in 0..27 {
        if j == 13 {
            continue;
        }
        for (v, n) in [(1., 0), (2., 0), (f32::NAN, 1)] {
            p[j / 9][j % 9] = v;
            assert_eq!(peaks(&p, 0.5, &mut indices), n);
        }
        p[j / 9][j % 9] = 0.;
    }
    p[1][4] = f32::NAN;
    assert_eq!(peaks(&p, f64::NEG_INFINITY, &mut indices), 0);
    p[1][4] = f32::INFINITY;
    assert_eq!(peaks(&p, f64::INFINITY, &mut indices), 1);
    p[2][8] = f32::INFINITY;
    assert_eq!(peaks(&p, 0., &mut indices), 0);
    let mut out = [-1; 17];
    let mut center = [0.; 35];
    for i in [8, 12, 24] {
        center[i] = 4.;
    }
    let planes = [&[0.; 35][..], &center, &[0.; 35]];
    assert!(fast_extrema_plane_into(
        planes,
        Shape::new([5, 7]).unwrap(),
        CriticalKind::Maximum,
        2.,
        &mut out[..14]
    )
    .is_err());
    assert!(fast_extrema_plane_into(
        planes,
        Shape::new([5, 6]).unwrap(),
        CriticalKind::Maximum,
        2.,
        &mut out
    )
    .is_err());
    assert!(fast_extrema_plane_into(
        planes,
        Shape::new([usize::MAX, 7].map(|n| n as u64)).unwrap(),
        CriticalKind::Maximum,
        2.,
        &mut out
    )
    .is_err());
    assert_eq!(out, [-1; 17]);
    assert_eq!(
        fast_extrema_plane_into(
            planes,
            Shape::new([5, 7]).unwrap(),
            CriticalKind::Maximum,
            2.,
            &mut out
        )
        .unwrap(),
        3
    );
    assert_eq!(&out[..3], &[8, 12, 24]);
    assert_eq!(out[3..], [-1; 14]);
    assert_eq!(
        fast_extrema_plane_into(
            [&[0.; 2]; 3],
            Shape::new([1, 2]).unwrap(),
            CriticalKind::Maximum,
            0.,
            &mut []
        )
        .unwrap(),
        0
    );
}

#[test]
fn physical_xy_edges_do_not_replace_z_neighbors() {
    for (h, w) in [(1, 1), (3, 1), (2, 4), (4, 137)] {
        let n = h * w;
        let src: Vec<_> = (0..n).map(|i| i as f32 + 1.).collect();
        let taps = [1., 2., 3., 5., 8., 13., 21.];
        for boundary in [Nearest, Constant(0.)] {
            for axis in [Axis::X, Axis::Y] {
                let mut out = vec![0.; n];
                convolve_xy_plane_into(
                    View::new(&src, Shape::new([h as u64, w as u64]).unwrap()).unwrap(),
                    axis,
                    &taps,
                    boundary,
                    ViewMut::new(&mut out, Shape::new([h as u64, w as u64]).unwrap()).unwrap(),
                )
                .unwrap();
                for (i, &actual) in out.iter().enumerate() {
                    let (step, len, pos) = if axis == Axis::X {
                        (1, w, i % w)
                    } else {
                        (w, h, i / w)
                    };
                    let mut expected = 0.;
                    for (k, tap) in taps.iter().rev().enumerate() {
                        let j = (pos + k) as isize - 3;
                        if boundary == Nearest || (0..len as isize).contains(&j) {
                            expected += tap
                                * src
                                    [i - pos * step + j.clamp(0, len as isize - 1) as usize * step];
                        }
                    }
                    assert_eq!(actual, expected);
                }
            }
        }
        let mut g: [Vec<f32>; 3] = std::array::from_fn(|_| vec![77.; n]);
        gradient_plane_with_boundary_into(
            PlaneWindow::new(
                Shape::new([3, h as u64, w as u64]).unwrap(),
                0,
                &[&vec![7.; n], &src, &vec![1.; n]],
            )
            .unwrap(),
            1,
            Nearest,
            Vector3(g.each_mut().map(Vec::as_mut_slice)),
        )
        .unwrap();
        for i in 0..n {
            assert_eq!(
                g[0][i],
                0.5 * ((i % w > 0) as u8 as f32 + (i % w + 1 < w) as u8 as f32)
            );
            assert_eq!(
                g[1][i],
                0.5 * w as f32 * ((i >= w) as u8 as f32 + (i + w < n) as u8 as f32)
            );
            assert_eq!(g[2][i], -3.);
        }
    }
}

#[test]
fn hessian_scores_and_replicated_diagonals() {
    use chunkprocessing::derivatives::{
        hessian_plane_with_boundary_into, laplacian_plane_with_boundary_into,
    };
    use chunkprocessing::derivatives::{hessian_response3_into, HessianResponse::*};
    for (m, a, b, c) in [
        ([4., 0., 0., -2., 0., 1.], 4., 2., 1.),
        ([1., 3., 0., 1., 0., 1.], 4., 2., 1.),
        ([2., 0., 0., 2., 0., -2.], 2., 2., 2.),
        ([1., 1., 1., 1., 1., 1.], 3., 0., 0.),
    ] {
        let src = SymmetricMatrix3::from_array(m.each_ref().map(std::slice::from_ref));
        for (kind, refval) in [
            (Blob, a * b * c),
            (Tube, b * c / (a + 1e-12)),
            (Sheet, a * c / (b + 1e-12)),
        ] {
            let mut dst = [77.; 3];
            hessian_response3_into(src, kind, 2., &mut dst[1..2]).unwrap();
            assert!((f64::from(dst[1]) - 64. * refval).abs() < 2e-5);
            assert_eq!([dst[0], dst[2]], [77.; 2]);
            assert!(hessian_response3_into(src, kind, 0., &mut dst[0..1]).is_err());
            assert_eq!(dst[0], 77.);
        }
    }
    for (h, w) in [(1, 1), (3, 4), (4, 137)] {
        let p: [Vec<f32>; 3] = std::array::from_fn(|z| {
            (0..h * w)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    (x * x + 2 * y * y + 3 * z * z + 4 * x * y + 8 * x * z + 12 * y * z) as f32
                })
                .collect()
        });
        let refs = p.each_ref().map(Vec::as_slice);
        let mut f: [Vec<f32>; 6] = std::array::from_fn(|_| vec![0.; h * w]);
        let mut lap = vec![0.; w * h];
        hessian_plane_with_boundary_into(
            PlaneWindow::new(Shape::new([3, h as u64, w as u64]).unwrap(), 0, &refs).unwrap(),
            1,
            Nearest,
            SymmetricMatrix3::from_array(f.each_mut().map(Vec::as_mut_slice)),
        )
        .unwrap();
        laplacian_plane_with_boundary_into(
            PlaneWindow::new(Shape::new([3, h as u64, w as u64]).unwrap(), 0, &refs).unwrap(),
            1,
            Nearest,
            [&mut lap],
        )
        .unwrap();
        for i in 0..h * w {
            let (x, y) = (i % w, i / w);
            let fx = (x.saturating_add(1).min(w - 1) - x.saturating_sub(1)) as f32 / 2.;
            let fy = ((y + 1).min(h - 1) - y.saturating_sub(1)) as f32 / 2.;
            assert_eq!(
                [f[1][i], f[2][i], f[4][i]],
                [4. * fx * fy, 8. * fx, 12. * fy]
            );
            assert_eq!(lap[i], f[0][i] + f[3][i] + 6.);
            if fx * fy == 1. {
                assert_eq!(lap[i], 12.);
            }
        }
    }
}

#[test]
fn dog_checks_every_neighbor_and_both_signs() {
    use chunkprocessing::geometry::scale_extrema_plane_into;
    let run = |p: &[[f32; 9]; 9], lo: bool, hi: bool, t: f64| {
        let plane = |j: usize| [p[j].as_slice(), p[j + 1].as_slice(), p[j + 2].as_slice()];
        let mut dst = [-1; 3];
        let count = scale_extrema_plane_into(
            lo.then(|| plane(0)),
            plane(3),
            hi.then(|| plane(6)),
            Shape::new([3, 3]).unwrap(),
            t,
            &mut dst[1..],
        )?;
        assert_eq!(dst, [-1, if count == 1 { 4 } else { -1 }, -1]);
        Ok::<usize, chunkprocessing::ImageError>(count)
    };
    for v in [-1., 1.] {
        let mut p = [[0.; 9]; 9];
        p[4][4] = v;
        assert!(run(&p, false, false, 0.).is_err());
        assert_eq!(run(&p, true, true, 1f64.next_up()).unwrap(), 0);
        for j in (0..81).map(|i| i * 37 % 81).filter(|&j| j != 40) {
            for factor in [1., 2.] {
                p[j / 9][j % 9] = v * factor;
                assert_eq!(run(&p, true, true, 1.).unwrap(), 0);
                assert_eq!(run(&p, false, true, 1.).unwrap(), usize::from(j < 27));
                assert_eq!(run(&p, true, false, 1.).unwrap(), usize::from(j >= 54));
            }
            p[j / 9][j % 9] = 0.;
            assert_eq!(run(&p, true, true, 1.).unwrap(), 1);
        }
    }
}

#[test]
fn hessian_rotated_spectra_and_batches() {
    use chunkprocessing::derivatives::{hessian_response3_into, HessianResponse::*};
    // Columns of Q are pairwise orthogonal with squared norm 9. Thus
    // Q diag(d) Q^T has exact eigenvalues 9*d, including degeneracies.
    let q = [[1., 2., -2.], [2., 1., 2.], [2., -2., -1.]];
    let mut fields: [Vec<f32>; 6] = std::array::from_fn(|_| Vec::new());
    let mut spectra = Vec::new();
    for d in [
        [4., -2., 1.],
        [2., -2., 2.],
        [1., 1., 1.],
        [11., -2., 0.],
        [8., 0., 0.],
        [0.; 3],
    ]
    .into_iter()
    .chain((0..133).map(|i| {
        [
            i as f64 - 71.,
            (i * 37 % 61) as f64 - 31.,
            (i * 5 % 23) as f64,
        ]
    })) {
        for (f, (a, b)) in fields
            .iter_mut()
            .zip([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)])
        {
            f.push((0..3).map(|k| q[a][k] * q[b][k] * d[k]).sum::<f64>() as f32);
        }
        let mut v = d.map(|x| 9. * x.abs());
        v.sort_by(|a, b| b.total_cmp(a));
        spectra.push(v);
    }
    for kind in [Blob, Tube, Sheet] {
        let mut out = vec![0.; spectra.len()];
        hessian_response3_into(
            SymmetricMatrix3::from_array(fields.each_ref().map(Vec::as_slice)),
            kind,
            1.,
            &mut out,
        )
        .unwrap();
        let mut split = out.clone();
        split.fill(99.);
        for (j, chunk) in split.chunks_mut(17).enumerate() {
            let i = j * 17;
            hessian_response3_into(
                SymmetricMatrix3::from_array(fields.each_ref().map(|f| &f[i..i + chunk.len()])),
                kind,
                1.,
                chunk,
            )
            .unwrap();
        }
        assert_eq!(out, split);
        for (&value, &[a, b, c]) in out.iter().zip(&spectra) {
            let want = match kind {
                Blob => a * b * c,
                Tube => b * c / (a + 1e-12),
                Sheet => a * c / (b + 1e-12),
            };
            assert!(
                (f64::from(value) - want).abs() <= 2e-5 * (1. + want),
                "{kind:?} {a} {b} {c}: {value}"
            );
        }
    }
}

#[test]
fn dog_is_independent_of_z_groups_and_workers() {
    const AREA: usize = 7 * 13;
    let scales: [Vec<Vec<f32>>; 3] = std::array::from_fn(|s| {
        (0..13)
            .map(|z| {
                (0..AREA)
                    .map(|i| ((z * 193 + i * 71 + s * 13 + z * s * i * 5) % 251) as f32 - 125.)
                    .collect()
            })
            .collect()
    });
    let select = |z: usize| {
        let triple = |s: usize| {
            [
                scales[s][z - 1].as_slice(),
                scales[s][z].as_slice(),
                scales[s][z + 1].as_slice(),
            ]
        };
        let mut dst = [-7; 55];
        let n = chunkprocessing::geometry::scale_extrema_plane_into(
            Some(triple(0)),
            triple(1),
            Some(triple(2)),
            Shape::new([7, 13]).unwrap(),
            10.,
            &mut dst,
        )
        .unwrap();
        assert!(dst[..n].windows(2).all(|p| p[0] < p[1]));
        assert!(dst[n..].iter().all(|&x| x == -7));
        dst[..n].iter().map(|&i| (z, i)).collect::<Vec<_>>()
    };
    let resident = (1..12).flat_map(select).collect::<Vec<_>>();
    assert!(!resident.is_empty());
    let split = std::thread::scope(|scope| {
        let groups = (1..12)
            .step_by(4)
            .map(|z| scope.spawn(move || (z..(z + 4).min(12)).flat_map(select).collect::<Vec<_>>()))
            .collect::<Vec<_>>();
        groups
            .into_iter()
            .flat_map(|job| job.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(resident, split);
}

#[test]
fn xy_stencils_validate_shared_boundary_before_writing() -> Result<(), chunkprocessing::ImageError>
{
    use chunkprocessing::{derivatives::laplacian_into, types::Boundary, ImageError};
    let line = [1., 3., 6.];
    let shape = Shape::new([1, 3])?;
    let domain = Shape::new([1, 1, 3])?;
    let table = [line.as_slice()];
    let planes = PlaneWindow::new(domain, 0, &table)?;
    for edge in [
        Boundary::Constant(f64::NAN),
        Boundary::Constant(f64::INFINITY),
    ] {
        let mut out = [77.; 3];
        assert_eq!(
            convolve_xy_plane_into(
                View::new(&line, shape)?,
                Axis::X,
                &[1., 2., 3.],
                edge,
                ViewMut::new(&mut out, shape)?
            ),
            Err(ImageError::Kernel)
        );
        assert_eq!(
            laplacian_into(
                View::new(&line, domain)?,
                edge,
                ViewMut::new(&mut out, domain)?
            ),
            Err(ImageError::Kernel)
        );
        let mut fields = [[77.; 3]; 3];
        assert_eq!(
            gradient_plane_with_boundary_into(
                planes,
                0,
                edge,
                Vector3(fields.each_mut().map(|p| &mut p[..]))
            ),
            Err(ImageError::Kernel)
        );
        assert_eq!(fields, [[77.; 3]; 3]);
        assert_eq!(out, [77.; 3]);
    }
    Ok(())
}

#[test]
fn point_orders_preserve_values_and_storage() {
    let point: chunkprocessing::Point3<f64> = Point3 {
        x: 1.25,
        y: -3.5,
        z: 7.,
    };
    assert_eq!(point.xyz(), [1.25, -3.5, 7.]);
    assert_eq!(point.zyx(), [7., -3.5, 1.25]);
    assert_eq!(size_of::<Point3<usize>>(), size_of::<[usize; 3]>());
}

#[test]
fn volume_extrema_preserve_scan_order_and_match_independent_planes(
) -> Result<(), chunkprocessing::ImageError> {
    use CriticalKind::*;
    let shape = Shape::new([5, 6, 8])?;
    let at = |z: usize, y: usize, x: usize| (z * 6 + y) * 8 + x;
    let mut a = [0_f32; 245];
    a[at(1, 2, 5)] = 4.;
    a[at(2, 3, 1)] = -4.;
    a[at(3, 4, 6)] = 3.;
    a[at(0, 1, 1)] = 20.;
    a[at(4, 4, 1)] = -30.;
    a[at(1, 4, 3)] = 2.;
    a[at(1, 4, 4)] = 2.;
    a[at(2, 2, 2)] = f32::NAN;
    a[240..].fill(40.);
    let src = View::new(&a, shape)?;
    for (kind, threshold, want) in [
        (Maximum, 3., vec![[1, 2, 5], [3, 4, 6]]),
        (Minimum, -4., vec![[2, 3, 1]]),
        (Unknown, 3., vec![[1, 2, 5], [2, 3, 1], [3, 4, 6]]),
        (Unknown, 4., vec![[1, 2, 5], [2, 3, 1]]),
        (Unknown, 0., vec![[1, 2, 5], [2, 3, 1], [3, 4, 6]]),
        (Minimum, (-4_f64).next_down(), vec![]),
        (Unknown, f64::NAN, vec![]),
    ] {
        let points: Vec<Point3<usize>> = src.fast_extrema(kind, threshold)?;
        assert_eq!(points.len(), want.len());
        for (&point, &[z, y, x]) in points.iter().zip(&want) {
            assert_eq!(point, Point3 { x, y, z });
            assert_eq!(point.xyz(), [x, y, z]);
            assert_eq!(point.zyx(), [z, y, x]);
        }
        let mut streamed = vec![];
        for z in 1..4 {
            let planes: [Vec<_>; 3] =
                std::array::from_fn(|i| a[(z + i - 1) * 48..(z + i) * 48].to_vec());
            let mut offsets = [-1; 25];
            let n = fast_extrema_plane_into(
                planes.each_ref().map(Vec::as_slice),
                Shape::new([6, 8])?,
                kind,
                threshold,
                &mut offsets,
            )?;
            assert!(offsets[n..].iter().all(|&x| x == -1));
            for &i in &offsets[..n] {
                streamed.push([z, i as usize / 8, i as usize % 8]);
            }
        }
        assert_eq!(streamed, want);
    }
    assert!(src.at([1, 0, 0])?.fast_extrema(Unknown, 0.).is_err());
    Ok(())
}

#[test]
fn scale_coordinates_compare_the_entire_neighborhood_at_real_endpoints(
) -> Result<(), chunkprocessing::ImageError> {
    let shape = Shape::new([4, 5, 7])?;
    let mut a = [0_f32; 140];
    let i = (2 * 5 + 2) * 7 + 3;
    a[i] = -3.;
    let src = View::new(&a, shape)?;
    let zero = View::new(&[0.; 140], shape)?;
    assert_eq!(
        src.scale_extrema(None, Some(zero), 3.)?,
        [Point3 { x: 3, y: 2, z: 2 }]
    );
    assert!(src
        .scale_extrema(Some(zero), None, 3_f64.next_up())?
        .is_empty());
    for dz in 1..=3 {
        for y in 1..=3 {
            for x in 2..=4 {
                let mut other = [0.; 140];
                other[(dz * 5 + y) * 7 + x] = -3.;
                let neighbor = View::new(&other, shape)?;
                assert!(src.scale_extrema(Some(neighbor), None, 0.)?.is_empty());
                assert!(src
                    .scale_extrema(Some(zero), Some(neighbor), 0.)?
                    .is_empty());
            }
        }
    }
    // A positive local minimum still qualifies on absolute contrast.
    let mut b = [9.; 140];
    b[i] = 2.;
    let other = View::new(&[9.; 140], shape)?;
    assert_eq!(
        View::new(&b, shape)?.scale_extrema(Some(other), Some(other), 2.)?,
        [Point3 { x: 3, y: 2, z: 2 }]
    );
    assert!(src.scale_extrema(None, None, 1.).is_err());
    for bad in [f64::NAN, -1., f64::INFINITY] {
        assert!(src.scale_extrema(None, Some(zero), bad).is_err());
    }
    let different = View::new(&a, Shape::new([5, 4, 7])?)?;
    assert!(src.scale_extrema(Some(different), None, 0.).is_err());
    assert!(src
        .scale_extrema(None, Some(zero.at([0, 1, 0])?), 0.)
        .is_err());
    for dims in [[1, 5, 7], [4, 2, 7], [4, 5, 1]] {
        let small = View::new(&a, Shape::new(dims)?)?;
        assert!(small.fast_extrema(CriticalKind::Unknown, 0.)?.is_empty());
        assert!(small.scale_extrema(None, Some(small), 0.)?.is_empty());
    }
    Ok(())
}
