use chunkprocessing::{
    convolve_xy_plane_into,
    filters::gradient_plane_with_boundary_into,
    keypoints::{strict_maxima_plane_into, tensor_response3_into, TensorResponse::*},
    Axis,
    PlaneBoundary::*,
};

#[test]
fn determinant_trace_and_cutoff() {
    let fixtures: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/keypoints.json")).unwrap();
    let score = |a: [f32; 6], kind| {
        let mut out = [-77.; 3];
        tensor_response3_into(a.each_ref().map(std::slice::from_ref), kind, &mut out[1..2])
            .unwrap();
        assert_eq!([out[0], out[2]], [-77.; 2]);
        out[1]
    };
    for case in fixtures.as_array().unwrap() {
        let a = std::array::from_fn(|i| case["tensor"][i].as_f64().unwrap() as f32);
        let det = case["det"].as_f64().unwrap();
        let trace = case["trace"].as_f64().unwrap();
        assert_eq!(
            score(a, Harris(1. / 32.)),
            (det - trace.powi(3) / 32.) as f32
        );
        assert_eq!(
            score(a, Forstner),
            if trace == 0. {
                0.
            } else {
                (det / trace) as f32
            }
        );
    }
    // At fixed trace the identity maximizes the PSD determinant.
    let identity = [1., 0., 0., 1., 0., 1.];
    assert!(score(identity, Harris(0.04)) < 0.);
    assert!(score(identity, Harris(0.005)) > 0.);
    assert_eq!(score([1.1; 6], Harris(0.)), 0.);
    let at = 1e-12f32;
    // The xy term gives a nonzero determinant even at the exact cutoff.
    let cutoff = |t| score([0., 1., 0., 0., 0., t], Forstner);
    assert_eq!(cutoff(at), 0.);
    assert_eq!(cutoff(at.next_up()), -1.);
    assert_eq!(cutoff(-1.), 0.);
    assert!(cutoff(f32::NAN).is_nan());
    let mut dst = [77.; 2];
    assert!(tensor_response3_into([&[1.]; 6], Forstner, &mut dst).is_err());
    assert_eq!(dst, [77.; 2]);
    tensor_response3_into([&[]; 6], Forstner, &mut []).unwrap();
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
    for kind in [Harris(0.04), Forstner] {
        let mut all = [0.; 137];
        let mut split = [0.; 137];
        tensor_response3_into(data.each_ref().map(|a| a.as_slice()), kind, &mut all).unwrap();
        for (i, dst) in split.chunks_mut(13).enumerate() {
            tensor_response3_into(
                data.each_ref().map(|a| &a[i * 13..i * 13 + dst.len()]),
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
                Harris(k) => (
                    det - f64::from(k) * t.powi(3),
                    scale + f64::from(k) * t.powi(3),
                ),
                Forstner => (det / t, scale / t),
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
        strict_maxima_plane_into([3, 3], p.each_ref().map(|v| v.as_slice()), t, dst).unwrap()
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
    assert!(strict_maxima_plane_into([5, 7], planes, 2., &mut out[..14]).is_err());
    assert!(strict_maxima_plane_into([5, 6], planes, 2., &mut out).is_err());
    assert!(strict_maxima_plane_into([usize::MAX, 7], planes, 2., &mut out).is_err());
    assert_eq!(out, [-1; 17]);
    assert_eq!(
        strict_maxima_plane_into([5, 7], planes, 2., &mut out).unwrap(),
        3
    );
    assert_eq!(&out[..3], &[8, 12, 24]);
    assert_eq!(out[3..], [-1; 14]);
    assert_eq!(
        strict_maxima_plane_into([1, 2], [&[0.; 2]; 3], 0., &mut []).unwrap(),
        0
    );
}

#[test]
fn physical_xy_edges_do_not_replace_z_neighbors() {
    for (h, w) in [(1, 1), (3, 1), (2, 4), (4, 137)] {
        let n = h * w;
        let src: Vec<_> = (0..n).map(|i| i as f32 + 1.).collect();
        let taps = [1., 2., 3., 5., 8., 13., 21.];
        for boundary in [Replicate, Zero] {
            for axis in [Axis::X, Axis::Y] {
                let mut out = vec![0.; n];
                convolve_xy_plane_into([h, w], &src, axis, &taps, boundary, &mut out).unwrap();
                for (i, &actual) in out.iter().enumerate() {
                    let (step, len, pos) = if axis == Axis::X {
                        (1, w, i % w)
                    } else {
                        (w, h, i / w)
                    };
                    let mut expected = 0.;
                    for (k, tap) in taps.iter().enumerate() {
                        let j = (pos + k) as isize - 3;
                        if boundary == Replicate || (0..len as isize).contains(&j) {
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
            [3, h, w],
            1,
            &[&vec![7.; n], &src, &vec![1.; n]],
            Replicate,
            g.each_mut().map(Vec::as_mut_slice),
        )
        .unwrap();
        for i in 0..n {
            assert_eq!(
                g[0][i],
                -0.5 * ((i % w > 0) as u8 as f32 + (i % w + 1 < w) as u8 as f32)
            );
            assert_eq!(
                g[1][i],
                -0.5 * w as f32 * ((i >= w) as u8 as f32 + (i + w < n) as u8 as f32)
            );
            assert_eq!(g[2][i], 3.);
        }
    }
}
