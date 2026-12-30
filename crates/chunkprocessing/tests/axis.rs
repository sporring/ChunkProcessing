use chunkprocessing::PlaneWindow;
use chunkprocessing::Shape;
use chunkprocessing::View;
use chunkprocessing::ViewMut;
use chunkprocessing::{
    convolution::required_z_planes,
    convolve_axis_plane_into,
    Axis::{self, *},
    ImageError,
};

#[test]
fn clipped_windows_and_rejections() {
    assert_eq!(required_z_planes(3, 1, X, 63).unwrap(), 1..2);
    assert_eq!(required_z_planes(3, 0, Y, 7).unwrap(), 0..1);
    assert_eq!(required_z_planes(17, 2, Z, 13).unwrap(), 0..9);
    assert_eq!(
        required_z_planes(usize::MAX, usize::MAX - 1, Z, 63).unwrap(),
        usize::MAX - 32..usize::MAX
    );
    assert_eq!(required_z_planes(3, 1, X, 65).unwrap(), 1..2);
    for n in [0, 2, 64, usize::MAX] {
        assert_eq!(required_z_planes(3, 1, X, n), Err(ImageError::Kernel));
    }
    let row = [10f32, 20., 30.];
    let mut dst = [77.; 3];
    let table = [&row[..]];
    let src = PlaneWindow::new(Shape::new([3, 1, 3]).unwrap(), 1, &table).unwrap();
    assert_eq!(required_z_planes(3, 3, Z, 3), Err(ImageError::Bounds));
    assert_eq!(
        convolve_axis_plane_into(src, 1, X, &[1.], &mut dst[..2]),
        Err(ImageError::Buffer)
    );
    for taps in [&[][..], &[1.; 2], &[f32::NAN], &[1.; 66]] {
        assert!(convolve_axis_plane_into(src, 1, X, taps, &mut dst).is_err());
    }
    assert_eq!(
        convolve_axis_plane_into(src, 1, Z, &[1.; 3], &mut dst),
        Err(ImageError::Coverage)
    );
    assert_eq!(dst, [77.; 3]);
    convolve_axis_plane_into(src, 1, X, &[1.; 65], &mut dst).unwrap();
    assert_eq!(dst, [60.; 3]);
    convolve_axis_plane_into(src, 1, X, &[1., 2., 3.], &mut dst).unwrap();
    assert_eq!(dst, [40., 100., 120.]);
}
#[test]
fn z_support_crosses_independent_input_and_output_partitions() {
    let data: Vec<u16> = (1..=42).collect();
    let taps = [1., 2., 3., 4., 5.];
    let apply = |planes: &[&[u16]], z, dst: &mut [u16]| {
        let support = required_z_planes(7, z, Z, taps.len()).unwrap();
        convolve_axis_plane_into(
            PlaneWindow::new(
                Shape::new([7, 2, 3]).unwrap(),
                support.start,
                &planes[support],
            )
            .unwrap(),
            z,
            Z,
            &taps,
            dst,
        )
        .unwrap();
    };
    let contiguous: Vec<_> = data.chunks(6).collect();
    let mut expected = [0; 42];
    for (z, plane) in expected.chunks_mut(6).enumerate() {
        apply(&contiguous, z, plane);
    }
    // At the first pixel of Z=2 all five planes contribute, including
    // neighbors on both sides of the two-plane slab boundary.
    assert_eq!(expected[12], 5 + 4 * 7 + 3 * 13 + 2 * 19 + 25);
    for input_depth in [1, 2, 4, 7] {
        let owners: Vec<_> = data.chunks(input_depth * 6).map(<[_]>::to_vec).collect();
        let planes: Vec<_> = owners.iter().flat_map(|v| v.chunks(6)).collect();
        for output_depth in [1, 3, 5, 7] {
            for start in (0..7).step_by(output_depth) {
                let n = 6 * output_depth.min(7 - start);
                let mut out = vec![u16::MAX; n + 2];
                for (i, dst) in out[1..=n].chunks_mut(6).enumerate() {
                    apply(&planes, start + i, dst);
                }
                assert_eq!(&out[1..=n], &expected[start * 6..start * 6 + n]);
                assert_eq!([out[0], out[n + 1]], [u16::MAX; 2]);
            }
        }
    }
}

#[test]
fn fused_integer_axis_rounding() {
    let mut taps = [-3., -2., -1., 0., 1., 2., 3.].map(|x: f64| (-x * x / 2.).exp() as f32);
    let sum = taps.iter().sum::<f32>();
    for a in &mut taps {
        *a /= sum
    }
    for (axis, w, row, expected) in [
        (
            X,
            7,
            [12070u16, 64950, 5757, 24685, 29366, 62365, 49555],
            25501,
        ),
        (
            Y,
            1,
            [41578u16, 18487, 40871, 38259, 12279, 44097, 27252],
            31816,
        ),
    ] {
        let mut out = [0; 7];
        convolve_axis_plane_into(
            PlaneWindow::new(
                Shape::new([1, 7 / w, w].map(|n| n as u64)).unwrap(),
                0,
                &[&row],
            )
            .unwrap(),
            0,
            axis,
            &taps,
            &mut out,
        )
        .unwrap();
        assert_eq!(out[3], expected);
    }
    let a = [0u16, 1, 3, 5, 65535];
    let mut out = [0; 5];
    convolve_axis_plane_into(
        PlaneWindow::new(Shape::new([1, 1, 5]).unwrap(), 0, &[&a]).unwrap(),
        0,
        X,
        &[0.5],
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [0, 0, 2, 2, 32768]);
    for (tap, expected) in [(-1., 0), (2., 65535)] {
        convolve_axis_plane_into(
            PlaneWindow::new(Shape::new([1, 1, 5]).unwrap(), 0, &[&a]).unwrap(),
            0,
            Z,
            &[tap],
            &mut out,
        )
        .unwrap();
        assert_eq!(out[4], expected);
    }
}
#[test]
fn clipped_axis_profile_and_block_tails() {
    for w in [1, 3, 128, 131] {
        let (d, h) = (15, 9);
        let data: Vec<_> = (0..d * h * w)
            .map(|i| (i * 37 % 197) as f32 / 41. - 2.)
            .collect();
        let all: Vec<_> = data.chunks_exact(h * w).collect();
        for axis in [X, Y, Z] {
            for n in [1, 3, 5, 7, 9, 11, 13, 63, 65, 129] {
                let taps: Vec<_> = (0..n).map(|i| (i as f32 - 2.) / 11.).collect();
                for z in [0, 3, 7, 14] {
                    let mut out = vec![77.; h * w + 2];
                    let range = required_z_planes(d, z, axis, n).unwrap();
                    convolve_axis_plane_into(
                        PlaneWindow::new(
                            Shape::new([d as u64, h as u64, w as u64]).unwrap(),
                            range.start,
                            &all[range],
                        )
                        .unwrap(),
                        z,
                        axis,
                        &taps,
                        &mut out[1..=h * w],
                    )
                    .unwrap();
                    for i in 0..h * w {
                        let (coord, len, step) = match axis {
                            Axis::X => (i % w, w, 1),
                            Axis::Y => (i / w, h, w),
                            Axis::Z => (z, d, w * h),
                        };
                        let first = (n / 2).saturating_sub(coord);
                        let last = n.min(len - coord + n / 2);
                        let mut expected = 0.;
                        for (j, &tap) in taps[n - last..n - first].iter().rev().enumerate() {
                            let x = data[z * h * w + i + (j + first) * step - n / 2 * step];
                            expected = x.mul_add(tap, expected);
                        }
                        assert_eq!(
                            out[i + 1].to_bits(),
                            expected.to_bits(),
                            "{axis:?} w={w} z={z} i={i} n={n}"
                        );
                    }
                    assert_eq!((out[0], out[h * w + 1]), (77., 77.));
                }
            }
        }
    }
}

#[test]
fn short_x_fused_edges_lanes_and_tails() {
    use chunkprocessing::{convolve_xy_plane_into, Boundary::*};
    for w in [
        1, 2, 3, 4, 5, 8, 15, 16, 17, 33, 35, 36, 37, 67, 68, 69, 127, 128, 257, 511, 512, 513,
        515, 516, 517, 1023, 1024, 1025,
    ] {
        let n = 3 * w;
        let mut input = vec![0f32; n + 1];
        for (i, v) in input[1..].iter_mut().enumerate() {
            *v = [-16785408., 4097., -0., 0., -1.25, f32::MIN_POSITIVE, 0.3][i % 7];
        }
        let src = &input[1..];
        let mut dst = vec![123f32; n + 2];
        for taps in [&[0f32, 4097., 1.][..], &[1., 4097., 0., -0.5, 0.17]] {
            let r = taps.len() / 2;
            for boundary in [Constant(0.), Nearest] {
                convolve_xy_plane_into(
                    View::new(src, Shape::new([3, w as u64]).unwrap()).unwrap(),
                    X,
                    taps,
                    boundary,
                    ViewMut::new(&mut dst[1..=n], Shape::new([3, w as u64]).unwrap()).unwrap(),
                )
                .unwrap();
                for i in 0..n {
                    let mut sum = 0f32;
                    for (k, &t) in taps.iter().rev().enumerate() {
                        let j = (i % w + k) as isize - r as isize;
                        if boundary == Constant(0.) && !(0..w as isize).contains(&j) {
                            continue;
                        }
                        let x = j.clamp(0, w as isize - 1) as usize;
                        sum = src[i / w * w + x].mul_add(t, sum);
                    }
                    assert_eq!(dst[i + 1].to_bits(), sum.to_bits(), "{w} {i} {boundary:?}");
                }
                if w >= 2 && taps.len() == 3 {
                    assert_eq!(dst[2], 1.);
                }
                assert_eq!((dst[0], dst[n + 1]), (123., 123.));
            }
        }
    }
}

#[test]
fn short_x_signed_zero_at_the_final_tap() {
    // The negative half-subnormal tie rounds to negative zero.
    let values = [f32::from_bits(0x8000_0001); 131];
    let mut dst = [1f32; 131];
    let table = [values.as_slice()];
    let src = PlaneWindow::new(Shape::new([1, 1, 131]).unwrap(), 0, &table).unwrap();
    for taps in [&[0.5, 0., 0.][..], &[0.5, 0., 0., 0., 0.]] {
        convolve_axis_plane_into(src, 0, X, taps, &mut dst).unwrap();
        for (i, v) in dst.iter().enumerate() {
            let expected = if i + taps.len() / 2 < 131 {
                -0f32
            } else {
                0f32
            };
            assert_eq!(v.to_bits(), expected.to_bits(), "index {i}");
        }
    }
}
