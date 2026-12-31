//! Coordinate references independent of the block, span and rolling implementations.
use chunkprocessing::*;

fn same(x: f64, y: f64) {
    assert!(
        x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
        "{x:?} vs {y:?}"
    );
}

#[test]
fn independent_yz_planes() {
    let taps = [0.1f32, -0.23, 1.3, 0.07, -0.52];
    for [d, h, w] in [[1usize, 1, 131], [4, 3, 129], [7, 9, 65], [3, 7, 1]] {
        let s = Shape::new([d, h, w].map(|x| x as u64)).unwrap();
        let mut a: Vec<_> = (0..d * h * w).map(|i| (i % 43) as f32 / 13. - 1.).collect();
        a[0] = f32::INFINITY;
        a[w - 1] = f32::NAN;
        let planes: Vec<_> = a.chunks(h * w).map(<[_]>::to_vec).collect();
        let planes: Vec<_> = planes.iter().map(Vec::as_slice).collect();
        let src = PlaneWindow::new(s, 0, &planes).unwrap();
        for (axis, len, stride) in [(Axis::Y, h, w), (Axis::Z, d, h * w)] {
            for z in 0..d {
                let mut out = vec![42.; h * w + 1];
                convolve_axis_plane_into(src, z, axis, &taps, &mut out[..h * w]).unwrap();
                assert_eq!(out[h * w], 42.);
                for (j, &x) in out[..h * w].iter().enumerate() {
                    let i = z * h * w + j;
                    let p = i / stride % len;
                    let mut sum = 0.;
                    for (k, &t) in taps.iter().rev().enumerate() {
                        if let Some(q) = (p + k).checked_sub(2).filter(|&v| v < len) {
                            sum = a[i - p * stride + q * stride].mul_add(t, sum);
                        }
                    }
                    same(x.into(), sum.into());
                }
            }
        }
    }
}

fn grid<T: Copy>(data: &[T]) -> Vec<View<'_, T, 3>> {
    data.chunks(131)
        .enumerate()
        .flat_map(|(i, row)| {
            row.chunks(17).enumerate().map(move |(j, part)| {
                View::new(part, Shape::new([1, 1, part.len() as u64]).unwrap())
                    .unwrap()
                    .at([(i / 3) as u64, (i % 3) as u64, (17 * j) as u64])
                    .unwrap()
            })
        })
        .collect()
}

#[test]
fn typed_blocks_cross_owner_and_tail() {
    let s = Shape::new([2, 3, 131]).unwrap();
    macro_rules! check {
        ($t:ty,$wt:ty,$sum:ty,$sample:expr,$store:expr) => {{
            let a: Vec<$t> = (0..786usize).map($sample).collect();
            let cells = grid(&a);
            let k: Vec<$wt> = (0..27).map(|i| ((i * 5 % 17) as $wt - 7.) / 21.).collect();
            for src in [
                Window::whole(&a, s).unwrap(),
                Window::grid(s, Shape::new([1, 1, 17]).unwrap(), &cells).unwrap(),
            ] {
                let mut out = vec![37 as $t; 787];
                convolve_windowed_into(
                    src,
                    View::new(&k, Shape::new([3; 3]).unwrap()).unwrap(),
                    ViewMut::new(&mut out, s).unwrap(),
                )
                .unwrap();
                assert_eq!(out[786], 37 as $t);
                for (i, &v) in out[..786].iter().enumerate() {
                    let mut sum = 0 as $sum;
                    for j in 0..27i32 {
                        let z = (i / 393) as i32 + j / 9 - 1;
                        let y = (i / 131 % 3) as i32 + j / 3 % 3 - 1;
                        let x = (i % 131) as i32 + j % 3 - 1;
                        if (0..2).contains(&z) && (0..3).contains(&y) && (0..131).contains(&x) {
                            sum = (a[((z * 3 + y) * 131 + x) as usize] as $sum)
                                .mul_add(k[26 - j as usize] as $sum, sum);
                        }
                    }
                    same(v as f64, ($store)(sum) as f64);
                }
            }
        }};
    }
    check!(
        u16,
        f32,
        f32,
        |i| (i * 7919) as u16,
        |v: f32| v.round_ties_even() as u16
    );
    check!(
        i32,
        f32,
        f64,
        |i| (i as i32).wrapping_mul(123456789),
        |v: f64| v.round_ties_even() as i32
    );
    check!(
        f64,
        f64,
        f64,
        |i| match i {
            3 => f64::NAN,
            130 => f64::NEG_INFINITY,
            _ => i as f64 / 19.,
        },
        |v| v
    );
}

#[test]
fn gaussian_pair_and_compact_at_grid_cuts() {
    let s = Shape::new([1, 3, 131]).unwrap();
    let a: Vec<_> = (0..393).map(|i| (i % 53) as f32 / 11. - 1.).collect();
    let cells = grid(&a);
    let b = (-0.5f64).exp();
    for mode in [
        GaussianNumerics::FOUR_SIGMA_F64,
        GaussianNumerics::COMPACT_F32,
    ] {
        let plan = Gaussian::with_options([0., 1., 1.], Some([0, 1, 1]), mode)
            .unwrap()
            .boundary(Boundary::Constant(0.));
        let compact = mode == GaussianNumerics::COMPACT_F32;
        let mut expected = a.clone();
        for stride in if compact { [1, 131] } else { [131, 1] } {
            let prev = expected.clone();
            for (i, x) in expected.iter_mut().enumerate() {
                let len = if stride == 1 { 131 } else { 3 };
                let p = i / stride % len;
                let l = if p == 0 { 0. } else { prev[i - stride] };
                let r = if p + 1 == len { 0. } else { prev[i + stride] };
                if compact {
                    let b = b as f32;
                    let n = b + 1. + b;
                    *x = r.mul_add(b / n, prev[i].mul_add(1. / n, l.mul_add(b / n, 0.)));
                } else {
                    let n = b + 1. + b;
                    *x = (b / n).mul_add(l as f64 + r as f64, (1. / n).mul_add(prev[i] as f64, 0.))
                        as f32;
                }
            }
        }
        let n = plan.required_workspace(s).unwrap();
        for fragmented in [false, true] {
            let mut out = vec![0.; 393];
            let dst = ViewMut::new(&mut out, s).unwrap();
            let mut work = vec![71.; n + 1];
            if fragmented {
                let src = Window::grid(s, Shape::new([1, 1, 17]).unwrap(), &cells).unwrap();
                plan.convolve_windowed(src, &mut work[..n], dst).unwrap();
            } else {
                plan.convolve_with_workspace(View::new(&a, s).unwrap(), &mut work[..n], dst)
                    .unwrap();
            }
            assert_eq!(work[n], 71.);
            for (&x, &y) in out.iter().zip(&expected) {
                same(x.into(), y.into())
            }
        }
    }
}

#[test]
fn sobel_transverse_passes_match_across_seams() {
    // Reference uses two complete smoothing passes per component.
    let shape = Shape::new([4, 3, 131]).unwrap();
    let mut a: Vec<_> = (0..4 * 3 * 131)
        .map(|i| (i * 37 % 137) as f32 / 17. - 2.)
        .collect();
    a[35] = f32::INFINITY;
    a[131 + 16] = f32::NAN;
    let cells = grid(&a);
    let mut squares = vec![0f32; a.len()];
    for (axis, first, second) in [(2, 0, 1), (1, 0, 2), (0, 2, 1)] {
        let mut line = a.clone();
        for j in [first, second, axis] {
            let stride = [393, 131, 1][j];
            let len = [4, 3, 131][j];
            let prev = line.clone();
            for (i, v) in line.iter_mut().enumerate() {
                let p = i / stride % len;
                let l = if p == 0 { 0. } else { prev[i - stride] };
                let r = if p + 1 == len { 0. } else { prev[i + stride] };
                *v = if j == axis {
                    r - l
                } else {
                    r.mul_add(0.25, prev[i].mul_add(0.5, l * 0.25))
                };
            }
        }
        for (sum, v) in squares.iter_mut().zip(line) {
            *sum = v.mul_add(v, *sum);
        }
    }
    for src in [
        Window::whole(&a, shape).unwrap(),
        Window::grid(shape, Shape::new([1, 1, 17]).unwrap(), &cells).unwrap(),
    ] {
        let mut out = vec![37.; a.len()];
        derivatives::sobel_windowed_into(src, ViewMut::new(&mut out, shape).unwrap()).unwrap();
        for (&x, &y) in out.iter().zip(&squares) {
            same(x.into(), y.sqrt().into());
        }
    }
}

#[test]
fn integer_ties_and_clamps_at_singleton_height() {
    // Exactly half the center sample. Include Int32 values that cannot
    // survive an intermediate Float32 conversion.
    let shape = Shape::new([1, 7]).unwrap();
    let kernel = Shape::new([1, 3]).unwrap();
    macro_rules! check {
        ($src:expr, $weight:expr, $expected:expr) => {{
            let mut out = [0; 7];
            convolve_into(
                View::new(&$src, shape).unwrap(),
                View::new(&[0f32, $weight, 0.], kernel).unwrap(),
                ViewMut::new(&mut out, shape).unwrap(),
            )
            .unwrap();
            assert_eq!(out, $expected);
        }};
    }
    check!(
        [1u16, 3, 5, 7, 9, 11, 65535],
        0.5,
        [0, 2, 2, 4, 4, 6, 32768]
    );
    check!(
        [0u16, 1, 2, 32767, 32768, 32769, 65535],
        2.,
        [0, 2, 4, 65534, 65535, 65535, 65535]
    );
    check!(
        [-7i32, -5, -3, -1, 3, 33554434, i32::MAX],
        0.5,
        [-4, -2, -2, 0, 2, 16777217, 1073741824]
    );
    check!(
        [i32::MIN, -9, -3, 0, 3, 9, i32::MAX],
        2.,
        [i32::MIN, -18, -6, 0, 6, 18, i32::MAX]
    );
}
