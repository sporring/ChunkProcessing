//! Compile against a916f28 and this checkout using GENERIC_CONVOLUTION.md at 2bb1331.
use chunkprocessing::PlaneWindow;
use chunkprocessing::{
    convolve_axis_plane_into, convolve_plane_into, convolve_windowed_into, Axis, Shape, View,
    ViewMut, Window,
};
use std::time::Instant;

const W: usize = 256;
const AREA: usize = W * W;
const BATCH: usize = 6;

type Route<'a, T> = (&'static str, &'a dyn Fn(&mut [T]));
fn measure<T: Copy + Default + PartialEq + std::fmt::Debug>(
    name: &str,
    k: usize,
    expected: &[T],
    routes: &[Route<T>],
) {
    let mut dst = vec![T::default(); AREA];
    for round in 0..=12 {
        for step in 0..routes.len() {
            let (route, apply) = routes[(round + step) % routes.len()];
            dst.fill(T::default());
            let start = Instant::now();
            for _ in 0..BATCH {
                apply(std::hint::black_box(&mut dst));
                std::hint::black_box(&dst);
            }
            let ns = start.elapsed().as_nanos();
            assert_eq!(dst, expected, "{name} {route}");
            println!("{name},{k},{round},{step},{route},{BATCH},{ns}");
        }
    }
}

// Dyadic weights keep the exact integer oracle valid in either precision.
fn pixel(i: usize) -> usize {
    (i * 31 + i / 57) % 97
}
fn oracle(k: usize, axis: bool) -> Vec<f64> {
    let d = if axis { 1 } else { k };
    let mut values = vec![0.; AREA];
    for (p, value) in values.iter_mut().enumerate() {
        let mut sum = 0;
        for i in 0..d * d * k {
            let y = (p / W + i / k % d).wrapping_sub(d / 2);
            let x = (p % W + i % k).wrapping_sub(k / 2);
            if y < W && x < W {
                sum += pixel((i / (k * d) * W + y) * W + x) * (1 + i % 3);
            }
        }
        *value = sum as f64 / 256.;
    }
    values
}

fn main() {
    println!("type,width,round,position,route,calls,batch_ns");
    macro_rules! case {
        ($t:ty,$w:ty,$old:ident,$fixed:ident) => {{
            for k in [3usize, 5] {
                let name = stringify!($t);
                let convert = |x: f64| {
                    if <$t as chunkprocessing::Scalar>::IS_INTEGER {
                        x.round_ties_even() as $t
                    } else {
                        x as $t
                    }
                };
                let owners: Vec<Vec<_>> = (0..k)
                    .map(|z| (0..AREA).map(|i| pixel(z * AREA + i) as $t).collect())
                    .collect();
                let taps: Vec<_> = (0..k * k * k).map(|i| (1 + i % 3) as $w / 256.).collect();
                let shape = [k, W, W];
                let dims = shape.map(|n| n as u64);
                let z = k / 2;
                let origin = [z as u64, 0, 0];
                let one = [1, W as u64, W as u64];
                let plane_shape = Shape::new(one).unwrap();
                let domain = Shape::new(dims).unwrap();
                // Match the historical control's sampling order outside the timed calls.
                let reversed: Vec<_> = taps.iter().copied().rev().collect();
                let axis_taps: Vec<_> = taps[..k].iter().copied().rev().collect();
                let kernel = View::new(&reversed, Shape::new([k as u64; 3]).unwrap()).unwrap();
                let planes: Vec<_> = owners
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        View::new(p, plane_shape)
                            .unwrap()
                            .at([i as u64, 0, 0])
                            .unwrap()
                    })
                    .collect();
                let window = Window::slabs(domain, 0, &planes).unwrap();
                let old_planes: Vec<_> = owners
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        baseline::ImageView::new(p, one)
                            .unwrap()
                            .at([i as u64, 0, 0])
                            .unwrap()
                    })
                    .collect();
                let old_window =
                    baseline::Window::slabs(baseline::Shape::new(dims).unwrap(), 0, &old_planes)
                        .unwrap();
                let old_kernel = baseline::ImageView::new(&taps, [k as u64; 3]).unwrap();
                let expected: Vec<_> = oracle(k, false).into_iter().map(convert).collect();
                measure(
                    name,
                    k,
                    &expected,
                    &[
                        ("old-plane", &|dst| {
                            baseline::$fixed(shape, z, &owners, [k; 3], &taps, dst).unwrap()
                        }),
                        ("plane", &|dst| {
                            convolve_plane_into(
                                PlaneWindow::from_owners(domain, 0, &owners).unwrap(),
                                z,
                                kernel,
                                dst,
                            )
                            .unwrap()
                        }),
                        ("old-window", &|dst| {
                            baseline::$old(
                                old_window,
                                old_kernel,
                                baseline::ImageViewMut::new(dst, one)
                                    .unwrap()
                                    .at(origin)
                                    .unwrap(),
                            )
                            .unwrap()
                        }),
                        ("window", &|dst| {
                            convolve_windowed_into(
                                window,
                                kernel,
                                ViewMut::new(dst, plane_shape).unwrap().at(origin).unwrap(),
                            )
                            .unwrap()
                        }),
                    ],
                );
                let expected: Vec<_> = oracle(k, true).into_iter().map(convert).collect();
                measure(
                    name,
                    k,
                    &expected,
                    &[
                        ("old-axis", &|dst| {
                            baseline::convolve_axis_plane_into(
                                shape,
                                0,
                                &owners[..1],
                                baseline::Axis::X,
                                &taps[..k],
                                dst,
                            )
                            .unwrap()
                        }),
                        ("axis", &|dst| {
                            convolve_axis_plane_into(
                                PlaneWindow::from_owners(domain, 0, &owners[..1]).unwrap(),
                                0,
                                Axis::X,
                                &axis_taps,
                                dst,
                            )
                            .unwrap()
                        }),
                    ],
                );
            }
        }};
    }
    case!(f32, f32, convolve_into, convolve_f32_plane_into);
    case!(u16, f32, correlate_wide_into, convolve_integer_plane_into);
    case!(i32, f32, correlate_wide_into, convolve_integer_plane_into);
}
