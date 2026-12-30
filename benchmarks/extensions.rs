//! Single-threaded resident CPU measurements. Verify all samples outside timing.
#[path = "../tests/support/fft_reference.rs"]
mod fft_reference;
use chunkprocessing::{
    color::map_rgb_into,
    convolution,
    derivatives::{partial_windowed_into, sobel_windowed_into},
    median::median_windowed_into,
    morphology::*,
    registration,
    resampling::*,
    types::Arithmetic,
    *,
};
use fft_reference::FftPlan;
use std::{hint::black_box, time::Instant};

fn measure<T>(
    op: &str,
    n: usize,
    dst: &mut T,
    mut compute: impl FnMut(&mut T),
    check: impl Fn(&T),
) {
    for trial in 0..6 {
        let start = Instant::now();
        compute(black_box(dst));
        let elapsed = start.elapsed().as_nanos();
        check(black_box(dst));
        println!("{op},{n},{trial},{elapsed}");
    }
}
fn main() {
    println!("operation,samples,trial,ns");
    let [d, h, w] = [32usize, 64, 128];
    let shape = Shape::new([d as u64, h as u64, w as u64]).unwrap();
    let n = shape.elements().unwrap();
    let x: Vec<f32> = (0..n).map(|i| (i % w) as f32).collect();
    let src = Window::whole(&x, shape).unwrap();
    let y = vec![4f32; n];
    let z = vec![0f32; n];
    let mut dst = vec![0f32; n];
    let packed: Vec<_> = (0..3 * n).map(|i| i as u8).collect();
    let invert = std::array::from_fn(|i| 255 - i as u8);
    let keep = std::array::from_fn(|i| i as u8);
    measure(
        "rgb_map",
        n,
        &mut vec![0; 3 * n],
        |out| map_rgb_into(&packed, [&invert, &keep, &keep], out).unwrap(),
        |out| {
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(
                    v,
                    if i % 3 == 0 {
                        255 - packed[i]
                    } else {
                        packed[i]
                    }
                )
            }
        },
    );
    measure(
        "magnitude",
        n,
        &mut dst,
        |out| Vector3::<&[f32]>([&x, &y, &z]).magnitude_into(out).unwrap(),
        |out| {
            for (&v, &a) in out.iter().zip(&x) {
                assert_eq!(v, (a * a + 16.).sqrt())
            }
        },
    );
    measure(
        "subtract",
        n,
        &mut dst,
        |out| {
            View::new(&x, shape)
                .unwrap()
                .arithmetic_into(3., Arithmetic::Subtract, ViewMut::new(out, shape).unwrap())
                .unwrap()
        },
        |out| {
            for (&v, &a) in out.iter().zip(&x) {
                assert_eq!(v, a - 3.)
            }
        },
    );
    let input: Vec<u16> = x.iter().map(|&v| v as u16).collect();
    let grid = Window::whole(&input, shape).unwrap();
    measure(
        "minimum",
        n,
        &mut vec![0; n],
        |out| minimum_windowed_into(grid, [true; 3], ViewMut::new(out, shape).unwrap()).unwrap(),
        |out| {
            for (&v, &a) in out.iter().zip(&input) {
                assert_eq!(v, a.saturating_sub(1))
            }
        },
    );
    let plan = convolution::Box::new([1; 3]).unwrap();
    let mut work = vec![0.; plan.required_workspace(shape).unwrap()];
    let available = |i: usize, len: usize| if i == 0 || i + 1 == len { 2. } else { 3. };
    measure(
        "box",
        n,
        &mut dst,
        |out| {
            plan.convolve_windowed::<f32>(src, &mut work, ViewMut::new(out, shape).unwrap())
                .unwrap()
        },
        |out| {
            for (i, &v) in out.iter().enumerate() {
                let col = i % w;
                let sum = if col == 0 {
                    1.
                } else if col + 1 == w {
                    (2 * w - 3) as f32
                } else {
                    3. * col as f32
                };
                let expected = sum * available(i / w % h, h) * available(i / w / h, d) / 27.;
                assert!((expected - v).abs() < 1e-5 * (1. + expected));
            }
        },
    );
    measure(
        "derivative_x",
        n,
        &mut dst,
        |out| partial_windowed_into(src, 2, 1, ViewMut::new(out, shape).unwrap()).unwrap(),
        |out| {
            for (i, &v) in out.iter().enumerate() {
                let col = i % w;
                assert_eq!(
                    v,
                    if col == 0 {
                        0.5
                    } else if col + 1 == w {
                        (w - 2) as f32 * -0.5
                    } else {
                        1.
                    }
                );
            }
        },
    );
    let edge = |i: usize, len: usize| {
        if i == 0 {
            1.
        } else if i + 1 == len {
            -1.
        } else {
            0f32
        }
    };
    measure(
        "sobel",
        n,
        &mut dst,
        |out| sobel_windowed_into(src, ViewMut::new(out, shape).unwrap()).unwrap(),
        |out| {
            for (i, &v) in out.iter().enumerate() {
                let (a, b, c) = (i % w, i / w % h, i / w / h);
                let u = edge(b, h);
                let t = edge(c, d);
                let row = 1. - u.abs() * 0.25;
                let layer = 1. - t.abs() * 0.25;
                let left = a.saturating_sub(1) as f32;
                let right = ((a + 1) % w) as f32;
                let avg = (left + right) * 0.25 + 0.5 * a as f32;
                let expected = (((right - left) * row * layer).powi(2)
                    + (u * avg * layer).powi(2)
                    + (t * avg * row).powi(2))
                .sqrt();
                assert_eq!(expected, v);
            }
        },
    );
    measure(
        "median",
        n,
        &mut dst,
        |out| {
            median_windowed_into(src, 1, &mut [0.; 27], ViewMut::new(out, shape).unwrap()).unwrap()
        },
        |out| {
            for (i, &v) in out.iter().enumerate() {
                let count = available(i / w % h, h) * available(i / w / h, d);
                let col = i % w;
                let expected = if count == 4. || col == 0 || (col + 1 == w && count == 6.) {
                    0.
                } else if count == 6. || col + 1 == w {
                    (col - 1) as f32
                } else {
                    col as f32
                };
                assert_eq!(v, expected);
            }
        },
    );
    let image = View::new(&input, shape).unwrap();
    measure(
        "histogram",
        n,
        &mut vec![0; 65536],
        |bins| image.histogram_into(bins).unwrap(),
        |bins| {
            for (i, &v) in bins.iter().enumerate() {
                assert_eq!(v, if i < w { (d * h) as u64 } else { 0 })
            }
        },
    );
    measure(
        "resize",
        n,
        &mut dst,
        |out| {
            resize_windowed_into(
                src,
                shape,
                Interpolation::Linear,
                ViewMut::new(out, shape).unwrap(),
            )
            .unwrap()
        },
        |out| assert_eq!(*out, x),
    );
    let tensor = StructureTensor::new(None, None).unwrap();
    let mut scratch = vec![0.; tensor.required_workspace(shape, src.region()).unwrap()];
    let mut components: [Vec<f32>; 6] = std::array::from_fn(|_| vec![0.; n]);
    measure(
        "tensor_no_smoothing",
        n,
        &mut components,
        |out| {
            tensor
                .apply_windowed(
                    src,
                    &mut scratch,
                    SymmetricMatrix3::from_array(
                        out.each_mut().map(|s| ViewMut::new(s, shape).unwrap()),
                    ),
                )
                .unwrap()
        },
        |out| {
            for i in 0..n {
                let col = i % w;
                let dx = 0.5 * (col.saturating_sub(1) as f32 - ((col + 1) % w) as f32);
                let dy = -0.5 * edge(i / w % h, h) * col as f32;
                let dz = -0.5 * edge(i / w / h, d) * col as f32;
                for (p, value) in
                    out.iter()
                        .zip([dx * dx, dx * dy, dx * dz, dy * dy, dy * dz, dz * dz])
                {
                    assert_eq!(p[i], value);
                }
            }
        },
    );
    let mask: Vec<_> = (0..n).map(|i| (i % 2) as u8).collect();
    let masks = Window::whole(&mask, shape).unwrap();
    let mut parents = vec![0; label_workspace_len(shape).unwrap()];
    measure(
        "labels",
        n,
        &mut vec![0; n],
        |out| {
            connected_components_windowed_into(
                masks,
                &mut parents,
                ViewMut::new(out, masks.shape()).unwrap(),
            )
            .unwrap();
        },
        |out| {
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(
                    v,
                    if i % 2 == 0 {
                        0
                    } else {
                        (i % w / 2 + 1) as u32
                    }
                )
            }
        },
    );
    let mut edt = DistanceWorkspace::new(shape, 4, 3).unwrap();
    measure(
        "distance",
        n,
        &mut dst,
        |out| {
            for (i, slab) in out.chunks_mut(4 * h * w).enumerate() {
                let view = ViewMut::new(slab, Shape::new([4, h as u64, w as u64]).unwrap())
                    .unwrap()
                    .at([4 * i as u64, 0, 0])
                    .unwrap();
                edt.signed_windowed_into(masks, view).unwrap();
            }
        },
        |out| {
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(v, if i % 2 == 0 { 1. } else { -1. })
            }
        },
    );
    let mut fft = FftPlan::new(Shape::new([d as u64, h as u64, w as u64]).unwrap(), d).unwrap();
    let mut spectrum = vec![[0.; 2]; d * h * (w / 2 + 1)];
    measure(
        "packed_fft_roundtrip",
        n,
        &mut dst,
        |out| {
            fft.forward_real_into(&x, &mut spectrum).unwrap();
            fft.inverse_real_into(&mut spectrum, out).unwrap();
        },
        |out| {
            for (&a, &b) in out.iter().zip(&x) {
                assert!((a - b).abs() < 1e-5 * (1. + b.abs()));
            }
        },
    );
    let fixed: Vec<_> = (0..32)
        .map(|i| Point3::from([i as f64, (i % 7) as f64, (i % 5) as f64]))
        .collect();
    let moving: Vec<_> = fixed
        .iter()
        .map(|p| Point3::from([p.x + 3., p.y - 2., p.z + 1.]))
        .collect();
    measure(
        "registration",
        fixed.len(),
        &mut Affine3::from_rows([[0.; 4]; 3]),
        |out| {
            *out = registration::register(&fixed, &moving, registration::Options::default())
                .unwrap()
                .forward
        },
        |out| {
            for (&a, &b) in fixed.iter().zip(&moving) {
                assert_eq!(out.transform(a), b)
            }
        },
    );
}
