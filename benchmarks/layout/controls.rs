//! Fixed-address diagnostic for other consumers of Window.
use chunkprocessing::{
    resampling::{affine_windowed_into, crop_windowed_into, resize_windowed_into, Interpolation},
    Boundary, Gaussian, GaussianNumerics, Shape, View, ViewMut, Window,
};
use std::time::Instant;

fn measure(
    input: [u64; 3],
    name: &str,
    src: &[f32],
    dims: [u64; 3],
    expected: &[f32],
    mut apply: impl FnMut(Window<f32, 3>, ViewMut<f32, 3>),
) {
    let shape = Shape::new(input).unwrap();
    let groups = [1, 2, 4, 8, 16, 32].map(|count| {
        let d = input[0] / count;
        src.chunks_exact(src.len() / count as usize)
            .enumerate()
            .map(|(i, a)| {
                View::new(a, Shape::new([d, input[1], input[2]]).unwrap())
                    .unwrap()
                    .at([i as u64 * d, 0, 0])
                    .unwrap()
            })
            .collect::<Vec<_>>()
    });
    // Extra controls compare full-height rows, arbitrary independent slabs and X seams.
    let extra = std::env::args().nth(1).as_deref() == Some("extra");
    let [_, h, w] = input;
    let pages: Vec<_> = src
        .chunks_exact((h * w) as usize)
        .take(if extra { input[0] as usize } else { 0 })
        .map(|p| p.to_vec())
        .collect();
    let separate: Vec<_> = pages
        .iter()
        .enumerate()
        .map(|(z, p)| {
            View::new(p, Shape::new([1, h, w]).unwrap())
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let mut z = 0;
    let uneven = [1, 3, 2, 7, 2, 1, 6, 9, 1].map(|d| {
        let start = z;
        z += d;
        View::new(
            &src[(start * h * w) as usize..],
            Shape::new([d, h, w]).unwrap(),
        )
        .unwrap()
        .at([start, 0, 0])
        .unwrap()
    });
    let halves = [0, w / 2].map(|x| {
        View::strided(
            &src[x as usize..],
            Shape::new([input[0], h, w / 2]).unwrap(),
            [(h * w) as usize, w as usize, 1],
        )
        .unwrap()
        .at([0, 0, x])
        .unwrap()
    });
    let mut out = vec![0.; expected.len()];
    for round in 0..=12 {
        for position in 0..groups.len() {
            let index = (round + position) % groups.len();
            let (label, axis, views) = match (extra, index) {
                (true, 1) => ("separate", 0, separate.as_slice()),
                (true, 2) => ("uneven", 0, uneven.as_slice()),
                (true, 3) => ("splitX", 2, halves.as_slice()),
                _ => (
                    ["1", "2", "4", "8", "16", "32"][index],
                    0,
                    groups[index].as_slice(),
                ),
            };
            out.fill(f32::NAN);
            let start = Instant::now();
            apply(
                Window::slabs(shape, axis, views).unwrap(),
                ViewMut::new(&mut out, Shape::new(dims).unwrap()).unwrap(),
            );
            let ns = start.elapsed().as_nanos();
            assert_eq!(out, expected);
            if extra {
                println!("{name},{w},{label},{round},{position},{ns}");
            } else {
                println!("{name},{label},{round},{position},{ns}");
            }
        }
    }
}

fn reference(dims: [u64; 3], sample: impl Fn([usize; 3]) -> f32) -> Vec<f32> {
    let [d, h, w] = dims.map(|v| v as usize);
    (0..d * h * w)
        .map(|i| sample([i / (h * w), i / w % h, i % w]))
        .collect()
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("extra") {
        println!("op,width,layout,round,position,ns");
        for w in [128, 256] {
            run([32, w, w]);
        }
    } else {
        println!("op,count,round,position,ns");
        run([32, 128, 128]);
    }
}

fn run(input: [u64; 3]) {
    let resized = [17, input[1] / 2 + 1, input[2] / 2 + 1];
    let [_, h, w] = input.map(|v| v as usize);
    let at = |[z, y, x]: [usize; 3]| ((z * h + y) * w) + x;
    let mut seed = 42u32;
    let src: Vec<_> = (0..Shape::new(input).unwrap().elements().unwrap())
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 27) as f32
        })
        .collect();
    let get = |p| src[at(p)];
    let crop = [30, input[1] - 8, input[2] - 8];
    let expected = reference(crop, |[z, y, x]| get([z + 1, y + 4, x + 4]));
    measure(input, "crop", &src, crop, &expected, |s, d| {
        crop_windowed_into(s, [1, 4, 4], d).unwrap()
    });

    // exp(-1 / (2 sigma^2)) = 1/2, giving [1, 2, 1]/4 after normalization.
    let sigma = (2. * std::f64::consts::LN_2).sqrt().recip();
    let extra = std::env::args().nth(1).as_deref() == Some("extra");
    for (name, axes) in [
        ("gauss_x", [0., 0., sigma]),
        ("gauss_z", [sigma, 0., 0.]),
        ("gauss_xyz", [sigma; 3]),
        ("gauss_y", [0., sigma, 0.]),
        ("reflect_xyz", [sigma; 3]),
    ] {
        let reflect = name == "reflect_xyz";
        if !extra && (reflect || name == "gauss_y") {
            continue;
        }
        let mode = if reflect {
            GaussianNumerics::FOUR_SIGMA_F64
        } else {
            GaussianNumerics::COMPACT_F32
        };
        let plan = Gaussian::with_options(axes, Some([1; 3]), mode)
            .unwrap()
            .boundary(if reflect {
                Boundary::Reflect
            } else {
                Boundary::default()
            });
        let mut work = vec![0.; plan.required_workspace(Shape::new(input).unwrap()).unwrap()];
        let mut expected = src.clone();
        for axis in (0..3).rev().filter(|&i| axes[i] != 0.) {
            expected = reference(input, |mut p| {
                let k = p[axis];
                let mut sum = 2. * expected[at(p)];
                if k > 0 || reflect {
                    p[axis] = k.saturating_sub(1);
                    sum += expected[at(p)];
                }
                if k + 1 < input[axis] as usize || reflect {
                    p[axis] = (k + 1).min(input[axis] as usize - 1);
                    sum += expected[at(p)];
                }
                sum * 0.25
            });
        }
        measure(input, name, &src, input, &expected, |s, d| {
            plan.convolve_windowed(s, &mut work, d).unwrap()
        });
    }

    // Exact endpoint coordinates. Evaluate the eight weights directly with integer numerators.
    let den = resized.map(|v| v as usize - 1);
    let shape = Shape::new(resized).unwrap();
    for (name, mode) in [
        ("nearest", Interpolation::Nearest),
        ("linear", Interpolation::Linear),
    ] {
        let expected = reference(resized, |p| {
            let num = std::array::from_fn::<_, 3, _>(|i| p[i] * (input[i] as usize - 1));
            if mode == Interpolation::Nearest {
                return get(std::array::from_fn(|i| (num[i] + den[i] / 2) / den[i]));
            }
            let mut sum = 0;
            for corner in 0..8 {
                let mut weight = 1;
                let q = std::array::from_fn(|i| {
                    let upper = (corner >> i) & 1;
                    let r = num[i] % den[i];
                    weight *= if upper == 1 { r } else { den[i] - r };
                    num[i] / den[i] + upper
                });
                if weight != 0 {
                    sum += weight * get(q) as usize;
                }
            }
            sum as f32 / den.iter().product::<usize>() as f32
        });
        measure(input, name, &src, resized, &expected, |s, d| {
            resize_windowed_into(s, shape, mode, d).unwrap()
        });
    }

    if extra {
        // X-dependent Z prevents assuming one set of owners for the entire row.
        let shear = [
            [1., 0., 0., 0.25],
            [0., 1., 0., 0.5],
            [1. / 16., 0., 1., 0.],
        ];
        let expected = reference(resized, |[z, y, x]| {
            let at_depth = |k| {
                let left = get([k, y, x]) + get([k, y + 1, x]);
                let right = get([k, y, x + 1]) + get([k, y + 1, x + 1]);
                (3. * left + right) / 8.
            };
            let k = z + x / 16;
            let f = (x % 16) as f32 / 16.;
            (1. - f) * at_depth(k) + f * at_depth(k + 1)
        });
        measure(input, "shear", &src, resized, &expected, |s, d| {
            affine_windowed_into(s, shear, 0., d).unwrap()
        });
    }
}
