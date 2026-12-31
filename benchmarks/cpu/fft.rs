//! Exercise the public reusable plans with one worker. The untimed reference
//! uses the independent Float64 radix-2/Bluestein implementation.
#[path = "../../tests/support/fft_reference.rs"]
mod fft_reference;
use super::allocations;
use chunkprocessing::fft::{Complex32 as C, Plan};
use chunkprocessing::Shape;
use fft_reference::FftPlan;
use std::time::Instant;

fn timed(f: impl FnOnce()) -> u128 {
    let before = allocations::count();
    let start = Instant::now();
    f();
    let ns = start.elapsed().as_nanos().max(1);
    assert_eq!(
        allocations::count(),
        before,
        "FFT allocated during execution"
    );
    ns
}

struct Case {
    name: &'static str,
    shape: [usize; 3],
}

impl Case {
    fn record(
        &self,
        visit: usize,
        direction: &str,
        scratch: usize,
        ns: u128,
        actual: impl Iterator<Item = f32>,
        expected: &[f32],
    ) {
        let phase = match visit {
            0 => "first",
            1 => "warmup",
            _ => "sample",
        };
        let [d, h, w] = self.shape;
        let mut hash = 0u64;
        let (mut sq, mut norm) = (0., 0.);
        let mut actual = actual;
        for &y in expected {
            let x = actual.next().expect("short FFT output");
            hash = hash.rotate_left(9).wrapping_add(u64::from(x.to_bits()));
            sq += (f64::from(x) - f64::from(y)).powi(2);
            norm += f64::from(y).powi(2);
        }
        assert!(actual.next().is_none());
        let error = (sq / norm).sqrt();
        assert!(
            error < 2e-5,
            "{} {direction} relative L2 {error}",
            self.name
        );
        println!(
            "{}_{direction},{d},{h},{w},{scratch},{phase},{ns},1,0,{hash:016x},{error}",
            self.name
        );
    }
}

fn signal(len: usize) -> Vec<f32> {
    super::data(len)
        .into_iter()
        .map(|x| f32::from(x) / 65536. - 0.5)
        .collect()
}

fn real(n: usize, rows_only: bool, samples: usize) {
    let case = if rows_only {
        Case {
            name: "fft_x",
            shape: [1, 64, n],
        }
    } else {
        Case {
            name: "fft_xyz",
            shape: [n, n, 16],
        }
    };
    let shape = if rows_only { [1, 1, n] } else { case.shape };
    let [d, h, w] = shape;
    let spatial = d * h * w;
    let packed = d * h * (w / 2 + 1);
    let src = signal(case.shape.iter().product());
    let mut dst = vec![0.; src.len()];
    let mut spectrum = vec![C::default(); src.len() / spatial * packed];
    let mut oracle = vec![[0.; 2]; spectrum.len()];
    let mut reference = FftPlan::new(Shape::new(shape.map(|n| n as u64)).unwrap(), d).unwrap();
    for (a, b) in src
        .chunks_exact(spatial)
        .zip(oracle.chunks_exact_mut(packed))
    {
        reference.forward_real_into(a, b).unwrap();
    }
    let plan = Plan::real(Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap();
    let mut row = vec![0.; w];
    let mut work = vec![C::default(); plan.forward_work_len().max(plan.inverse_work_len())];
    for visit in 0..samples + 2 {
        let ns = timed(|| {
            for (a, b) in src
                .chunks_exact(spatial)
                .zip(spectrum.chunks_exact_mut(packed))
            {
                plan.forward_real_into(a, &mut row, &mut work, b).unwrap();
            }
        });
        case.record(
            visit,
            "forward",
            8 * plan.forward_work_len() + 4 * w,
            ns,
            spectrum.iter().flat_map(|v| [v.re, v.im]),
            oracle.as_flattened(),
        );
        let ns = timed(|| {
            for (a, b) in spectrum
                .chunks_exact_mut(packed)
                .zip(dst.chunks_exact_mut(spatial))
            {
                plan.inverse_real_destructive_into(a, &mut work, b).unwrap();
            }
        });
        case.record(
            visit,
            "inverse",
            8 * plan.inverse_work_len(),
            ns,
            dst.iter().copied(),
            &src,
        );
    }
}

fn strided(n: usize, width: usize, y: bool, samples: usize) {
    let src = signal(2 * n * width);
    let mut oracle = vec![[0.; 2]; n * width];
    let mut reference = FftPlan::new(Shape::new([1, 1, n as u64]).unwrap(), 1).unwrap();
    let mut line = vec![[0.; 2]; n];
    for j in 0..width {
        for (i, v) in line.iter_mut().enumerate() {
            let k = 2 * (i * width + j);
            *v = [src[k], src[k + 1]];
        }
        reference.transform_in_place(&mut line, false).unwrap();
        for (i, &v) in line.iter().enumerate() {
            oracle[i * width + j] = v;
        }
    }
    let plan = Plan::complex_1d(n).unwrap();
    let mut work = vec![C::default(); plan.forward_work_len().max(plan.inverse_work_len())];
    for planes in [false, true] {
        let case = match (y, planes) {
            (true, true) => break,
            (true, false) => Case {
                name: "fft_y",
                shape: [1, n, width],
            },
            (false, false) => Case {
                name: "fft_z_dense",
                shape: [n, 1, width],
            },
            (false, true) => Case {
                name: "fft_z_planes",
                shape: [n, 1, width],
            },
        };
        let mut data = if planes {
            vec![vec![C::default(); width]; n]
        } else {
            vec![vec![C::default(); width * n]]
        };
        for visit in 0..samples + 2 {
            for (v, x) in data.iter_mut().flatten().zip(src.as_chunks::<2>().0) {
                *v = C::new(x[0], x[1]);
            }
            for inverse in [false, true] {
                let ns = timed(|| {
                    if planes {
                        if inverse {
                            plan.inverse_1d_in_place(&mut data, width, &mut work)
                        } else {
                            plan.forward_1d_in_place(&mut data, width, &mut work)
                        }
                        .unwrap();
                    } else {
                        if inverse {
                            plan.inverse_in_place(&mut data[0], &mut work)
                        } else {
                            plan.forward_in_place(&mut data[0], &mut work)
                        }
                        .unwrap();
                    }
                });
                let (direction, expected) = if inverse {
                    ("inverse", src.as_slice())
                } else {
                    ("forward", oracle.as_flattened())
                };
                case.record(
                    visit,
                    direction,
                    8 * (if inverse {
                        plan.inverse_work_len()
                    } else {
                        plan.forward_work_len()
                    }),
                    ns,
                    data.iter().flatten().flat_map(|v| [v.re, v.im]),
                    expected,
                );
            }
        }
    }
}

pub(super) fn run(quick: bool, sweep: bool, samples: usize) {
    for n in [256, 512] {
        real(n, true, samples);
        strided(n, n / 2 + 1, true, samples);
        strided(n, 4099, false, samples);
        real(n, false, samples);
        if quick {
            break;
        }
    }
    if sweep {
        for n in [65, 64, 128, 1024] {
            strided(n, if n == 65 { 257 } else { 4099 }, false, samples);
            if quick {
                break;
            }
        }
        if !quick {
            for width in [1023, 1024, 1025, 2047, 2048, 2049] {
                strided(512, width, false, samples);
            }
        }
    }
}
