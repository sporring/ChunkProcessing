// Compare only the changing strided passes. Reuse an identical RealFFT X
// plan, including the row copy, normalization and endpoint conventions.
use realfft::RealFftPlanner;
use rustfft::{num_complex::Complex32 as C, Fft, FftPlanner};
use std::time::Instant;
mod lanes;
mod portable;
mod old {
    use super::*;
    include!("gather.rs");
    pub fn pass(mut data: &mut [C], width: usize, fft: &dyn Fft<f32>, inv: bool, w: &mut [C]) {
        gather(std::slice::from_mut(&mut data), width, fft, inv, w)
    }
}
// Use the same RustFFT transfers as the engine for the grouped control.
use portable::group;
use portable::{gather, transfer};

fn strided(
    src: Option<&[C]>,
    mut data: &mut [C],
    width: usize,
    fft: &dyn Fft<f32>,
    inverse: bool,
    work: &mut [C],
) {
    gather(
        src,
        std::slice::from_mut(&mut data),
        width,
        fft,
        inverse,
        work,
    );
}

fn validate_lanes() {
    for n in [4usize, 8, 16, 32, 64, 128, 256, 512, 1024] {
        let l = lanes::Lanes::new(n);
        let mut w = vec![lanes::Four::default(); n];
        let input: Vec<_> = (0..4 * n)
            .map(|i| C::new((i % 31) as f32 / 31., (i % 19) as f32 / 19. - 0.5))
            .collect();
        let mut f = input.clone();
        l.transform::<false, 1>(&mut f, 4, &mut w);
        let mut diff = 0.;
        let mut norm = 0.;
        let mut max_error = 0f64;
        for k in 0..n {
            for j in 0..4 {
                let (mut re, mut im) = (0., 0.);
                for t in 0..n {
                    let (s, c) = (-std::f64::consts::TAU * (k * t) as f64 / n as f64).sin_cos();
                    let v = input[t * 4 + j];
                    re += v.re as f64 * c - v.im as f64 * s;
                    im += v.re as f64 * s + v.im as f64 * c;
                }
                let actual = f[k * 4 + j];
                let err = (actual.re as f64 - re).hypot(actual.im as f64 - im);
                diff += err * err;
                norm += re * re + im * im;
                max_error = max_error.max(err / (1. + re.hypot(im)));
                assert!(err / n as f64 <= 1e-5 * (1. + re.hypot(im) / n as f64));
            }
        }
        eprintln!(
            "n={n} direct_l2={} max_unscaled_error_over_1_plus_abs={max_error}",
            (diff / norm).sqrt()
        );
        assert!((diff / norm).sqrt() < 2e-5);
        if n <= 512 {
            assert!(max_error < 1e-5);
        }
        l.transform::<true, 1>(&mut f, 4, &mut w);
        for (&v, s) in f.iter().zip(input) {
            assert!((v - s).norm() < 1e-5);
        }
    }
}

fn pass(
    method: &str,
    data: &mut [C],
    width: usize,
    fft: &dyn Fft<f32>,
    inv: bool,
    w: &mut [C],
    lanes: &lanes::Lanes,
    vectors: &mut [lanes::Four],
) {
    match method {
        "original" => old::pass(data, width, fft, inv, w),
        "lanes" | "blocked" => {
            let wide = method == "blocked" && width >= 16 && width.is_multiple_of(16);
            match (inv, wide) {
                (true, true) => lanes.transform::<true, 4>(data, width, vectors),
                (false, true) => lanes.transform::<false, 4>(data, width, vectors),
                (true, false) => lanes.transform::<true, 1>(data, width, vectors),
                (false, false) => lanes.transform::<false, 1>(data, width, vectors),
            }
            let start = width - width % 4;
            if start != width {
                transfer::<1, _>(None, &mut [data], width, start..width, fft, inv, w);
            }
        }
        _ => strided(None, data, width, fft, inv, w),
    }
}

fn run(n: usize, rep: usize, visits: usize) {
    let k = n / 2 + 1;
    let input: Vec<_> = (0..n * n * n)
        .map(|i| ((71 * (i / (n * n)) + 137 * (i % (n * n))) % 503) as f32 / 503.0 - 0.5)
        .collect();
    let mut f = vec![C::default(); n * n * k];
    let mut spectrum = f.clone();
    let mut row = vec![0.0; n];
    let mut output = vec![0.0; input.len()];
    let mut reference = Vec::new();
    let r = RealFftPlanner::new().plan_fft_forward(n);
    let b = RealFftPlanner::new().plan_fft_inverse(n);
    let c = FftPlanner::new().plan_fft_forward(n);
    let inv = FftPlanner::new().plan_fft_inverse(n);
    let lanes = lanes::Lanes::new(n);
    let mut vectors = vec![lanes::Four::default(); n * 4];
    let methods = ["original", "grouped", "fused", "lanes", "blocked"];
    let scratch = |g: usize| {
        r.get_scratch_len().max(b.get_scratch_len()).max(
            g * n
                + c.get_inplace_scratch_len()
                    .max(inv.get_inplace_scratch_len()),
        )
    };
    let mut work = vec![C::default(); scratch(16)];
    for visit in 0..visits {
        for order in 0..methods.len() {
            let method = methods[if visit == 0 {
                order
            } else {
                (order + rep + visit) % methods.len()
            }];
            let g = match method {
                "original" => 8,
                "lanes" | "blocked" => 1,
                _ => group(n, n * k),
            };
            let w = &mut work[..scratch(g)];
            let t = Instant::now();
            for (s, d) in input.chunks_exact(n).zip(f.chunks_exact_mut(k)) {
                row.copy_from_slice(s);
                r.process_with_scratch(&mut row, d, w).unwrap();
            }
            let x = t.elapsed();
            for plane in f.chunks_exact_mut(n * k) {
                pass(method, plane, k, &*c, false, w, &lanes, &mut vectors);
            }
            let xy = t.elapsed();
            pass(method, &mut f, n * k, &*c, false, w, &lanes, &mut vectors);
            let xyz = t.elapsed();
            let t = Instant::now();
            if method != "fused" {
                spectrum.copy_from_slice(&f);
            }
            let copied = t.elapsed();
            if method == "fused" {
                strided(Some(&f), &mut spectrum, n * k, &*inv, true, w);
            } else {
                pass(
                    method,
                    &mut spectrum,
                    n * k,
                    &*inv,
                    true,
                    w,
                    &lanes,
                    &mut vectors,
                );
            }
            let z = t.elapsed();
            for plane in spectrum.chunks_exact_mut(n * k) {
                pass(method, plane, k, &*inv, true, w, &lanes, &mut vectors);
            }
            let zy = t.elapsed();
            for (s, d) in spectrum.chunks_exact_mut(k).zip(output.chunks_exact_mut(n)) {
                s[0].im = 0.;
                s[k - 1].im = 0.;
                b.process_with_scratch(s, d, w).unwrap();
                for v in d {
                    *v *= 1. / n as f32;
                }
            }
            let inverse = t.elapsed();
            if reference.is_empty() {
                reference = f.clone();
            }
            let (mut diff, mut norm) = (0., 0.);
            for (&a, &b) in f.iter().zip(&reference) {
                diff += (a.re as f64 - b.re as f64).powi(2) + (a.im as f64 - b.im as f64).powi(2);
                norm += (b.re as f64).powi(2) + (b.im as f64).powi(2);
            }
            let forward_err = (diff / norm).sqrt();
            let (mut diff, mut norm) = (0., 0.);
            for (&a, &b) in output.iter().zip(&input) {
                diff += (a as f64 - b as f64).powi(2);
                norm += (b as f64).powi(2);
            }
            let roundtrip = (diff / norm).sqrt();
            assert!(forward_err < 2e-5 && roundtrip < 2e-5);
            let table = if matches!(method, "lanes" | "blocked") {
                lanes.table_bytes()
            } else {
                0
            };
            let scratch_bytes = w.len() * 8
                + n * 4
                + match method {
                    "lanes" => n * 32,
                    "blocked" => n * 128,
                    _ => 0,
                };
            let copy_ns = if method == "fused" {
                0
            } else {
                copied.as_nanos()
            };
            println!("{n},{rep},{visit},{order},{method},{},{},{},{},{copy_ns},{},{},{},{},{scratch_bytes},{table},{forward_err},{roundtrip}",
              x.as_nanos(),(xy-x).as_nanos(),(xyz-xy).as_nanos(),xyz.as_nanos(),(z-copied).as_nanos(),(zy-z).as_nanos(),(inverse-zy).as_nanos(),inverse.as_nanos());
        }
    }
}

fn main() {
    validate_lanes();
    let args: Vec<_> = std::env::args()
        .skip(1)
        .map(|v| v.parse().unwrap())
        .collect();
    for &n in &args[2..] {
        run(n, args[0], args[1]);
    }
}
