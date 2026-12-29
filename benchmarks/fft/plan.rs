//! Resident Float32 real FFT, one worker. Validation is outside timed sections.
#[path = "../../tests/support/fft_reference.rs"]
mod fft_reference;
use chunkprocessing::fft::{Complex32 as C, Plan};
use chunkprocessing::Shape;
use fft_reference::FftPlan;
use std::time::Instant;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

fn check(values: impl Iterator<Item = (f32, f32)>) {
    let (sq, norm) = values.fold((0., 0.), |(a, b), (x, y)| {
        (a + (x as f64 - y as f64).powi(2), b + (y as f64).powi(2))
    });
    assert!(sq.sqrt() < 2e-5 * norm.sqrt());
}

fn run([d, h, w]: [usize; 3]) {
    let cols = h * (w / 2 + 1);
    let src: Vec<_> = (0..d * h * w)
        .map(|i| ((i * 137) % 503) as f32 / 503. - 0.5)
        .collect();
    let mut dst = vec![0.; src.len()];
    let mut reference = vec![[0.; 2]; d * cols];
    let mut dense = vec![C::default(); d * cols];
    let mut slabs = vec![vec![C::default(); cols]; d];
    let mut row = vec![0.; w];
    let t = Instant::now();
    let mut old = FftPlan::new(Shape::new([d as u64, h as u64, w as u64]).unwrap(), d).unwrap();
    let old_ms = ms(t);
    let t = Instant::now();
    let xyz = Plan::real(Shape::new([d as u64, h as u64, w as u64]).unwrap()).unwrap();
    let xyz_ms = ms(t);
    let t = Instant::now();
    let xy = Plan::real(Shape::new([1, h as u64, w as u64]).unwrap()).unwrap();
    let z = Plan::complex_1d(d).unwrap();
    let plans = [old_ms, xyz_ms, ms(t)];
    let count = |p: &Plan| p.work_len(false).max(p.work_len(true));
    let mut work = vec![C::default(); count(&xyz).max(count(&xy)).max(count(&z))];
    let mut expected = vec![[0.; 2]; d * cols];
    FftPlan::new(Shape::new([d as u64, h as u64, w as u64]).unwrap(), d)
        .unwrap()
        .forward_real_into(&src, &mut expected)
        .unwrap();
    let verify = |(a, b): (&C, &[f32; 2])| [(a.re, b[0]), (a.im, b[1])];
    for round in 0..6 {
        for j in 0..3 {
            let id = (j + round) % 3;
            let t = Instant::now();
            match id {
                0 => old.forward_real_into(&src, &mut reference).unwrap(),
                1 => xyz
                    .forward_real_into(&src, &mut row, &mut work, &mut dense)
                    .unwrap(),
                _ => {
                    for (s, f) in src.chunks_exact(w * h).zip(&mut slabs) {
                        xy.forward_real_into(s, &mut row, &mut work, f).unwrap();
                    }
                    z.complex_1d_in_place(&mut slabs, cols, false, &mut work)
                        .unwrap();
                }
            }
            let fwd = ms(t);
            match id {
                0 => assert_eq!(reference, expected),
                1 => check(dense.iter().zip(&expected).flat_map(verify)),
                _ => check(slabs.iter().flatten().zip(&expected).flat_map(verify)),
            }
            let t = Instant::now();
            match id {
                0 => old.inverse_real_into(&mut reference, &mut dst).unwrap(),
                1 => xyz
                    .inverse_real_consume(&mut dense, &mut work, &mut dst)
                    .unwrap(),
                _ => {
                    z.complex_1d_in_place(&mut slabs, cols, true, &mut work)
                        .unwrap();
                    for (f, s) in slabs.iter_mut().zip(dst.chunks_exact_mut(w * h)) {
                        xy.inverse_real_consume(f, &mut work, s).unwrap();
                    }
                }
            }
            let inv = ms(t);
            check(dst.iter().copied().zip(src.iter().copied()));
            println!(
                "{w}x{h}x{d},{},{round},{:.5},{fwd:.5},{inv:.5}",
                ["legacy", "dense", "split"][id],
                plans[id]
            );
        }
    }
}
fn main() {
    println!("xyz,method,round,plan_ms,forward_ms,inverse_ms");
    for shape in [
        [7, 65, 97],
        [32, 96, 128],
        [128, 128, 128],
        [32, 512, 512],
        [256, 256, 256],
    ] {
        run(shape)
    }
}
