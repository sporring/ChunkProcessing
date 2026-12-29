//! Complete complex Z signals with independent planes and uneven slabs.
//! Also exercise the preserving XY inverse's strided Y pass in isolation.
use rustfft::{num_complex::Complex32 as C, Fft, FftPlanner};
use std::time::Instant;

mod portable;
mod old {
    use super::*;
    include!("gather.rs");
    pub fn pass(data: &mut [Vec<C>], width: usize, fft: &dyn Fft<f32>, inv: bool, w: &mut [C]) {
        gather(data, width, fft, inv, w)
    }
}
fn control_pass(
    method: &str,
    data: &mut [Vec<C>],
    dst: &mut [C],
    width: usize,
    fft: &dyn Fft<f32>,
    inv: bool,
    w: &mut [C],
) {
    if inv && matches!(method, "copy" | "fused") {
        assert_eq!(data.len(), 1);
        let src = if method == "copy" {
            dst.copy_from_slice(&data[0]);
            None
        } else {
            Some(&data[0][..])
        };
        portable::gather(src, &mut [dst], width, fft, true, w);
    } else if method == "original" {
        old::pass(data, width, fft, inv, w);
    } else {
        portable::gather(None, data, width, fft, inv, w);
    }
}

fn sample(i: usize) -> C {
    C::new(
        ((i * 137) % 503) as f32 / 503. - 0.5,
        ((i * 73) % 251) as f32 / 251. - 0.5,
    )
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let method = &args[0];
    let n: usize = args[1].parse().unwrap();
    let width: usize = args[2].parse().unwrap();
    let depth: usize = args[3].parse().unwrap();
    let plan = (method == "integrated").then(|| chunkprocessing::fft::Plan::complex_1d(n).unwrap());
    let control = plan.is_none().then(|| {
        let mut planner = FftPlanner::new();
        [planner.plan_fft_forward(n), planner.plan_fft_inverse(n)]
    });
    let count = |inv: bool| match &plan {
        Some(plan) if inv => plan.inverse_work_len(),
        Some(plan) => plan.forward_work_len(),
        None => {
            let g = if method == "original" {
                8
            } else {
                portable::group(n, 16)
            };
            g * n + control.as_ref().unwrap()[inv as usize].get_inplace_scratch_len()
        }
    };
    let mut work = vec![C::default(); count(false).max(count(true))];
    let mut input: Vec<_> = (0..n)
        .step_by(depth)
        .map(|start| vec![C::default(); depth.min(n - start) * width])
        .collect();
    let preserving = matches!(method.as_str(), "copy" | "fused");
    let mut dst = if preserving {
        vec![C::default(); width * n]
    } else {
        Vec::new()
    };
    for visit in 0..5 {
        for (i, v) in input.iter_mut().flatten().enumerate() {
            *v = sample(i);
        }
        let mut pass = |inv: bool| {
            if let Some(plan) = &plan {
                if inv {
                    plan.inverse_1d_in_place(&mut input, width, &mut work)
                } else {
                    plan.forward_1d_in_place(&mut input, width, &mut work)
                }
                .unwrap();
            } else {
                control_pass(
                    method,
                    &mut input,
                    &mut dst,
                    width,
                    &*control.as_ref().unwrap()[inv as usize],
                    inv,
                    &mut work,
                );
            }
        };
        let start = Instant::now();
        pass(false);
        let f = start.elapsed();
        pass(true);
        let b = start.elapsed() - f;
        if preserving {
            std::mem::swap(&mut input[0], &mut dst);
        }
        let mut err = 0f64;
        let mut norm = 0f64;
        for (i, v) in input.iter().flatten().enumerate() {
            let expected = sample(i);
            err += (*v - expected).norm_sqr() as f64;
            norm += expected.norm_sqr() as f64;
        }
        let rel = (err / norm).sqrt();
        assert!(rel < 2e-5);
        println!(
            "{method},{n},{width},{depth},{visit},{},{},{},{rel}",
            f.as_nanos(),
            b.as_nanos(),
            work.len() * 8
        );
    }
}
