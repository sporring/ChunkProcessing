//! Matched-address control for the M1 strided FFT CPU sweep.
#[path = "../../tests/support/fft_reference.rs"]
mod fft_reference;
use chunkprocessing::Shape;
use fft_reference::FftPlan;
#[path = "../../tests/support/allocations.rs"]
mod allocations;
#[allow(dead_code)]
#[path = "../../crates/chunkprocessing-fft/src/neon.rs"]
mod neon;
#[path = "../../crates/chunkprocessing-fft/src/portable.rs"]
mod portable;
use rustfft::{num_complex::Complex32 as C, Fft, FftPlanner};
use std::time::Instant;

fn fixture(n: usize, width: usize) -> (Vec<C>, Vec<C>) {
    let mut state = 37u32;
    let mut sample = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 16) as f32 / 65536. - 0.5
    };
    let src: Vec<_> = (0..n * width).map(|_| C::new(sample(), sample())).collect();
    let mut reference = FftPlan::new(Shape::new([1, 1, n as u64]).unwrap(), 1).unwrap();
    let mut line = vec![[0.; 2]; n];
    let mut oracle = vec![C::default(); src.len()];
    for j in 0..width {
        for (i, v) in line.iter_mut().enumerate() {
            let c = src[i * width + j];
            *v = [c.re, c.im];
        }
        reference.transform_in_place(&mut line, false).unwrap();
        for (i, &v) in line.iter().enumerate() {
            oracle[i * width + j] = C::new(v[0], v[1]);
        }
    }
    (src, oracle)
}

fn trial(
    n: usize,
    width: usize,
    page: usize,
    launch: usize,
    layout: &str,
    blocks: &mut [&mut [C]],
    src: &[C],
    oracle: &[C],
) {
    let mut offsets = std::collections::BTreeSet::new();
    for row in blocks.iter().flat_map(|b| b.chunks_exact(width)) {
        offsets.insert(row.as_ptr() as usize % page);
    }
    let offsets = offsets.len();
    let mut planner = FftPlanner::new();
    let plans = [planner.plan_fft_forward(n), planner.plan_fft_inverse(n)];
    let lanes = neon::Lanes::new(n);
    let mut work = vec![
        C::default();
        16 * n
            + plans
                .iter()
                .map(|p| p.get_inplace_scratch_len())
                .max()
                .unwrap()
    ];
    let mut expected = [vec![C::default(); src.len()], vec![C::default(); src.len()]];
    let mut have_bits = false;
    for visit in 0..8 {
        for order in 0..3 {
            let group = [4, 16, 0][(launch + visit + order) % 3];
            for (dst, s) in blocks
                .iter_mut()
                .zip(src.chunks_exact(if layout == "dense" { src.len() } else { width }))
            {
                dst.copy_from_slice(s);
            }
            for (d, target) in [oracle, src].into_iter().enumerate() {
                let inv = d == 1;
                let plan = &*plans[d];
                let len = if group == 0 {
                    16 * n + plan.get_inplace_scratch_len()
                } else {
                    group * n
                };
                let active = &mut work[..len];
                let before = allocations::count();
                let start = Instant::now();
                if group == 0 {
                    portable::gather(None, blocks, width, plan, inv, active);
                } else {
                    lanes.apply(None, blocks, width, inv, active);
                }
                let ns = start.elapsed().as_nanos();
                let allocs = allocations::count() - before;
                assert_eq!(allocs, 0);
                let mut sq = 0.;
                let mut norm = 0.;
                let mut k = 0;
                for &v in blocks.iter().flat_map(|b| b.iter()) {
                    if group != 0 {
                        if have_bits {
                            let e = expected[d][k];
                            assert!(
                                v.re.to_bits() == e.re.to_bits()
                                    && v.im.to_bits() == e.im.to_bits()
                            );
                        } else {
                            expected[d][k] = v;
                        }
                    }
                    let e = target[k];
                    sq += (f64::from(v.re) - f64::from(e.re)).powi(2)
                        + (f64::from(v.im) - f64::from(e.im)).powi(2);
                    norm += f64::from(e.re).powi(2) + f64::from(e.im).powi(2);
                    k += 1;
                }
                assert_eq!(k, target.len());
                let err = (sq / norm).sqrt();
                assert!(err < 2e-5);
                let method = match group {
                    0 => "rustfft",
                    4 => "four",
                    16 => "sixteen",
                    _ => unreachable!(),
                };
                let dir = ["forward", "inverse"][d];
                let bytes = len * size_of::<C>();
                println!("{launch},{n},{width},{layout},{offsets},{visit},{order},{method},{dir},{bytes},{ns},{allocs},{err}");
            }
            have_bits |= group != 0;
        }
    }
}

fn main() {
    let arg = |i| std::env::args().nth(i).unwrap().parse::<usize>().unwrap();
    let (page, launch) = (arg(1), arg(2));
    let unit = size_of::<C>();
    for n in [512, 256] {
        for width in [
            2047, 2048, 2049, 2044, 2040, 2052, 2064, 1920, 1536, 1024, 1023, 1025, 1020, 1008,
            960, 896, 769, 768, 767, 640, 512, 511, 384, 257, 256, 255, 4099,
        ] {
            if n == 256
                && !matches!(width, 2047..=2049 | 1023..=1025 | 767..=769 | 896 | 511..=512 | 384 | 255..=257)
            {
                continue;
            }
            let (src, oracle) = fixture(n, width);
            let run = |layout, blocks: &mut [&mut [C]]| {
                trial(n, width, page, launch, layout, blocks, &src, &oracle)
            };
            run("dense", &mut [&mut vec![C::default(); width * n]]);
            let mut rows = vec![vec![C::default(); width]; n];
            run(
                "planes",
                &mut rows.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
            );
            if n == 512 && (2047..=2049).contains(&width) {
                let mut owners = vec![vec![C::default(); 2049 + page / unit]; n];
                for (layout, step) in [("aligned", 0), ("staggered", 128)] {
                    let mut views = owners
                        .iter_mut()
                        .enumerate()
                        .map(|(i, row)| {
                            let addr = row.as_ptr() as usize;
                            let start = (page + (i * step) % page - addr % page) % page / unit;
                            let view = &mut row[start..start + width];
                            assert_eq!(view.as_ptr() as usize % page, (i * step) % page);
                            view
                        })
                        .collect::<Vec<_>>();
                    run(layout, &mut views);
                }
            }
        }
    }
}
