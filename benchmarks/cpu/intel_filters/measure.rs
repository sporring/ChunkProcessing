//! Single-worker, same-address comparisons. Run after all compilation has finished.
#[path = "../../../tests/support/allocations.rs"]
mod allocations;
mod oracle;
use std::{hint::black_box, time::Instant};

fn measure(
    launch: usize,
    case: &str,
    shape: [usize; 3],
    src: &[f32],
    dst: &mut [f32],
    scratch: &mut [f32],
) {
    let [d, h, w] = shape;
    let count = if case.starts_with("axis") {
        case.as_bytes()[5] - b'0'
    } else {
        0
    };
    let taps: Vec<_> = (0..count).map(|i| (i as f32 - 1.25) / 13.).collect();
    let expected = oracle::expected(case, shape, src, &taps);
    let hash = expected.iter().fold(0u64, |h, x| {
        h.rotate_left(9).wrapping_add(x.to_bits() as u64)
    });
    let variants = [
        ("shipping", shipping::prepare(case, shape, src, &taps)),
        ("fma", fma::prepare(case, shape, src, &taps)),
        ("avx2", avx2::prepare(case, shape, src, &taps)),
        ("both", both::prepare(case, shape, src, &taps)),
        ("native", native::prepare(case, shape, src, &taps)),
        ("portable", portable::prepare(case, shape, src, &taps)),
    ];
    let n = variants[0].1 .0;
    let work = &mut scratch[..n];
    let mut calls = 1usize;
    for visit in 0..9 {
        let phase = ["first", "warmup", "sample"][visit.min(2)];
        let mut longest = 1;
        // Six balanced orders across six processes. Rotate on every visit.
        for (position, offset) in [0, 1, 5, 2, 4, 3].into_iter().enumerate() {
            let (name, (size, op)) = &variants[(launch - 1 + visit + offset) % 6];
            assert_eq!(n, *size);
            dst.fill(f32::NAN);
            work.fill(f32::NAN);
            let before = (allocations::count(), allocations::bytes());
            let start = Instant::now();
            for _ in 0..calls {
                op(black_box(dst), black_box(work));
                black_box(&dst);
            }
            let ns = start.elapsed().as_nanos() as usize;
            let allocs = allocations::count() - before.0;
            let bytes = allocations::bytes() - before.1;
            assert_eq!(allocs % calls, 0);
            assert_eq!(bytes % calls, 0);
            if !case.starts_with('d') {
                assert_eq!(allocs, 0);
            }
            longest = longest.max(ns);
            for (i, (x, y)) in dst.iter().zip(&expected).enumerate() {
                assert!(
                    x.is_finite() && x.to_bits() == y.to_bits(),
                    "{case} {shape:?} {name} [{i}] {x:?} expected {y:?}"
                );
            }
            println!("{launch},{case},{d},{h},{w},{name},{visit},{phase},{position},{ns},{calls},{},{},{},{hash:016x}",4*n,allocs/calls,bytes/calls);
        }
        if visit == 1 {
            calls = (1_000_000 / longest).clamp(1, 100);
        }
    }
}

fn main() {
    assert!(
        is_x86_feature_detected!("avx")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("avx2")
    );
    let launch = std::env::args().nth(1).unwrap().parse().unwrap();
    println!("launch,case,depth,height,width,profile,visit,phase,position,elapsed_ns,calls,workspace_bytes,allocations,allocated_bytes,fingerprint");
    for shape in [[1usize, 128, 128], [1, 512, 512], [9, 64, 129]] {
        let n = shape.iter().product();
        let a: Vec<_> = (0..n)
            .map(|i| ((i * 103 + i / 73 * 17) % 137) as f32 / 23. - 2.)
            .collect();
        let mut dst = vec![0.; n];
        let mut scratch = vec![0.; n + shape[1] * shape[2]];
        let mut cases = vec![
            "gauss",
            "gauss_reflect",
            "window",
            "compact",
            "f32_xyz",
            "f32_zyx",
            "f64_xyz",
            "dx",
            "dxx",
            "axisx3",
            "axisx9",
            "axisy3",
            "axisy9",
        ];
        if shape[0] > 1 {
            cases.extend(["dz", "axisz3", "axisz9"]);
        }
        let mut baseline = vec![0f32; n];
        for case in cases {
            measure(launch, case, shape, &a, &mut dst, &mut scratch);
            if case == "gauss" {
                baseline.copy_from_slice(&dst);
            } else if launch == 1
                && matches!(
                    case,
                    "window" | "compact" | "f32_xyz" | "f32_zyx" | "f64_xyz"
                )
            {
                let changed = dst
                    .iter()
                    .zip(&baseline)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                let delta = dst
                    .iter()
                    .zip(&baseline)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                eprintln!(
                    "{},{},{},{case},{changed},{delta:e}",
                    shape[0], shape[1], shape[2]
                );
                if case == "window" {
                    assert_eq!(changed, 0);
                }
            }
        }
    }
}
