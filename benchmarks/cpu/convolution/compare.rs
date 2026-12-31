//! Single-threaded paired calls to independently compiled versions of the core.
#[path = "../../../tests/support/allocations.rs"]
mod allocations;
use std::{env, fs, hint::black_box, time::Instant};

fn read(name: &str) -> Vec<f32> {
    fs::read(name)
        .unwrap()
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect()
}

// Independent scalar walk, including both ends of all axes.
fn reference(a: &[f32], [d, h, w]: [usize; 3], k: &[f32], [z, y, x]: [usize; 3]) -> Vec<f32> {
    (0..a.len())
        .map(|i| {
            let p = [i / (w * h), i / w % h, i % w];
            let mut sum = 0f32;
            for (t, &weight) in k.iter().rev().enumerate() {
                let at = |v: usize, j: usize, n: usize| (v + j).wrapping_sub(n / 2);
                let iz = at(p[0], t / (y * x), z);
                let iy = at(p[1], t / x % y, y);
                let ix = at(p[2], t % x, x);
                if iz < d && iy < h && ix < w {
                    sum = a[(iz * h + iy) * w + ix].mul_add(weight, sum);
                }
            }
            sum
        })
        .collect()
}

fn run(launch: usize, case: &str, shape: [usize; 3], kernel: [usize; 3]) {
    let [d, h, w] = shape;
    let (a, k, expected) = if case == "planar" {
        let mut k = vec![1. / 32.; 9];
        k[4] = 6. / 32.;
        (read(&format!("{w}.in")), k, read(&format!("{w}.out")))
    } else {
        let a: Vec<_> = (0..d * h * w)
            .map(|i| ((i * 103) % 137) as f32 / 23. - 2.)
            .collect();
        let k: Vec<_> = (0..kernel.iter().product())
            .map(|i| ((i * 7) % 29) as f32 / 31. - 0.3)
            .collect();
        let expected = reference(&a, shape, &k, kernel);
        (a, k, expected)
    };
    assert_eq!(a.len(), d * h * w);
    assert_eq!(expected.len(), a.len());
    let mut dst = vec![0f32; a.len()];
    let hash = expected.iter().fold(0u64, |h, x| {
        h.rotate_left(9).wrapping_add(x.to_bits() as u64)
    });
    let ops = if case == "axis" {
        [base::axis, trial::axis]
    } else {
        [base::fixed, trial::fixed]
    };
    let mut calls = 1u128;
    for visit in 0..9 {
        let mut longest = 1;
        for position in 0..2 {
            let second = (launch + visit + position) % 2 == 1;
            dst.fill(f32::NAN);
            let op = ops[usize::from(second)];
            let before = (allocations::count(), allocations::bytes());
            let start = Instant::now();
            for _ in 0..calls {
                op(&a, shape, &k, kernel, black_box(&mut dst));
                black_box(&dst);
            }
            let ns = start.elapsed().as_nanos();
            assert_eq!(before, (allocations::count(), allocations::bytes()));
            longest = longest.max(ns);
            for (i, (x, y)) in dst.iter().zip(&expected).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "{case} index {i}");
            }
            let profile = if second { "trial" } else { "base" };
            let phase = ["first", "warmup", "sample"][visit.min(2)];
            let kw = kernel[2];
            let bytes = 4 * a.len();
            println!("{launch},{case},{d},{h},{w},{kw},{visit},{position},{profile},{phase},{ns},{calls},{bytes},0,0,0,{hash:016x}");
        }
        if visit == 1 {
            calls = (2_000_000 / longest).clamp(1, 1000);
        }
    }
}

fn main() {
    assert!(is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma"));
    let launch = env::args().nth(1).unwrap().parse().unwrap();
    println!("launch,case,d,h,w,kw,visit,position,profile,phase,elapsed_ns,calls,bytes_per_image,workspace_bytes,allocations,allocated_bytes,fingerprint");
    for w in [256, 512] {
        run(launch, "planar", [1, w, w], [1, 3, 3]);
    }
    run(launch, "volume3", [7, 64, 129], [3, 3, 3]);
    run(launch, "volume5", [5, 32, 65], [5, 5, 5]);
    run(launch, "axis", [1, 512, 512], [1, 1, 3]);
}
