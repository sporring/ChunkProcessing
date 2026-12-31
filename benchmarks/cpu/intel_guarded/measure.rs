//! Single-worker, same-address comparisons. Run after all compilation has finished.
#[path = "../../../tests/support/allocations.rs"]
mod allocations;
#[path = "../intel_filters/oracle.rs"]
mod filters;
#[path = "../intel_candidates/oracle.rs"]
mod oracle;
use std::{hint::black_box, time::Instant};

type Op<'a, T> = (usize, Box<dyn Fn(&mut [T], &mut [f32]) + 'a>);
macro_rules! variants {
    ($method:ident, $($arg:expr),*) => {
        [
            ("shipping", shipping::$method($($arg),*)),
            ("guarded", guarded::$method($($arg),*)),
            ("portable", portable::$method($($arg),*)),
        ]
    };
}
fn measure<T: Copy + std::fmt::Debug>(
    launch: usize,
    case: &str,
    shape: [usize; 3],
    expected: Vec<T>,
    variants: [(&str, Op<T>); 3],
    poison: T,
    bits: impl Fn(T) -> u64,
) {
    let [d, h, w] = shape;
    let dst = &mut vec![poison; expected.len()][..];
    let hash = expected
        .iter()
        .fold(0u64, |h, &x| h.rotate_left(9).wrapping_add(bits(x)));
    let mut scratch = vec![0.; variants[0].1 .0];
    let n = variants[0].1 .0;
    let work = &mut scratch[..n];
    let mut calls = 1usize;
    for visit in 0..9 {
        let phase = ["first", "warmup", "sample"][visit.min(2)];
        let mut longest = 1;
        // Six balanced orders across six processes. Rotate on every visit.
        let orders = [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
            [0, 2, 1],
            [1, 0, 2],
        ];
        for (position, offset) in orders[(launch - 1 + visit) % 6].into_iter().enumerate() {
            let (name, (size, op)) = &variants[offset];
            assert_eq!(n, *size);
            dst.fill(poison);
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
            longest = longest.max(ns);
            for (i, (x, y)) in dst.iter().zip(&expected).enumerate() {
                assert!(
                    bits(*x) == bits(*y),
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
    #[cfg(target_arch = "x86_64")]
    assert!(is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma"));
    let launch = std::env::args().nth(1).unwrap().parse().unwrap();
    println!("launch,case,depth,height,width,profile,visit,phase,position,elapsed_ns,calls,workspace_bytes,allocations,allocated_bytes,fingerprint");
    for shape in [[1usize, 128, 128], [1, 512, 512], [9, 64, 129]] {
        let n = shape.iter().product();
        let mut seed = 42u32;
        let data: Vec<_> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed
            })
            .collect();
        let a: Vec<_> = data.iter().map(|x| (x % 31) as f32 - 15.).collect();
        let signal: Vec<_> = (0..n)
            .map(|i| ((i * 103 + i / 73 * 17) % 137) as f32 / 23. - 2.)
            .collect();
        let mut cases = vec![
            "axisx3",
            "axisy3",
            "axisy9",
            "gauss",
            "gauss_reflect",
            "window",
            "compact",
            "dx",
            "dxx",
        ];
        if shape[0] > 1 {
            cases.extend(["axisz3", "axisz9", "dz"]);
        }
        for case in cases {
            let count = if case.starts_with("axis") {
                case.as_bytes()[5] - b'0'
            } else {
                0
            };
            let taps: Vec<_> = (0..count).map(|i| (i as f32 - 1.25) / 13.).collect();
            measure(
                launch,
                case,
                shape,
                filters::expected(case, shape, &signal, &taps),
                [
                    (
                        "shipping",
                        shipping::filters::prepare(case, shape, &signal, &taps),
                    ),
                    (
                        "guarded",
                        guarded::filters::prepare(case, shape, &signal, &taps),
                    ),
                    (
                        "portable",
                        portable::filters::prepare(case, shape, &signal, &taps),
                    ),
                ],
                f32::NAN,
                |x| x.to_bits() as u64,
            );
        }
        let m = oracle::matrix(n);
        for case in ["partial", "sobel", "tensor", "smooth"] {
            measure(
                launch,
                case,
                shape,
                oracle::expected(case, shape, &a),
                variants!(prepare, case, shape, &a, m.each_ref().map(Vec::as_slice)),
                f32::NAN,
                |x| x.to_bits() as u64,
            );
        }
        if std::env::args().nth(2).as_deref() == Some("shared") {
            continue;
        }
        let len = if shape[0] == 1 { 9 } else { 27 };
        let k: Vec<_> = (0..len).map(|j| ((j * 7 % 13) as f64 - 5.) / 19.).collect();
        let taps: Vec<_> = k.iter().map(|&x| x as f32).collect();
        measure(
            launch,
            "f32",
            shape,
            oracle::fixed(
                shape,
                &signal,
                len,
                |sum, x, j| x.mul_add(taps[j], sum),
                |v| v,
            ),
            variants!(conv_f32, shape, &signal, &taps),
            f32::NAN,
            |x| x.to_bits() as u64,
        );
        let u: Vec<_> = data.iter().map(|&x| x as u16).collect();
        let b: Vec<_> = data.iter().map(|&x| x as i32).collect();
        let c: Vec<_> = b.iter().map(|&x| x as f64 / 31.).collect();
        measure(
            launch,
            "u16",
            shape,
            oracle::fixed(
                shape,
                &u,
                len,
                |sum, x, j| (x as f32).mul_add(taps[j], sum),
                |v| v.round_ties_even() as u16,
            ),
            variants!(conv_u16, shape, &u, &taps),
            12345,
            |x| x as u64,
        );
        measure(
            launch,
            "i32",
            shape,
            oracle::fixed(
                shape,
                &b,
                len,
                |sum, x, j| (x as f64).mul_add(taps[j] as f64, sum),
                |v| v.round_ties_even() as i32,
            ),
            variants!(conv_i32, shape, &b, &taps),
            12345,
            |x| x as u64,
        );
        measure(
            launch,
            "f64",
            shape,
            oracle::fixed(shape, &c, len, |sum, x, j| x.mul_add(k[j], sum), |v| v),
            variants!(conv_f64, shape, &c, &k),
            f64::NAN,
            f64::to_bits,
        );
    }
}
