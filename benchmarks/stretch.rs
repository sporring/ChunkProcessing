//! Build against two Rust trees as described in TYPED.md at 2bb1331.
use baseline::intensity as old;
use chunkprocessing::{Shape, View, ViewMut};
use std::{hint::black_box, time::Instant};

const N: usize = 512 * 512;
const BATCH: usize = 16;

fn compare<T: Copy + Default + PartialEq + std::fmt::Debug>(
    name: &str,
    expected: &[T],
    mut previous: impl FnMut(&mut [T]),
    mut current: impl FnMut(&mut [T]),
) {
    let mut dst = vec![T::default(); N];
    for round in 0..=15 {
        for step in 0..2 {
            let first = (round + step) % 2 == 0;
            let (route, run): (_, &mut dyn FnMut(&mut [T])) = if first {
                ("baseline", &mut previous)
            } else {
                ("current", &mut current)
            };
            dst.fill(T::default());
            let start = Instant::now();
            for _ in 0..BATCH {
                run(black_box(&mut dst));
                black_box(&dst);
            }
            let ns = start.elapsed().as_nanos();
            assert_eq!(dst, expected);
            println!("{name},{round},{step},{route},{N},{BATCH},{ns}");
        }
    }
}

fn main() {
    let shape = Shape::new([N as u64]).unwrap();
    println!("types,round,position,route,samples,calls,batch_ns");
    // All values and intermediate results are exact in both precisions.
    macro_rules! same {
        ($t:ty, $limit:expr) => {{
            let src: Vec<_> = (0..N).map(|i| (i % $limit) as $t).collect();
            let expected: Vec<_> = (0..N).map(|i| ($limit - 1 - i % $limit) as $t).collect();
            let input = [0., ($limit - 1) as f64];
            let out = [input[1], 0.];
            compare(
                stringify!($t),
                &expected,
                |d| {
                    old::stretch_into(black_box(&src), black_box(input), black_box(out), d).unwrap()
                },
                |d| {
                    View::new(black_box(&src), shape)
                        .unwrap()
                        .stretch_into(
                            black_box(input),
                            black_box(out),
                            ViewMut::new(d, shape).unwrap(),
                        )
                        .unwrap()
                },
            );
        }};
    }
    same!(u8, 256);
    same!(i8, 128);
    same!(u16, 65536);
    same!(i16, 32768);
    same!(f32, 65536);
    same!(u32, 65536);
    same!(i32, 65536);
    same!(f64, 65536);

    // A non-binary scale. The FMA at 65535 leaves a small positive
    // residual in both precisions, which still rounds to the required zero.
    macro_rules! percent {
        ($t:ty) => {{
            let src: Vec<_> = (0..N).map(|i| (i % 65536) as $t).collect();
            let expected: Vec<_> = (0..N)
                .map(|i| (((65535 - i % 65536) * 100 + 32767) / 65535) as $t)
                .collect();
            let input = [0., 65535.];
            let out = [100., 0.];
            compare(
                concat!(stringify!($t), "-percent"),
                &expected,
                |d| {
                    old::stretch_into(black_box(&src), black_box(input), black_box(out), d).unwrap()
                },
                |d| {
                    View::new(black_box(&src), shape)
                        .unwrap()
                        .stretch_into(
                            black_box(input),
                            black_box(out),
                            ViewMut::new(d, shape).unwrap(),
                        )
                        .unwrap()
                },
            );
        }};
    }
    percent!(u16);
    percent!(u32);
    percent!(i32);

    // The AArch64 vector store is shared with standalone saturating casts.
    let real: Vec<_> = (0..N).map(|i| i as f64).collect();
    macro_rules! cast {
        ($t:ty) => {{
            let expected: Vec<_> = (0..N).map(|i| i as $t).collect();
            compare(
                concat!("cast-f64-", stringify!($t)),
                &expected,
                |d| old::saturating_cast_into(black_box(&real), d).unwrap(),
                |d| {
                    View::new(black_box(&real), shape)
                        .unwrap()
                        .saturating_cast_into(ViewMut::new(d, shape).unwrap())
                        .unwrap()
                },
            );
        }};
    }
    cast!(u32);
    cast!(i32);

    let src: Vec<_> = (0..N).map(|i| i as u16).collect();
    let expected: Vec<_> = src
        .iter()
        .map(|&x| {
            let q = x >> 8;
            let r = x & 255;
            (q + u16::from(r > 128 || (r == 128 && q % 2 == 1))).min(255) as u8
        })
        .collect();
    let mut a = vec![0f32; N];
    let mut b = vec![0f32; N];
    let input = [0., 65536.];
    let out = [0., 256.];
    compare(
        "u16-u8",
        &expected,
        |d| {
            old::saturating_cast_into(black_box(&src), &mut a).unwrap();
            old::stretch_into(&a, black_box(input), black_box(out), &mut b).unwrap();
            old::saturating_cast_into(&b, d).unwrap();
        },
        |d| {
            View::new(black_box(&src), shape)
                .unwrap()
                .stretch_into(
                    black_box(input),
                    black_box(out),
                    ViewMut::new(d, shape).unwrap(),
                )
                .unwrap()
        },
    );
}
