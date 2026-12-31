//! One unequal matching shape per fresh process for separate RSS measurements.
use chunkprocessing::{registration::matching_distance, Point3};
use std::{hint::black_box, time::Instant};
#[path = "../tests/support/allocations.rs"]
mod allocations;

fn main() {
    let mut args = std::env::args().skip(1);
    let mut next = || args.next().unwrap().parse::<usize>().unwrap();
    let (n, m, levels) = (next(), next(), next());
    let mut seed = 41_u64;
    let mut points = |len| -> Vec<Point3<f64>> {
        (0..len)
            .map(|_| {
                std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((seed >> 32) as usize % levels) as f64 / levels as f64
                })
            })
            .map(Point3::from)
            .collect()
    };
    let (a, b) = (points(n), points(m));
    let run = || {
        matching_distance(black_box(&a), black_box(&b))
            .unwrap()
            .to_bits()
    };
    let (calls, bytes) = (allocations::count(), allocations::bytes());
    let start = Instant::now();
    let score = run();
    let warmup = start.elapsed().as_nanos();
    let (calls, bytes) = (allocations::count() - calls, allocations::bytes() - bytes);
    print!("{score},{calls},{bytes},{warmup}");
    for _ in 0..5 {
        let start = Instant::now();
        let actual = run();
        let ns = start.elapsed().as_nanos();
        assert_eq!(score, actual);
        print!(",{ns}");
    }
    println!();
}
