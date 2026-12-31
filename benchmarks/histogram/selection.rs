//! One lower median from raw samples. Exclude input generation and allocation.
#[path = "../../tests/support/allocations.rs"]
mod allocations;
use chunkprocessing::{
    statistics::{DenseSample, HistogramView},
    Shape, View,
};
use std::{hint::black_box, time::Instant};

fn measure<T: DenseSample + Ord>(launch: usize, n: usize, make: impl Fn(u32) -> T) {
    let calls = (262144 / n).clamp(1, 128);
    let mut state = 0x12345678u32;
    let input: Vec<_> = (0..n * calls)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            make(state)
        })
        .collect();
    let bits = std::mem::size_of::<T>() * 8;
    let mut counts = vec![0; 1 << bits];
    let mut mutable = input.clone();
    let mut scratch = input[..n].to_vec();
    let mut values = vec![0.; calls];
    let shape = Shape::new([n as u64]).unwrap();
    let mid = (n - 1) / 2;
    let expected: Vec<f64> = mutable
        .chunks_exact_mut(n)
        .map(|s| {
            s.sort_unstable();
            s[mid].into()
        })
        .collect();
    for visit in 0..9 {
        for j in 0..3 {
            let mode = (j + visit + launch) % 3;
            // Each in-place selection starts from a fresh unsorted slice.
            mutable.copy_from_slice(&input);
            let before = allocations::count();
            let start = Instant::now();
            for ((x, y), out) in input
                .chunks_exact(n)
                .zip(mutable.chunks_exact_mut(n))
                .zip(&mut values)
            {
                *out = match mode {
                    0 => (*black_box(y).select_nth_unstable(mid).1).into(),
                    1 => {
                        scratch.copy_from_slice(black_box(x));
                        (*scratch.select_nth_unstable(mid).1).into()
                    }
                    _ => {
                        View::new(black_box(x), shape)
                            .unwrap()
                            .histogram_into(&mut counts)
                            .unwrap();
                        HistogramView::integer(0, &counts)
                            .unwrap()
                            .quantile(0.5)
                            .unwrap()
                    }
                };
            }
            let ns = start.elapsed().as_nanos();
            let allocated = allocations::count() - before;
            assert_eq!(allocated, 0);
            assert_eq!(values, expected);
            let variant = ["in_place", "copy_select", "build_histogram"][mode];
            println!("{launch},u{bits},{n},{variant},{visit},{calls},{ns},{allocated}");
        }
    }
}

fn main() {
    let launch = std::env::args().nth(1).unwrap().parse().unwrap();
    for n in [125, 4096, 65536, 1048576] {
        measure(launch, n, |u| u as u8);
        measure(launch, n, |u| u as u16);
    }
}
