//! Run with compare.sh. Both libraries share input addresses and compiler options.
#[path = "../../tests/support/allocations.rs"]
mod allocations;
use baseline::reductions as old;
use chunkprocessing::reductions::{Bins, HistogramView};
use std::{hint::black_box, time::Instant};

fn measure(name: &str, bins: Bins<'_>, keys: &[f64], counts: &[u64], offset: usize) {
    let checked = HistogramView::new(bins, counts).unwrap();
    let before = |op| {
        let (k, c) = black_box((keys, counts));
        match op {
            0 => old::otsu(k, c),
            1 => old::moments(k, c),
            _ => old::quantile(k, c, 0.5),
        }
        .unwrap()
    };
    let run = |op, variant| {
        if variant == 0 {
            return before(op);
        }
        let h = match variant {
            1 => HistogramView::explicit(black_box(keys), black_box(counts)).unwrap(),
            2 => HistogramView::new(black_box(bins), black_box(counts)).unwrap(),
            _ => black_box(checked),
        };
        match op {
            0 => h.otsu_threshold(),
            1 => h.moments_threshold(),
            _ => h.quantile(0.5),
        }
        .unwrap()
    };
    let calls = 524288 / counts.len();
    let variants = ["previous", "explicit", "implicit", "reuse"];
    for (op, label) in ["otsu", "moments", "lower_median"].iter().enumerate() {
        let expected = before(op).to_bits();
        for visit in 0..9 {
            for j in 0..4 {
                let v = (offset + visit + j) % 4;
                let repeats = if visit == 0 { 1 } else { calls };
                let start = allocations::count();
                let t = Instant::now();
                let mut mismatch = 0;
                for _ in 0..repeats {
                    mismatch |= black_box(run(op, v)).to_bits() ^ expected;
                }
                let ns = t.elapsed().as_nanos();
                let allocs = allocations::count() - start;
                assert_eq!((mismatch, allocs), (0, 0));
                println!(
                    "{offset},{name},{label},{},{visit},{repeats},{ns},{allocs},{expected:016x}",
                    variants[v]
                );
            }
        }
    }
}

fn main() {
    let offset = std::env::args().nth(1).unwrap().parse().unwrap();
    for (name, n, sparse, step) in [
        ("u8", 256, false, 1.),
        ("i16", 65536, false, 1.),
        ("gaps", 65536, true, 1.),
        ("uniform", 65536, false, 0.25),
    ] {
        let first = if n == 256 { 0 } else { -32768 };
        let keys: Vec<_> = (0..n).map(|i| first as f64 + i as f64 * step).collect();
        let counts: Vec<_> = (0..n)
            .map(|i| {
                if sparse && i % 257 != 0 {
                    0
                } else {
                    1 + ((i * 37 + 119) % 251) as u64
                }
            })
            .collect();
        let bins = if step == 1. {
            Bins::Integer { first }
        } else {
            Bins::Uniform {
                first: first as f64,
                step,
            }
        };
        measure(name, bins, &keys, &counts, offset);
    }
}
