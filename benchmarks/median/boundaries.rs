//! Single-worker median plane sweep. Run with boundaries.py.
#[path = "../../tests/support/allocations.rs"]
mod allocations;
mod sparse;
use chunkprocessing::{
    median::{
        median_preferred_scratch_len, median_scratch_len_for, median_with_boundary_windowed_into,
        MedianSample,
    },
    Boundary, Shape, View, ViewMut, Window,
};
use std::{hint::black_box, time::Instant};

fn measure<T: MedianSample>(
    tag: &str,
    input: &[Vec<T>],
    w: usize,
    r: usize,
    boundary: Boundary,
    z: usize,
    bits: impl Fn(T) -> u64,
) {
    let area = input[0].len();
    let shape = Shape::new([input.len() as u64, (area / w) as u64, w as u64]).unwrap();
    let plane = Shape::new([1, (area / w) as u64, w as u64]).unwrap();
    let views: Vec<_> = input
        .iter()
        .enumerate()
        .map(|(i, p)| View::new(p, plane).unwrap().at([i as u64, 0, 0]).unwrap())
        .collect();
    let src = Window::slabs(shape, 0, &views).unwrap();
    let n = if tag.starts_with("min") {
        median_scratch_len_for(shape, r)
    } else {
        median_preferred_scratch_len::<T>(shape, r)
    }
    .unwrap();
    let mut work = vec![T::default(); n];
    let mut out = vec![T::default(); area];
    let mut times = [0; 6];
    let mut digest = None;
    for ns in &mut times {
        // The 3³ network has the same minimum and preferred lengths.
        // A noncanonical, unused Z stride on this single output plane
        // selects the generic path without moving a single pixel.
        let target = if tag.starts_with("min") && r == 1 {
            ViewMut::strided(&mut out, plane, [area + 1, w, 1])
        } else {
            ViewMut::new(&mut out, plane)
        }
        .unwrap()
        .at([z as u64, 0, 0])
        .unwrap();
        let base = allocations::count();
        let t = Instant::now();
        median_with_boundary_windowed_into(
            black_box(src),
            r,
            boundary.map_constant(|_| T::default()),
            &mut work,
            target,
        )
        .unwrap();
        *ns = t.elapsed().as_nanos();
        assert_eq!(base, allocations::count());
        let hash = out
            .iter()
            .fold(0u64, |h, &v| h.wrapping_mul(1_000_000_007) ^ bits(v));
        assert_eq!(*digest.get_or_insert(hash), hash);
    }
    print!(
        "{tag},{w},{r},{boundary:?},{z},{},{:016x}",
        n * size_of::<T>(),
        digest.unwrap()
    );
    for ns in times {
        print!(",{ns}");
    }
    println!();
}

fn main() {
    let mut args = std::env::args().skip(1);
    let case = args.next().expect("see BOUNDARIES.md for path names");
    let pattern = args
        .next()
        .expect("ramp, uniform, repeated or raw Float32 path");
    let w: usize = args.next().unwrap().parse().unwrap();
    let full = args.next().as_deref() == Some("full");
    if case.ends_with("u32") || case.ends_with("u64") {
        return sparse::run(&case, &pattern, w);
    }
    let d = if case == "flat" { 1 } else { 7 };
    let mut seed = 20261222u32;
    let input: Vec<Vec<f32>> = if let Ok(bytes) = std::fs::read(&pattern) {
        assert_eq!(bytes.len(), d * w * w * 4);
        bytes
            .chunks_exact(w * w * 4)
            .map(|p| {
                p.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&v| f32::from_le_bytes(v))
                    .collect()
            })
            .collect()
    } else {
        (0..d)
            .map(|z| {
                (0..w * w)
                    .map(|i| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        match pattern.as_str() {
                            "uniform" => {
                                if case == "f32" || case == "f64" {
                                    seed as f32 / 2147483648. - 1.
                                } else if case.ends_with("u8") {
                                    (seed >> 24) as f32
                                } else {
                                    (seed >> 16) as f32
                                }
                            }
                            "ramp" => ((3 * (i % w) + 5 * (i / w) + 11 * z) % 256) as f32,
                            "repeated" => ((seed >> 16) % 5) as f32,
                            _ => panic!("unknown pattern or missing input"),
                        }
                    })
                    .collect()
            })
            .collect()
    };
    let run = |r, b, z| match case.as_str() {
        "u8" | "min-u8" => measure(
            &case,
            &input
                .iter()
                .map(|p| p.iter().map(|&v| v as u8).collect())
                .collect::<Vec<_>>(),
            w,
            r,
            b,
            z,
            u64::from,
        ),
        "u16" | "min-u16" | "min" | "flat" => measure(
            &case,
            &input
                .iter()
                .map(|p| p.iter().map(|&v| v as u16).collect())
                .collect::<Vec<_>>(),
            w,
            r,
            b,
            z,
            u64::from,
        ),
        "f32" => measure(&case, &input, w, r, b, z, |v| v.to_bits() as u64),
        "f64" => measure(
            &case,
            &input
                .iter()
                .map(|p| p.iter().map(|&v| v as f64).collect())
                .collect::<Vec<_>>(),
            w,
            r,
            b,
            z,
            f64::to_bits,
        ),
        _ => panic!("unknown case"),
    };
    for r in 1..=3 {
        if r == 1 && case == "min" {
            continue;
        }
        run(r, Boundary::default(), d / 2);
        if d > 1 {
            run(r, Boundary::default(), 0);
        }
        run(r, Boundary::Reflect, 0);
        if full {
            run(r, Boundary::Periodic, 0);
            if d > 1 {
                run(r, Boundary::Reflect, d / 2);
            }
        }
    }
}
