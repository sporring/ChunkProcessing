//! D3. The diagnostic uses an independently gathered and fully sorted box.
//! Mirror pivot order and face rotation to count how selection is resolved.
use chunkprocessing::{filters::median_into, ImageView, ImageViewMut, Shape, Window};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

const N: usize = 224;
const A: usize = N * N;
fn key(v: f32) -> u32 {
    let b = v.to_bits();
    if b >> 31 != 0 {
        !b
    } else {
        b ^ 0x80000000
    }
}

fn diagnostic(data: &[f32], file: &str) {
    // Outcome bins: pivots 0..3, or 4 plus count of surviving votes.
    let mut hist = [[0u64; 130]; 2];
    let mut output = BufWriter::new(File::create(file).unwrap());
    for z in 0..N {
        for y in 0..N {
            let mut last = key(0.);
            for x in 0..N {
                let edge = [x, y, z].iter().any(|&v| !(2..N - 2).contains(&v)) as usize;
                let sample = |i: usize, j: usize, k: usize| {
                    if i < N && j < N && k < N {
                        data[k * A + j * N + i]
                    } else {
                        0.
                    }
                };
                let mut v: [f32; 125] = std::array::from_fn(|i| {
                    sample(
                        (x + i / 25).wrapping_sub(2),
                        (y + i / 5 % 5).wrapping_sub(2),
                        (z + i % 5).wrapping_sub(2),
                    )
                });
                let center = key(v[62]);
                // Face zero contains logical face (-x mod 5) in left-to-right order.
                let a = 25 * ((5 - x % 5) % 5);
                let mut lower = 0;
                let mut upper = u32::MAX;
                for u in &v[a..a + 25] {
                    let k = key(*u);
                    if k < last {
                        lower = lower.max(k);
                    }
                    if k > last {
                        upper = upper.min(k);
                    }
                }
                v.sort_unstable_by(f32::total_cmp);
                let result = key(v[62]);
                let pivots = [center, last, lower, upper];
                let bin = if let Some(j) = pivots.iter().position(|&p| p == result) {
                    j
                } else {
                    let lo = pivots
                        .iter()
                        .filter(|&&p| p < result)
                        .map(|p| p + 1)
                        .max()
                        .unwrap_or(0);
                    let hi = pivots
                        .iter()
                        .filter(|&&p| p > result)
                        .map(|p| p - 1)
                        .min()
                        .unwrap_or(u32::MAX);
                    let size =
                        v.partition_point(|&u| key(u) <= hi) - v.partition_point(|&u| key(u) < lo);
                    assert!(size >= 1);
                    4 + size
                };
                hist[edge][bin] += 1;
                last = result;
                output.write_all(&v[62].to_le_bytes()).unwrap();
            }
        }
    }
    output.flush().unwrap();
    println!("region,outcome,survivors,count");
    for (name, row) in ["interior", "edge"].into_iter().zip(hist) {
        for (i, n) in row.into_iter().enumerate() {
            if n > 0 {
                let kind = ["center", "previous", "lower", "upper"]
                    .get(i)
                    .unwrap_or(&"selection");
                println!("{name},{kind},{},{n}", i.saturating_sub(4));
            }
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let route = args[1].as_str();
    let mut file = BufReader::new(File::open(&args[2]).unwrap());
    let mut load = |s: &mut [f32]| {
        for v in s {
            let mut bytes = [0; 4];
            file.read_exact(&mut bytes).unwrap();
            *v = f32::from_le_bytes(bytes);
        }
    };
    let mut dense = Vec::new();
    let mut planes = Vec::new();
    if matches!(route, "volume" | "oracle") {
        dense.resize(N * A, 0f32);
        load(&mut dense);
        if route == "oracle" {
            return diagnostic(&dense, &args[3]);
        }
    } else {
        assert!(matches!(route, "list" | "clipped"));
        for _ in 0..N {
            let mut p = vec![0f32; A];
            load(&mut p);
            planes.push(p);
        }
    }
    let dims = [N as u64; 3];
    let shape = Shape::new(dims).unwrap();
    let one = [1, N as u64, N as u64];
    let views: Vec<_> = planes
        .iter()
        .enumerate()
        .map(|(i, p)| {
            ImageView::new(p, one)
                .unwrap()
                .at([i as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let mut dst = vec![0f32; N * A];
    let mut scratch = [0f32; 125];
    for _ in 0..4 {
        let start = Instant::now();
        if route == "clipped" {
            for (z, p) in dst.chunks_exact_mut(A).enumerate() {
                let src =
                    Window::slabs(shape, 0, &views[z.saturating_sub(2)..(z + 3).min(N)]).unwrap();
                median_into(
                    src,
                    2,
                    ImageViewMut::new(p, one)
                        .unwrap()
                        .at([z as u64, 0, 0])
                        .unwrap(),
                    &mut scratch,
                )
                .unwrap();
            }
        } else {
            let src = if route == "volume" {
                Window::whole(&dense, dims)
            } else {
                Window::slabs(shape, 0, &views)
            }
            .unwrap();
            median_into(
                src,
                2,
                ImageViewMut::new(&mut dst, dims).unwrap(),
                &mut scratch,
            )
            .unwrap();
        }
        let ns = start.elapsed().as_nanos();
        let mut digest = 0u64;
        for v in &dst {
            digest = (digest ^ v.to_bits() as u64).wrapping_mul(1099511628211);
        }
        println!("{ns},{digest:016x}");
    }
    let mut output = BufWriter::new(File::create(&args[3]).unwrap());
    for v in dst {
        output.write_all(&v.to_le_bytes()).unwrap();
    }
    output.flush().unwrap();
}
