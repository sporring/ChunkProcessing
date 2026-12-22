//! Single-worker Float32 median trials, separate from the library.
use chunkprocessing::{filters::median_plane_into, Shape};
mod float_candidates;
// Measure the two kernel stages without publishing a benchmark API.
#[path = "../../crates/chunkprocessing/src/filters/median/float.rs"]
mod sliding;
use float_candidates::{apply, Method, METHODS};

// Independent positive-zero exterior and total-order oracle.
fn oracle(input: &[Vec<f32>], w: usize, z: usize, r: usize) -> Vec<u32> {
    let h = input[0].len() / w;
    let axis = |n| if n == 1 { 0 } else { r as isize };
    let mut votes = Vec::new();
    let mut result = Vec::new();
    for y in 0..h as isize {
        for x in 0..w as isize {
            votes.clear();
            for dz in -axis(input.len())..=axis(input.len()) {
                for dy in -axis(h)..=axis(h) {
                    for dx in -axis(w)..=axis(w) {
                        let j = (y + dy) as usize;
                        let i = (x + dx) as usize;
                        let v = input
                            .get((z as isize + dz) as usize)
                            .filter(|_| j < h && i < w)
                            .map_or(0., |p| p[j * w + i]);
                        votes.push(v);
                    }
                }
            }
            votes.sort_unstable_by(f32::total_cmp);
            result.push(votes[votes.len() / 2].to_bits());
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact() {
        let special = [
            0x80000000, 0, 1, 0x80000001, 0xff800000, 0x7f800000, 0xffc00030, 0xff800023,
            0x7fc00007, 0x7f800021, 0x7f7fffff, 0xff7fffff,
        ];
        for (depth, h, w) in [
            (1, 4, 8),
            (3, 1, 3),
            (4, 6, 1),
            (2, 2, 2),
            (4, 5, 11),
            (8, 9, 37),
        ] {
            let mut rng = 43u32;
            let input: Vec<Vec<_>> = (0..depth)
                .map(|k| {
                    (0..h * w)
                        .map(|i| {
                            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                            f32::from_bits(if i % 4 == 0 {
                                rng
                            } else {
                                special[(k + i) % special.len()]
                            })
                        })
                        .collect()
                })
                .collect();
            for r in 1..=3 {
                for z in 0..depth {
                    check(&input, w, z, r);
                }
            }
        }
        for bits in special {
            let input = vec![vec![f32::from_bits(bits); 11 * 8]; 7];
            for r in 1..=3 {
                check(&input, 11, 3, r);
            }
        }
    }

    fn check(input: &[Vec<f32>], w: usize, z: usize, r: usize) {
        let expected = oracle(input, w, z, r);
        let mut out = vec![1.; expected.len() + 2];
        for &method in METHODS {
            let n = method.words(r);
            let mut scratch = vec![0xdeadbeef; n + 2];
            let mut cube = vec![17.; (2 * r + 1).pow(3)];
            out.fill(1.);
            apply(
                method,
                input,
                w,
                z,
                r,
                &mut out[1..=expected.len()],
                &mut cube,
                &mut scratch[1..=n],
            );
            for (i, &v) in expected.iter().enumerate() {
                assert_eq!(out[i + 1].to_bits(), v, "{method:?} r{r} z{z} i{i}");
            }
            assert_eq!((out[0], out[expected.len() + 1]), (1., 1.));
            assert_eq!((scratch[0], scratch[n + 1]), (0xdeadbeef, 0xdeadbeef));
        }
    }
}

use std::{
    alloc::{GlobalAlloc, Layout, System},
    env, fs,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

struct Counter;
#[global_allocator]
static COUNT: Counter = Counter;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
// SAFETY: count requests and forward them unchanged to the system allocator.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
fn timed(op: impl FnOnce()) -> u128 {
    let count = ALLOCS.load(Ordering::Relaxed);
    let start = Instant::now();
    op();
    let ns = start.elapsed().as_nanos();
    assert_eq!(ALLOCS.load(Ordering::Relaxed), count);
    ns
}

// Keep just 32 destructive inputs hot. No setup, verification or row
// resolution in either timer. These diagnostics are not additive.
fn stages<const K: usize, const F: usize, const N: usize>(
    src: &[Vec<f32>],
    expected: &[u32],
    method: Method,
) -> (u128, u128) {
    use float_candidates::{collect, rows, select};
    const B: usize = 32;
    if method == Method::Library {
        // Time ring maintenance in isolation. Replay it untimed to save
        // just one batch of rings for the separate rank measurements.
        let mut batch = [[0u32; N]; B];
        let mut ring = [0u32; N];
        let mut scratch = [0.; N];
        let mut answers = [0.; B];
        let (mut gather, mut choose) = (0, 0);
        for y in 0..128 {
            let lines = rows::<K, F>(src, 128, 3, y);
            let step = |ring: &mut [u32; N], x| {
                sliding::advance::<K, F, N>(ring, &lines, x, |i| {
                    ((i as usize) < 128).then_some(i as usize)
                })
            };
            gather += timed(|| {
                for x in 0..128 {
                    step(&mut ring, x);
                    std::hint::black_box(&ring);
                }
            });
            let mut prev = sliding::key(0.);
            for x in (0..128).step_by(B) {
                for (j, a) in batch.iter_mut().enumerate() {
                    step(&mut ring, x + j);
                    *a = ring;
                }
                choose += timed(|| {
                    for (j, a) in batch.iter().enumerate() {
                        prev = sliding::rank::<K, F, N>(a, x + j, prev, &mut scratch);
                        answers[j] = sliding::decode(prev);
                    }
                });
                for (j, v) in answers.iter().enumerate() {
                    assert_eq!(v.to_bits(), expected[128 * y + x + j]);
                }
            }
        }
        return (gather, choose);
    }
    let mut batch = vec![([0f32; N], vec![0u32; method.words(K / 2)]); B];
    let mut answers = [0.; B];
    let (mut gather, mut choose) = (0, 0);
    for y in 0..128 {
        let lines = rows::<K, F>(src, 128, 3, y);
        for x in (0..128).step_by(B) {
            gather += timed(|| {
                for (j, (c, w)) in batch.iter_mut().enumerate() {
                    collect::<K, F>(method, &lines, x + j, c, w);
                }
                std::hint::black_box(&batch);
            });
            choose += timed(|| {
                for ((c, w), v) in batch.iter_mut().zip(&mut answers) {
                    *v = select::<N>(method, c, w);
                }
            });
            for (j, v) in answers.iter().enumerate() {
                assert_eq!(v.to_bits(), expected[128 * y + x + j]);
            }
        }
    }
    (gather, choose)
}

fn run(root: &Path, w: usize, name: &str, r: usize, methods: &[Method]) {
    let data: Vec<Vec<_>> = fs::read(root.join(format!("{name}-{w}.raw")))
        .unwrap()
        .chunks_exact(w * w * 4)
        .map(|p| {
            p.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        })
        .collect();
    assert_eq!(data.len(), 7);
    let expected = oracle(&data, w, 3, r);
    let mut out = vec![0.; w * w];
    let n = (2 * r + 1).pow(3);
    let mut cube = vec![0.; n];
    let mut work = vec![0; METHODS.iter().map(|m| m.words(r)).max().unwrap()];
    for trial in 0..7 {
        for i in 0..methods.len() {
            let method = methods[(i + trial) % methods.len()];
            let words = method.words(r);
            let scratch = &mut work[..words];
            for (d, e) in out.iter_mut().zip(&expected) {
                *d = f32::from_bits(!e);
            }
            let ns = timed(|| apply(method, &data, w, 3, r, &mut out, &mut cube, scratch));
            for (j, (&v, &e)) in out.iter().zip(&expected).enumerate() {
                assert_eq!(v.to_bits(), e, "{name} r{r} {method:?} pixel {j}");
            }
            let bytes = if words == 0 { 4 * n } else { 4 * words };
            println!("{name},{w},{r},{method:?},plane,{trial},{ns},{bytes},0");
        }
    }
    if w == 128 {
        for &method in methods {
            #[cfg(cp_baseline)]
            if method == Method::Baseline {
                continue;
            }
            if matches!(method, Method::Rolling | Method::Sorted) {
                continue;
            }
            for trial in 0..7 {
                let (g, s) = match r {
                    1 => stages::<3, 9, 27>(&data, &expected, method),
                    2 => stages::<5, 25, 125>(&data, &expected, method),
                    _ => stages::<7, 49, 343>(&data, &expected, method),
                };
                for (stage, ns) in [("gather", g), ("select", s)] {
                    println!(
                        "{name},{w},{r},{method:?},{stage},{trial},{ns},{},0",
                        method.words(r).max(n) * 4
                    );
                }
            }
        }
    }
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    let w: usize = args[1].parse().unwrap();
    let names = match w {
        128 => &[
            "ramp", "uniform", "normal", "smooth", "repeats", "bone", "fly",
        ][..],
        1024 => &["ramp", "uniform"][..],
        _ => panic!("Use 128 or 1024"),
    };
    let methods: Vec<_> = METHODS
        .iter()
        .copied()
        .filter(|m| args.len() == 2 || args[2..].contains(&format!("{m:?}")))
        .collect();
    assert!(!methods.is_empty());
    println!("image,width,radius,method,stage,trial,ns,scratch_bytes,allocations");
    for r in [2, 1, 3] {
        for name in names {
            run(Path::new(&args[0]), w, name, r, &methods);
        }
    }
}
