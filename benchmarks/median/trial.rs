//! Single-worker, benchmark-only integer median alternatives.
use chunkprocessing::{
    median::{median_plane_into, median_with_boundary_windowed_into, MedianSample},
    Boundary, Shape, View, ViewMut, Window,
};

mod candidates;
use candidates::{Plane, Trial, Work};

#[cfg(test)]
mod tests {
    use super::*;
    fn map(mut i: isize, n: usize, b: Boundary) -> Option<usize> {
        while i < 0 || i >= n as isize {
            if b == Boundary::default() {
                return None;
            }
            i = if i < 0 {
                -1 - i
            } else {
                2 * n as isize - 1 - i
            };
        }
        Some(i as usize)
    }
    fn check<T: Trial + std::fmt::Debug>(input: Vec<Vec<T>>, h: usize, w: usize) {
        let saved = input.clone();
        let d = input.len();
        for b in [Boundary::Reflect, Boundary::default()] {
            for r in 1..=3 {
                let mut works: Vec<_> = T::methods(r)
                    .iter()
                    .map(|name| Work::<T>::new(name, r))
                    .collect();
                for z in (0..d).rev() {
                    let mut expected = Vec::new();
                    for y in 0..h {
                        for x in 0..w {
                            let mut v = vec![];
                            let range =
                                |i: usize| i as isize - r as isize..=i as isize + r as isize;
                            for k in range(z) {
                                for j in range(y) {
                                    for i in range(x) {
                                        v.push(match (map(k, d, b), map(j, h, b), map(i, w, b)) {
                                            (Some(k), Some(j), Some(i)) => input[k][j * w + i],
                                            _ => T::default(),
                                        });
                                    }
                                }
                            }
                            v.sort_unstable();
                            expected.push(v[v.len() / 2]);
                        }
                    }
                    let p = Plane::new(&input, z, h, w, r, b);
                    for (&method, work) in T::methods(r).iter().zip(&mut works) {
                        let mut out = vec![T::MAX; h * w + 2];
                        T::apply(method, p, &mut out[1..=h * w], work);
                        assert_eq!(&out[1..=h * w], expected, "{method} r={r} z={z} {b:?}");
                        assert_eq!([out[0], out[h * w + 1]], [T::MAX; 2]);
                    }
                }
            }
        }
        assert_eq!(input, saved);
    }
    #[test]
    fn exact_at_borders_seams_and_tails() {
        let mut state = 731_u32;
        for (d, h, w) in [(2, 2, 2), (4, 5, 19), (7, 4, 131)] {
            let input: Vec<Vec<u16>> = (0..d)
                .map(|_| {
                    (0..h * w)
                        .map(|i| {
                            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                            match i % 7 {
                                0 => 0,
                                1 => 65535,
                                2 => 255,
                                3 => 256,
                                _ => (state >> 16) as u16,
                            }
                        })
                        .collect()
                })
                .collect();
            check(
                input
                    .iter()
                    .map(|p| p.iter().map(|&v| v as u8).collect())
                    .collect(),
                h,
                w,
            );
            check(input, h, w);
        }
        check(vec![vec![255u8; 9 * 17]; 7], 9, 17);
        check(vec![vec![65535u16; 9 * 17]; 7], 9, 17);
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

fn read<T: Trial>(path: &Path) -> Vec<T> {
    let bytes = fs::read(path).unwrap();
    let n = size_of::<T>();
    assert_eq!(bytes.len() % n, 0);
    bytes
        .chunks_exact(n)
        .map(|p| {
            T::from_bin(usize::from(u16::from_le_bytes([
                p[0],
                if n == 2 { p[1] } else { 0 },
            ])))
        })
        .collect()
}

fn run<T: Trial + std::fmt::Debug>(root: &Path, name: &str, matlab: bool) {
    let bits = T::BINS.ilog2();
    let (d, h, w) = match name {
        "wide" | "wide_ramp" => (7, 1024, 1024),
        "bone" => (12, 128, 128),
        _ => (12, 80, 129),
    };
    let input: Vec<Vec<T>> = read::<T>(&root.join(format!("{name}-{bits}.raw")))
        .chunks_exact(h * w)
        .map(<[_]>::to_vec)
        .collect();
    assert_eq!(input.len(), d);
    let range = if name.starts_with("wide") { 3..4 } else { 0..d };
    let n = h * w * range.len();
    let mut dst = vec![T::MAX; n];
    for (mode, b) in [("zeros", Boundary::default()), ("symmetric", Boundary::Reflect)] {
        if name.starts_with("wide") && b == Boundary::Reflect {
            continue;
        }
        for r in 1..=3 {
            let k = 2 * r + 1;
            let planes: Vec<_> = range
                .clone()
                .map(|z| Plane::new(&input, z, h, w, r, b))
                .collect();
            let methods = T::methods(r);
            let mut work: Vec<_> = methods.iter().map(|m| Work::<T>::new(m, r)).collect();
            let mut expected = vec![T::default(); n];
            let apply = |method: &str, out: &mut [T], tmp: &mut Work<T>| {
                for (&p, o) in planes.iter().zip(out.chunks_exact_mut(h * w)) {
                    T::apply(method, p, o, tmp);
                }
            };
            apply("select", &mut expected, &mut work[0]);
            if matlab && !name.starts_with("wide") {
                let reference = read::<T>(&root.join(format!("{name}-{bits}-{mode}-{k}.expected")));
                assert_eq!(reference.len(), n);
                if let Some(i) = expected.iter().zip(&reference).position(|(a, b)| a != b) {
                    panic!(
                        "MATLAB difference {name}-{bits}-{mode}-{k} at {i}: {:?} vs {:?}",
                        expected[i], reference[i]
                    )
                }
            }
            for trial in 0..7 {
                for j in 0..methods.len() {
                    let i = (j + trial) % methods.len();
                    for (o, &e) in dst.iter_mut().zip(&expected) {
                        *o = if e == T::MAX { T::default() } else { T::MAX };
                    }
                    let before = ALLOCS.load(Ordering::Relaxed);
                    let t = Instant::now();
                    apply(methods[i], &mut dst, &mut work[i]);
                    let ns = t.elapsed().as_nanos();
                    let allocs = ALLOCS.load(Ordering::Relaxed) - before;
                    assert_eq!(allocs, 0);
                    if let Some(at) = dst.iter().zip(&expected).position(|(a, b)| a != b) {
                        panic!("{} {name}-{bits}-{mode}-{k} mismatch at {at}", methods[i])
                    }
                    println!(
                        "{name},{bits},{mode},{k},{},{trial},{n},{ns},{:.5},{},{allocs}",
                        methods[i],
                        ns as f64 / n as f64,
                        work[i].bytes()
                    );
                }
            }
        }
    }
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let root = Path::new(&args[1]);
    let matlab = args.iter().any(|a| a == "--matlab");
    println!("case,bits,mode,k,method,trial,voxels,ns,ns_per_voxel,workspace_bytes,allocs");
    for name in ["ramp", "noise", "smooth", "bone", "wide", "wide_ramp"] {
        run::<u8>(root, name, matlab);
        run::<u16>(root, name, matlab);
    }
}
