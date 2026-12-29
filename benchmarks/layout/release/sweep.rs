//! Release A. Reuses the clipped slab model and analytical check from residency.rs.
use chunkprocessing::{convolve_windowed_into, Shape, View, ViewMut, Window};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

struct Count;
#[global_allocator]
static HEAP: Count = Count;
static REQUESTS: AtomicUsize = AtomicUsize::new(0);
// SAFETY: all pointers and layouts are forwarded unchanged to System.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        REQUESTS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn moments(i: usize, n: usize) -> (usize, usize) {
    let a = i.saturating_sub(1);
    let b = (i + 1).min(n - 1);
    let count = b + 1 - a;
    (count, (a + b) * count / 2)
}

// Keep consumption identical for all call sizes. Mix ordered plane digests.
fn consume(mut hash: u64, plane: &[f32], w: usize, z: usize, d: usize, check: bool) -> u64 {
    if check {
        let (nz, sz) = moments(z, d);
        for (y, row) in plane.chunks_exact(w).enumerate() {
            let (ny, sy) = moments(y, w);
            for (x, &v) in row.iter().enumerate() {
                let (nx, sx) = moments(x, w);
                assert_eq!(
                    v.to_bits(),
                    ((sz * ny * nx + sy * nz * nx + sx * ny * nz) as f32).to_bits(),
                    "{z},{y},{x}"
                );
            }
        }
    }
    let mut sum = 0u64;
    for (i, v) in plane.iter().enumerate() {
        sum = sum.wrapping_add((v.to_bits() as u64) * (i as u64 + 1));
    }
    hash = hash.rotate_left(17) ^ sum;
    hash.wrapping_mul(0x9e3779b97f4a7c15)
}

#[derive(Default)]
struct Stats {
    call: Duration,
    pack: Duration,
    sweep: Duration,
    calls: usize,
    peak: usize,
    copied: usize,
    digest: u64,
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let route = args[1].as_str();
    let d: usize = args[2].parse().unwrap();
    let q: usize = args[3].parse().unwrap();
    let w: usize = args[4].parse().unwrap();
    assert!((1..=1024).contains(&d) && (1..=512).contains(&w));
    assert!(matches!(route, "list" | "volume" | "borrowed" | "packed"));
    let resident = matches!(route, "list" | "volume");
    let packed = route == "packed";
    assert!(if resident {
        q == d
    } else {
        (1..=32).contains(&q)
    });
    let area = w * w;
    let planes = if resident { d } else { d.min(q + 2) };
    let width = w as u64;
    let dims = |n: usize| [n as u64, width, width];
    let shape = Shape::new(dims(d)).unwrap();
    let kernel = View::new(&[1.; 27], Shape::new([3; 3]).unwrap()).unwrap();
    let mut ring: Vec<_> = (0..if route == "volume" { 0 } else { planes })
        .map(|_| vec![0f32; area])
        .collect();
    let mut dense = vec![0f32; if route == "volume" { d * area } else { 0 }];
    let mut stage = vec![0f32; if packed { planes * area } else { 0 }];
    let mut dst = vec![0f32; q.min(d) * area];
    let capacity = 4
        * (dense.capacity()
            + ring.iter().map(Vec::capacity).sum::<usize>()
            + stage.capacity()
            + dst.capacity());
    let mut expected = None;
    // The fifth sweep verifies all coordinates independently, after measuring cold and warm sweeps.
    for iteration in 0..5 {
        let check = iteration == 4;
        let mut stats = Stats::default();
        let mut next = 0;
        let requests = REQUESTS.load(Ordering::Relaxed);
        let start = Instant::now();
        for first in (0..d).step_by(q) {
            let end = (first + q).min(d);
            let lo = first.saturating_sub(1);
            let hi = (end + 1).min(d);
            let count = hi - lo;
            while next < hi {
                let plane = if route == "volume" {
                    &mut dense[next * area..(next + 1) * area]
                } else {
                    &mut ring[next % planes][..]
                };
                for (y, row) in plane.chunks_exact_mut(w).enumerate() {
                    for (x, p) in row.iter_mut().enumerate() {
                        *p = (next + y + x) as f32;
                    }
                }
                next += 1;
            }
            let mut list;
            let mut window;
            let input = if route == "volume" {
                Window::whole(&dense, Shape::new(dims(d)).unwrap()).unwrap()
            } else if packed {
                let timer = Instant::now();
                for (k, z) in (lo..hi).enumerate() {
                    stage[k * area..(k + 1) * area].copy_from_slice(&ring[z % planes]);
                }
                stats.pack += timer.elapsed();
                stats.copied += 4 * area * count;
                let view = View::new(&stage[..area * count], Shape::new(dims(count)).unwrap())
                    .unwrap()
                    .at([lo as u64, 0, 0])
                    .unwrap();
                Window::singleton(shape, view).unwrap()
            } else {
                let view = |z: usize| {
                    View::new(&ring[z % planes], Shape::new(dims(1)).unwrap())
                        .unwrap()
                        .at([z as u64, 0, 0])
                        .unwrap()
                };
                let table = if resident {
                    list = [view(lo); 1024];
                    &mut list[..count]
                } else {
                    window = [view(lo); 34];
                    &mut window[..count]
                };
                for (entry, z) in table.iter_mut().zip(lo..hi) {
                    *entry = view(z);
                }
                Window::slabs(shape, 0, table).unwrap()
            };
            let output = &mut dst[..(end - first) * area];
            let dest = ViewMut::new(output, Shape::new(dims(end - first)).unwrap())
                .unwrap()
                .at([first as u64, 0, 0])
                .unwrap();
            let t = Instant::now();
            convolve_windowed_into(input, kernel, dest).unwrap();
            stats.call += t.elapsed();
            stats.calls += 1;
            stats.peak = stats
                .peak
                .max(4 * area * (count * (1 + packed as usize) + end - first));
            for (plane, z) in output.chunks_exact(area).zip(first..end) {
                stats.digest = consume(stats.digest, plane, w, z, d, check);
            }
        }
        stats.sweep = start.elapsed();
        assert_eq!(requests, REQUESTS.load(Ordering::Relaxed));
        assert_eq!(next, d);
        assert_eq!(stats.calls, d.div_ceil(q));
        assert_eq!(
            stats.copied,
            if packed {
                4 * area * (d + 2 * (stats.calls - 1))
            } else {
                0
            }
        );
        assert!(stats.peak <= capacity);
        assert_eq!(*expected.get_or_insert(stats.digest), stats.digest);
        if !check {
            println!(
                "{},{},{},{},{},{},{},{:016x}",
                stats.sweep.as_nanos(),
                stats.call.as_nanos(),
                stats.pack.as_nanos(),
                stats.calls,
                stats.peak,
                capacity,
                stats.copied,
                stats.digest
            );
        }
    }
}
