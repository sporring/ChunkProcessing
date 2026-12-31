use chunkprocessing::{
    convolve_windowed_into, maximum_windowed_into,
    median::{median_preferred_scratch_len, median_windowed_into},
    Comparison, Shape, View, ViewMut, Window,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

struct Count;
#[global_allocator]
static HEAP: Count = Count;
static REQUESTS: AtomicUsize = AtomicUsize::new(0);
// SAFETY: count allocation requests and pass memory operations unchanged to System.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        REQUESTS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

const ROUTES: [&str; 5] = ["volume", "singleton", "list", "clipped", "packed"];
fn measure<T: Copy, U: Copy + Default + std::fmt::Debug>(
    name: &str,
    dims: [u64; 3],
    r: usize,
    src: &[T],
    expected: &[U],
    scratch: usize,
    mut op: impl FnMut(Window<T, 3>, ViewMut<U, 3>),
    bits: impl Fn(U) -> u32,
) {
    let [d, h, w] = dims;
    let domain = Shape::new(dims).unwrap();
    let area = (h * w) as usize;
    let pages: Vec<_> = src.chunks_exact(area).map(|p| p.to_vec()).collect();
    let views: Vec<_> = pages
        .iter()
        .enumerate()
        .map(|(z, p)| {
            View::new(p, Shape::new([1, h, w]).unwrap())
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let mut buffer = vec![src[0]; (2 * r + 1) * area];
    let mut out = vec![U::default(); src.len()];
    let bytes = area * size_of::<T>();
    let copies = (d as usize * (2 * r + 1) - r * (r + 1)) * bytes;
    let other = *expected
        .iter()
        .find(|&&v| bits(v) != bits(expected[0]))
        .unwrap();
    if std::env::args().nth(1).as_deref() == Some("slabs") {
        let groups: Vec<Vec<_>> = [1, 2, 4, 8, 16, 32]
            .into_iter()
            .map(|count| {
                let depth = d / count;
                src.chunks_exact(area * depth as usize)
                    .enumerate()
                    .map(|(i, part)| {
                        View::new(part, Shape::new([depth, h, w]).unwrap())
                            .unwrap()
                            .at([i as u64 * depth, 0, 0])
                            .unwrap()
                    })
                    .collect()
            })
            .collect();
        for round in 0..=12 {
            for j in 0..6 {
                let idx = if round < 7 {
                    (j + round) % 6
                } else {
                    (round + 5 - j) % 6
                };
                let table = &groups[idx];
                for (p, &v) in out.iter_mut().zip(expected) {
                    *p = if bits(v) == bits(expected[0]) {
                        other
                    } else {
                        expected[0]
                    };
                }
                let before = REQUESTS.load(Ordering::Relaxed);
                let start = Instant::now();
                let input = Window::slabs(domain, 0, table).unwrap();
                op(input, ViewMut::new(&mut out, domain).unwrap());
                let ns = start.elapsed().as_nanos();
                assert_eq!(REQUESTS.load(Ordering::Relaxed), before);
                assert!(out.iter().zip(expected).all(|(&x, &y)| bits(x) == bits(y)));
                println!("{name},{w},{},{round},{j},{ns}", table.len());
            }
        }
        return;
    }
    for round in 0..=10 {
        for j in 0..5 {
            let route = if round < 6 {
                (round + j) % 5
            } else {
                (round + 4 - j) % 5
            };
            // Fill with a distinct value at every position to detect missing stores.
            for (p, &v) in out.iter_mut().zip(expected) {
                *p = if bits(v) == bits(expected[0]) {
                    other
                } else {
                    expected[0]
                };
            }
            let before = REQUESTS.load(Ordering::Relaxed);
            let start = Instant::now();
            if route < 3 {
                let whole = [View::new(src, Shape::new(dims).unwrap()).unwrap()];
                let input = match route {
                    0 => Window::singleton(domain, whole[0]),
                    1 => Window::slabs(domain, 0, &whole),
                    _ => Window::slabs(domain, 0, &views),
                }
                .unwrap();
                op(input, ViewMut::new(&mut out, Shape::new(dims).unwrap()).unwrap());
            } else {
                for (z, dst) in out.chunks_exact_mut(area).enumerate() {
                    let first = z.saturating_sub(r);
                    let end = (z + r + 1).min(d as usize);
                    let input = if route == 3 {
                        Window::slabs(domain, 0, &views[first..end]).unwrap()
                    } else {
                        for (row, page) in buffer.chunks_exact_mut(area).zip(&pages[first..end]) {
                            row.copy_from_slice(page);
                        }
                        let view = View::new(&buffer, Shape::new([(end - first) as u64, h, w]).unwrap())
                            .unwrap()
                            .at([first as u64, 0, 0])
                            .unwrap();
                        Window::singleton(domain, view).unwrap()
                    };
                    op(
                        input,
                        ViewMut::new(dst, Shape::new([1, h, w]).unwrap())
                            .unwrap()
                            .at([z as u64, 0, 0])
                            .unwrap(),
                    );
                }
            }
            let ns = start.elapsed().as_nanos();
            let allocs = REQUESTS.load(Ordering::Relaxed) - before;
            assert_eq!(allocs, 0);
            for (i, (&v, &refv)) in out.iter().zip(expected).enumerate() {
                assert_eq!(
                    bits(v),
                    bits(refv),
                    "{name} {} {i} {v:?} vs {refv:?}",
                    ROUTES[route]
                );
            }
            println!(
                "{name},{d},{h},{w},{},{round},{j},{ns},{scratch},{},{},{allocs}",
                ROUTES[route],
                if route == 4 {
                    buffer.len() * size_of::<T>()
                } else {
                    0
                },
                if route == 4 { copies } else { 0 }
            );
        }
    }
}

fn run(d: usize, w: usize) {
    let dims = [d as u64, w as u64, w as u64];
    let n = d * w * w;
    let mut seed = 42u32;
    let src: Vec<u16> = (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as u16
        })
        .collect();
    let floats: Vec<f32> = src.iter().map(|&v| v as f32 - 32768.).collect();
    let masks: Vec<_> = src.iter().map(|&v| u8::from(v >= 32768)).collect();
    measure(
        "threshold",
        dims,
        0,
        &src,
        &masks,
        0,
        |s, o| {
            s.compare_into(32768, Comparison::GreaterOrEqual, o)
                .unwrap()
        },
        u32::from,
    );
    let mut maxima = vec![0u16; n];
    let mut convolution = vec![0f32; n];
    // Preserve the study’s ascending sample weights under mathematical convolution.
    let kernel: [f32; 27] = std::array::from_fn(|i| (13. - i as f32) / 512.);
    let view = View::new(&kernel, Shape::new([3; 3]).unwrap()).unwrap();
    let mut med16 = vec![0u16; n];
    let mut med32 = vec![0f32; n];
    for z in 0..d {
        for y in 0..w {
            for x in 0..w {
                let i = (z * w + y) * w + x;
                let mut sum = 0;
                for k in z.saturating_sub(1)..=(z + 1).min(d - 1) {
                    for j in y.saturating_sub(1)..=(y + 1).min(w - 1) {
                        for l in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                            let v = src[(k * w + j) * w + l];
                            maxima[i] = maxima[i].max(v);
                            let weight =
                                9 * (k as i32 - z as i32) + 3 * (j as i32 - y as i32) + l as i32
                                    - x as i32;
                            sum += (v as i32 - 32768) * weight;
                        }
                    }
                }
                convolution[i] = sum as f32 / 512.;
                if w <= 256 {
                    let mut votes = [0u16; 125];
                    let mut used = 0;
                    for k in z.saturating_sub(2)..=(z + 2).min(d - 1) {
                        for j in y.saturating_sub(2)..=(y + 2).min(w - 1) {
                            for l in x.saturating_sub(2)..=(x + 2).min(w - 1) {
                                votes[used] = src[(k * w + j) * w + l];
                                used += 1;
                            }
                        }
                    }
                    let mut signed = votes;
                    votes.sort_unstable();
                    med16[i] = votes[62];
                    signed[used..].fill(32768);
                    signed.sort_unstable();
                    med32[i] = signed[62] as f32 - 32768.;
                }
            }
        }
    }
    measure(
        "max3",
        dims,
        1,
        &src,
        &maxima,
        0,
        |s, o| maximum_windowed_into(s, [true; 3], o).unwrap(),
        u32::from,
    );
    measure(
        "conv3",
        dims,
        1,
        &floats,
        &convolution,
        0,
        |s, o| convolve_windowed_into(s, view, o).unwrap(),
        f32::to_bits,
    );
    if w <= 256 {
        let mut scratch =
            vec![0u16; median_preferred_scratch_len::<u16>(Shape::new(dims).unwrap(), 2).unwrap()];
        measure(
            "med16",
            dims,
            2,
            &src,
            &med16,
            2 * scratch.len(),
            |s, o| median_windowed_into(s, 2, &mut scratch, o).unwrap(),
            u32::from,
        );
        let mut scratch = [0f32; 125];
        measure(
            "med32",
            dims,
            2,
            &floats,
            &med32,
            500,
            |s, o| median_windowed_into(s, 2, &mut scratch, o).unwrap(),
            f32::to_bits,
        );
    }
}
fn main() {
    if std::env::args().nth(1).as_deref() == Some("slabs") {
        println!("op,w,count,round,position,ns");
        run(32, 128);
        run(32, 512);
        return;
    }
    println!("op,d,h,w,layout,round,position,ns,scratch,pack_capacity,copied,allocs");
    for (d, w) in [(16, 64), (32, 128), (16, 256), (32, 512)] {
        run(d, w);
    }
}
