// Standalone numerical probe. No scheduling or spool in either timed route.
use chunkprocessing::{morphology, Shape, View, ViewMut, Window};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    io::{BufWriter, Write},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

struct Counter;
static CALLS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOC: Counter = Counter;

// SAFETY: forward all allocation requests unchanged to the system allocator.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
fn measure<T>(side: usize, visit: usize, stage: &str, f: impl FnOnce() -> T) -> T {
    let n = CALLS.load(Relaxed);
    let start = Instant::now();
    let result = std::hint::black_box(f());
    let ns = start.elapsed().as_nanos();
    assert_eq!(n, CALLS.load(Relaxed));
    if visit < 9 {
        println!("{side},ramp,{visit},{stage},{ns},0");
    }
    result
}

// Independent 6-neighbour flood fill. Its stack and result are validation storage.
fn oracle(input: &[Vec<u8>], w: usize) -> Vec<u32> {
    let area = w * w;
    let mut out = vec![0; input.len() * area];
    let mut stack = Vec::new();
    let mut id = 0;
    for start in 0..out.len() {
        if out[start] != 0 || input[start / area][start % area] == 0 {
            continue;
        }
        id += 1;
        out[start] = id;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let mut add = |j: usize| {
                if out[j] == 0 && input[j / area][j % area] != 0 {
                    out[j] = id;
                    stack.push(j);
                }
            };
            for (stride, dim) in [(1, w), (w, w), (area, input.len())] {
                let x = (i / stride) % dim;
                if x > 0 {
                    add(i - stride)
                }
                if x + 1 < dim {
                    add(i + stride)
                }
            }
        }
    }
    out
}

fn root(p: &mut [u32], mut i: u32) -> u32 {
    while p[i as usize] != i {
        let next = p[i as usize];
        p[i as usize] = p[next as usize];
        i = next;
    }
    i
}

// Only adjacent faces touch. Namespaces use disjoint ranges plus a zero
// slot for each map. Skip repeated contacts without materializing a pair list.
fn face(left: &[u32], right: &[u32], offset: u32, p: &mut [u32]) {
    assert_eq!(left.len(), right.len());
    let mut last = (0, 0);
    for (&a, &b) in left.iter().zip(right) {
        if a == 0 || b == 0 || (a, b) == last {
            continue;
        }
        last = (a, b);
        let x = root(p, a);
        let y = root(p, b + offset);
        p[x.max(y) as usize] = x.min(y);
    }
}
fn compact(p: &mut [u32], offset: usize) -> u32 {
    p[offset] = 0;
    let mut count = 0;
    for i in 1..p.len() {
        let j = p[i] as usize;
        p[i] = if j == i {
            count += 1;
            count
        } else {
            p[j]
        };
    }
    count
}
fn remap(plane: &mut [u32], map: &[u32]) {
    for v in plane {
        *v = map[*v as usize];
    }
}

fn run(w: usize, cut: usize, input: Vec<Vec<u8>>, pair: usize, check_only: bool) {
    let area = w * w;
    let split = cut * area;
    let n = area * input.len();
    let expected = oracle(&input, w);
    let objects = *expected.iter().max().unwrap();
    if !check_only && std::env::args().nth(1).as_deref() == Some("oracle") {
        let mut f = BufWriter::new(
            std::fs::File::create(format!("target/stack-regressions/{w}.bin")).unwrap(),
        );
        for v in expected {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        f.flush().unwrap();
        return;
    }
    let views: Vec<Vec<_>> = [&input[..cut], &input[cut..]]
        .map(|part| {
            part.iter()
                .enumerate()
                .map(|(z, p)| {
                    View::new(p, [1, w as u64, w as u64])
                        .unwrap()
                        .at([z as u64, 0, 0])
                        .unwrap()
                })
                .collect::<Vec<_>>()
        })
        .into();
    let windows = [0, 1].map(|i| {
        Window::slabs(
            Shape::new([views[i].len() as u64, w as u64, w as u64]).unwrap(),
            0,
            &views[i],
        )
        .unwrap()
    });
    let len = windows
        .iter()
        .map(|x| morphology::label_workspace_len(x.shape()).unwrap())
        .max()
        .unwrap();
    let mut parents = vec![0u32; len];
    let mut wide_parents = vec![0usize; len];
    let mut labels = vec![0u32; n];
    let mut wide = vec![0usize; n];
    let mut map = vec![0u32; n.div_ceil(2) + 3];
    for visit in if check_only { 9..10 } else { 0..9 } {
        let mut counts = [0usize; 2];
        for wide_first in [true, false] {
            let use_wide = wide_first ^ ((visit + pair) % 2 == 1);
            let found = measure(
                w,
                visit,
                if use_wide { "local64" } else { "local32" },
                || {
                    if use_wide {
                        let (a, b) = wide.split_at_mut(split);
                        [
                            morphology::label_windowed_into(
                                windows[0],
                                1,
                                &mut wide_parents,
                                ViewMut::new(a, windows[0].shape().extents()).unwrap(),
                            )
                            .unwrap(),
                            morphology::label_windowed_into(
                                windows[1],
                                1,
                                &mut wide_parents,
                                ViewMut::new(b, windows[1].shape().extents()).unwrap(),
                            )
                            .unwrap(),
                        ]
                    } else {
                        let (a, b) = labels.split_at_mut(split);
                        [
                            morphology::connected_components_windowed_into(
                                windows[0],
                                &mut parents,
                                ViewMut::new(a, windows[0].shape().extents()).unwrap(),
                            )
                            .unwrap() as usize,
                            morphology::connected_components_windowed_into(
                                windows[1],
                                &mut parents,
                                ViewMut::new(b, windows[1].shape().extents()).unwrap(),
                            )
                            .unwrap() as usize,
                        ]
                    }
                },
            );
            if wide_first {
                counts = found
            } else {
                assert_eq!(counts, found)
            }
        }
        let offset = counts[0] + 1;
        let table = &mut map[..offset + counts[1] + 1];
        for (i, p) in table.iter_mut().enumerate() {
            *p = i as u32;
        }
        let (a, b) = labels.split_at_mut(split);
        measure(w, visit, "seam", || {
            face(&a[split - area..], &b[..area], offset as u32, table)
        });
        let got = measure(w, visit, "compact", || compact(table, offset));
        assert_eq!(got, objects);
        assert!(a
            .iter()
            .chain(b.iter())
            .zip(&wide)
            .all(|(&x, &y)| x as usize == y));
        measure(w, visit, "remap", || {
            for plane in a.chunks_exact_mut(area) {
                remap(plane, &table[..offset]);
            }
            for plane in b.chunks_exact_mut(area) {
                remap(plane, &table[offset..]);
            }
        });
        assert!(labels == expected);
    }
    if !check_only {
        eprintln!(
            "w={w} split={cut}+{} objects={objects} parents={len}",
            input.len() - cut
        );
    }
}

fn main() {
    let pair = std::env::args()
        .nth(1)
        .unwrap()
        .parse::<usize>()
        .unwrap_or(0);
    assert_eq!(size_of::<usize>(), 8);
    for kind in 0..5 {
        let input = (0..5)
            .map(|z| {
                (0..49)
                    .map(|i| match kind {
                        0 => 0,
                        1 => 1,
                        2 => (i + z) % 2,
                        3 => u8::from(i == 0 || i == 6 || (z == 4 && i < 7)),
                        _ => u8::from((i as usize * 51 + z as usize * 283) % 101 < 37),
                    })
                    .collect()
            })
            .collect();
        run(7, 2, input, pair, true);
    }
    let mut shapes = [(512, 22, 21), (1024, 6, 5)];
    if pair % 2 == 1 {
        shapes.reverse()
    }
    for (w, a, b) in shapes {
        let input = (0..a + b)
            .map(|z| {
                (0..w * w)
                    .map(|i| u8::from((3 * (i % w) + 5 * (i / w) + 11 * z) % 256 >= 128))
                    .collect()
            })
            .collect();
        run(w, a, input, pair, false);
    }
}
