//! Separate serial allocation probe. Excludes caller pixel storage from each delta.
use chunkprocessing_tiff::*;
use std::alloc::{GlobalAlloc, Layout as Allocation, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;
#[global_allocator]
static ALLOC: Counting = Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static COUNT: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forward unchanged layouts and addresses to System, without allocating
// for instrumentation. Default realloc counts a new allocation and a free.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Allocation) -> *mut u8 {
        let p = System.alloc(l);
        if !p.is_null() {
            COUNT.fetch_add(1, Relaxed);
            BYTES.fetch_add(l.size(), Relaxed);
            PEAK.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Allocation) {
        LIVE.fetch_sub(l.size(), Relaxed);
        System.dealloc(p, l);
    }
}
fn measure<T>(depth: usize, codec: u32, action: &str, f: impl FnOnce() -> T) -> T {
    let base = LIVE.load(Relaxed);
    PEAK.store(base, Relaxed);
    COUNT.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    let result = f();
    let peak = PEAK.load(Relaxed) - base;
    let delta = LIVE.load(Relaxed) as isize - base as isize;
    println!(
        "{depth},{codec},{action},{},{},{peak},{delta}",
        COUNT.load(Relaxed),
        BYTES.load(Relaxed)
    );
    if action == "read_page" && codec == 1 {
        assert!(peak < 4096);
    }
    result
}
fn main() {
    println!("pages,compression,stage,allocations,total_bytes,peak_added_bytes,live_delta");
    let layout = Layout {
        width: 512,
        height: 512,
        bits: 16,
        format: 1,
        channels: 1,
    };
    let src: Vec<u8> = (0..512 * 512)
        .flat_map(|x| (x as u16).to_ne_bytes())
        .collect();
    let mut dst = vec![0; src.len()];
    for (depth, codec) in [(1, 1), (64, 1), (256, 1), (64, 8)] {
        let p = std::env::temp_dir().join(format!("cp-probe-{}.tif", std::process::id()));
        let mut w = Writer::create(
            &p,
            Options {
                compression: codec,
                rows: 64,
                variant: 2,
                ..Default::default()
            },
        )
        .unwrap();
        measure(depth, codec, "write_page", || {
            w.write_page(layout, &src, "").unwrap()
        });
        measure(depth, codec, "append_rest", || {
            for _ in 1..depth {
                w.write_page(layout, &src, "").unwrap();
            }
        });
        measure(depth, codec, "finish", || w.finish().unwrap());
        let r = measure(depth, codec, "open", || {
            Reader::open(&p, Limits::default()).unwrap()
        });
        measure(depth, codec, "read_page", || {
            r.read_page_into(0, layout, &mut dst).unwrap()
        });
        assert_eq!(src, dst);
        for i in 1..depth {
            r.read_page_into(i, layout, &mut dst).unwrap();
            assert_eq!(src, dst);
        }
        drop(r);
        std::fs::remove_file(p).unwrap();
    }
}
