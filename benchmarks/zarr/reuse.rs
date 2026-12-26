//! Built as an example of each Zarr revision by reuse.py.
use chunkprocessing_zarr::{Access, ZarrArray, DEFAULT_LIMIT};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    env, fs,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

struct Counter;
#[global_allocator]
static ALLOC: Counter = Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn record(size: usize) {
    if TRACK.load(Relaxed) {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(size, Relaxed);
        PEAK.fetch_max(LIVE.fetch_add(size, Relaxed) + size, Relaxed);
    }
}

// SAFETY: all pointers and layouts passed through unchanged. Count one
// separate warm call, including path allocations, excluding C codec heaps.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        record(l.size());
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        record(l.size());
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if TRACK.load(Relaxed) {
            LIVE.fetch_sub(l.size(), Relaxed);
        }
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, old: Layout, size: usize) -> *mut u8 {
        if TRACK.load(Relaxed) {
            LIVE.fetch_sub(old.size(), Relaxed);
            record(size);
        }
        unsafe { System.realloc(p, old, size) }
    }
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let setup = args[1] == "setup";
    let mode = args[2].as_str();
    let (rows, cols) = match mode {
        "packed32" => (8, 4096),
        "packed256" | "blocks256" | "smooth256" => (64, 4096),
        "tiled256" => (128, 2048),
        _ => unreachable!(),
    };
    let mut data = vec![0u8; 2048 * 4096];
    let mut state = 17u32;
    for (i, b) in data.iter_mut().enumerate() {
        let y = i / 4096;
        let x = i % 4096;
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        *b = if mode == "smooth256" || (y / rows + x / cols) % 2 == 1 {
            ((x + y) / 8) as u8
        } else {
            state as u8
        };
    }
    if setup {
        let mut codecs = vec![serde_json::json!({"name":"bytes"})];
        match args[3].as_str() {
            "raw" => (),
            "zstd" => codecs.push(
                serde_json::json!({"name":"zstd","configuration":{"level":3,"checksum":true}}),
            ),
            name => codecs.push(serde_json::json!({"name":"blosc","configuration":{
                "typesize":1,"cname":name.strip_prefix("blosc-").unwrap(),
                "clevel":3,"shuffle":"noshuffle","blocksize":0}})),
        }
        let meta = serde_json::json!({"zarr_format":3,"node_type":"array","shape":[2048,4096],
            "data_type":"uint8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[rows,cols]}},
            "chunk_key_encoding":{"name":"default"},"fill_value":7,"codecs":codecs});
        fs::write("zarr.json", meta.to_string()).unwrap();
        ZarrArray::open(".", Access::Close, DEFAULT_LIMIT)
            .unwrap()
            .write(&data, false)
            .unwrap();
        return;
    }
    let array = ZarrArray::open(".", Access::ReadOnly, DEFAULT_LIMIT).unwrap();
    let mut dst = vec![0; data.len()];
    let mut times = [0; 10];
    for visit in 0..=times.len() {
        dst.fill(99);
        let counting = visit == times.len();
        TRACK.store(counting, Relaxed);
        let start = Instant::now();
        if mode == "blocks256" {
            for (i, block) in dst.chunks_exact_mut(rows * cols).enumerate() {
                array.read_chunk_into(&[i as u64, 0], block).unwrap();
            }
        } else {
            array.read_into(&mut dst).unwrap();
        }
        let elapsed = start.elapsed().as_nanos();
        TRACK.store(false, Relaxed);
        assert!(dst == data);
        if !counting {
            times[visit] = elapsed;
        }
    }
    assert_eq!(LIVE.load(Relaxed), 0);
    print!(
        "{},{},{}",
        CALLS.load(Relaxed),
        BYTES.load(Relaxed),
        PEAK.load(Relaxed)
    );
    for ns in times {
        print!(",{ns}");
    }
    println!();
}
