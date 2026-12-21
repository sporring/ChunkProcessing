//! Isolated process with one test. Count Rust requests, excluding C codec state.
use chunkprocessing_zarr::{Access, ZarrArray};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    fs,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Counter;
static MAX: AtomicUsize = AtomicUsize::new(0);
static TOTAL: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOC: Counter = Counter;

// SAFETY: forward unmodified allocation requests to the system allocator.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        MAX.fetch_max(layout.size(), Ordering::Relaxed);
        TOTAL.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
}

fn measure(label: &str, call: impl FnOnce()) {
    MAX.store(0, Ordering::Relaxed);
    TOTAL.store(0, Ordering::Relaxed);
    call();
    let largest = MAX.load(Ordering::Relaxed);
    let total = TOTAL.load(Ordering::Relaxed);
    println!("{label} largest={largest} total={total}");
    assert!(
        largest < 65536 && total < 131072,
        "unexpected payload allocation on {label}"
    );
}

#[test]
fn no_second_decoded_buffer() {
    let dir = std::env::temp_dir().join(format!("cp-zarr-alloc-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = vec![42u8; 4 << 20];
    let mut dst = vec![0; data.len()];
    for (name, codec) in [
        ("raw", ""),
        (
            "zstd",
            r#",{"name":"zstd","configuration":{"level":3,"checksum":false}}"#,
        ),
        (
            "blosc",
            r#",{"name":"blosc","configuration":{"typesize":1,"cname":"lz4","clevel":3,"shuffle":"noshuffle","blocksize":0}}"#,
        ),
    ] {
        let template = r#"{"zarr_format":3,"node_type":"array","shape":[4194304],"data_type":"uint8",
        "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4194304]}},
        "chunk_key_encoding":{"name":"default"},"fill_value":7,"codecs":[{"name":"bytes"}CODEC]}"#;
        fs::write(dir.join("zarr.json"), template.replace("CODEC", codec)).unwrap();
        let a = ZarrArray::open(&dir, Access::Close, data.len()).unwrap();
        a.write_chunk(&[0], &data).unwrap();
        if a.direct() {
            measure("raw write", || a.write_chunk(&[0], &data).unwrap());
        }
        a.read_chunk_into(&[0], &mut dst).unwrap();
        dst.fill(0);
        measure(name, || a.read_chunk_into(&[0], &mut dst).unwrap());
        assert_eq!(dst, data);
    }
    for (chunks, scratch) in [("[128,4096]", 0usize), ("[256,2048]", 524288)] {
        let dir = dir.join(format!("grid-{scratch}"));
        fs::create_dir(&dir).unwrap();
        let template = r#"{"zarr_format":3,"node_type":"array","shape":[1024,4096],"data_type":"uint8",
        "chunk_grid":{"name":"regular","configuration":{"chunk_shape":CHUNKS}},
        "chunk_key_encoding":{"name":"default"},"fill_value":7,"codecs":[{"name":"bytes"}]}"#;
        fs::write(dir.join("zarr.json"), template.replace("CHUNKS", chunks)).unwrap();
        let a = ZarrArray::open(&dir, Access::Close, data.len()).unwrap();
        dst.fill(0);
        for write in [true, false] {
            MAX.store(0, Ordering::Relaxed);
            TOTAL.store(0, Ordering::Relaxed);
            if write {
                a.write(&data, false).unwrap()
            } else {
                a.read_into(&mut dst).unwrap()
            }
            let total = TOTAL.load(Ordering::Relaxed);
            let largest = MAX.load(Ordering::Relaxed);
            println!("{chunks} write={write} largest={largest} total={total}");
            assert!(largest <= scratch.max(65536usize) && total < scratch + 131072);
        }
        assert_eq!(dst, data);
    }
    fs::remove_dir_all(dir).unwrap();
}
