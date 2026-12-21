//! Run in its own test process. Caller buffers are allocated before tracking.
use chunkprocessing_hdf5::{Options, Reader, Writer, DEFAULT_LIMIT};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counter;
static MAX: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOC: Counter = Counter;

// SAFETY: forward all requests to System unchanged.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        MAX.fetch_max(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        MAX.fetch_max(size, Relaxed);
        unsafe { System.realloc(p, layout, size) }
    }
}

#[test]
fn no_region_sized_temporary() {
    let path = std::env::temp_dir().join(format!("cp-region-{}.h5", std::process::id()));
    let shape = [64, 256, 512];
    let mut image = vec![32001u16; 64 * 256 * 512];
    for (chunks, level) in [
        (&[][..], 0),
        (&[4, 128, 128][..], 0),
        (&[4, 128, 128][..], 4),
    ] {
        let mut w = Writer::create::<u16>(
            &path,
            "image",
            &shape,
            chunks,
            Options {
                deflate: level,
                ..Default::default()
            },
        )
        .unwrap();
        MAX.store(0, Relaxed);
        w.write(&[0; 3], &shape, &image).unwrap();
        w.finish().unwrap();
        let write = MAX.load(Relaxed);
        image.fill(0);
        let r = Reader::open(&path, "image", DEFAULT_LIMIT).unwrap();
        MAX.store(0, Relaxed);
        r.read_into(&[0; 3], &shape, &mut image).unwrap();
        let read = MAX.load(Relaxed);
        eprintln!("chunks={chunks:?} deflate={level} largest requests: read={read} write={write}");
        assert!(read < image.len() * 2 && write < image.len() * 2);
        assert!(image.iter().all(|&x| x == 32001));
        drop(r);
        std::fs::remove_file(&path).unwrap();
    }
}
