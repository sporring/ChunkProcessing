//! Dedicated test binary so counting allocations never affects library callers.
use chunkprocessing::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! { static COUNT: Cell<usize> = const { Cell::new(0) }; }
struct Counting;
#[global_allocator]
static ALLOC: Counting = Counting;

// SAFETY: forward each allocation and its matching layout unchanged to System.
// The thread-local counter is a const-initialized primitive without a destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn no_heap_in_constructor_or_kernel_loops() {
    let plan = Gaussian::new([1.; 3], None, GaussianMode::XyzZero).unwrap();
    let input = std::hint::black_box([3u16; 24]);
    let mut dst = [0; 24];
    let mut mask = [0; 24];
    let mut work = [0; 32];
    let mut filtered = [0.; 24];
    let before = COUNT.with(Cell::get);
    let s = [3, 2, 4];
    let parts = std::array::from_fn::<_, 3, _>(|i| {
        ImageView::new(&input[i * 8..], [1, 2, 4])
            .unwrap()
            .at([i as u64, 0, 0])
            .unwrap()
    });
    let grid = Window::grid(Shape::new(s).unwrap(), [1, 2, 4], &parts).unwrap();
    maximum_into(grid, [true; 3], ImageViewMut::new(&mut dst, s).unwrap()).unwrap();
    threshold_window_into(
        grid,
        2,
        Comparison::Greater,
        ImageViewMut::new(&mut mask, s).unwrap(),
    )
    .unwrap();
    plan.apply_u16(grid, ImageViewMut::new(&mut dst, s).unwrap(), &mut work)
        .unwrap();
    convolve_u16_plane_into(
        [3, 2, 4],
        1,
        &[&input[..8], &input[8..16], &input[16..]],
        [3; 3],
        &[0.25; 27],
        &mut dst[..8],
    )
    .unwrap();
    convolve_into(
        Window::whole(&[1.; 24], s).unwrap(),
        ImageView::new(&[1.; 27], [3; 3]).unwrap(),
        ImageViewMut::new(&mut filtered, s).unwrap(),
    )
    .unwrap();
    std::hint::black_box((&dst, &mask, &filtered));
    assert_eq!(COUNT.with(Cell::get) - before, 0);
}
