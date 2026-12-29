//! Isolate streamed radius-one dilation, including both checked descriptors.
use super::allocations;
use chunkprocessing::{Ball, BinaryPlaneWindow, BinaryView, BinaryViewMut, Shape};
use std::hint::black_box;
use std::time::Instant;

pub fn run() {
    println!("width,axis,round,bytes,calls,batch_ns");
    for w in [16usize, 64, 257, 512, 513, 1024] {
        let shape = Shape::new([10, w as u64, w as u64]).unwrap();
        let plane = Shape::new([w as u64, w as u64]).unwrap();
        let data: Vec<_> = (0..3)
            .map(|p| {
                (0..w * w)
                    .map(|i| ((i * 37 + p * 11) % 23 < 10) as u8)
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut packed = vec![vec![0u64; w * w.div_ceil(64)]; 3];
        for i in 0..3 {
            BinaryView::bytes(&data[i], plane)
                .unwrap()
                .copy_into(BinaryViewMut::packed(&mut packed[i], plane).unwrap())
                .unwrap();
        }
        let a: Vec<_> = data.iter().map(Vec::as_slice).collect();
        let b: Vec<_> = packed.iter().map(Vec::as_slice).collect();
        let mut out = vec![0; w * w];
        let mut bits = vec![0; packed[0].len()];
        let mut check = out.clone();
        for (i, pass) in Ball::new(1).unwrap().approximate().decompose().enumerate() {
            let calls = (24_000_000 / (w * w)).clamp(32, 50_000);
            for iteration in 0..8 {
                for order in 0..2 {
                    let bytes = (order + iteration) % 2 == 0;
                    let count = allocations::count();
                    let t = Instant::now();
                    if bytes {
                        for _ in 0..calls {
                            let win = BinaryPlaneWindow::bytes(black_box(shape), 4, black_box(&a))
                                .unwrap();
                            pass.dilate(
                                win,
                                5,
                                BinaryViewMut::bytes(black_box(&mut out), plane).unwrap(),
                            )
                            .unwrap();
                        }
                    } else {
                        for _ in 0..calls {
                            let win = BinaryPlaneWindow::packed(black_box(shape), 4, black_box(&b))
                                .unwrap();
                            pass.dilate(
                                win,
                                5,
                                BinaryViewMut::packed(black_box(&mut bits), plane).unwrap(),
                            )
                            .unwrap();
                        }
                    }
                    let ns = t.elapsed().as_nanos();
                    assert_eq!(count, allocations::count());
                    println!("{w},{i},{iteration},{bytes},{calls},{ns}");
                }
                BinaryView::packed(&bits, plane)
                    .unwrap()
                    .copy_into(BinaryViewMut::bytes(&mut check, plane).unwrap())
                    .unwrap();
                assert_eq!(check, out);
            }
        }
    }
}
