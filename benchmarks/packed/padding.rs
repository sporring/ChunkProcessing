//! Matched packed input and output. Only morphology runs under the timer.
use super::{allocations, bits, stream::Stream};
use chunkprocessing::{Ball, BinaryFilter::*, BinaryView, BinaryViewMut, Shape};
use std::time::Instant;

fn trial(shape: [usize; 3]) {
    let [depth, h, w] = shape;
    let area = h * w.div_ceil(64);
    let len = depth * area;
    let pack = |planes: &[Vec<u8>]| {
        planes
            .iter()
            .map(|pixels| {
                let mut plane = vec![0; area];
                bits::pack_into(pixels, w, &mut plane);
                plane
            })
            .collect::<Vec<_>>()
    };
    let (src, opened, expected) = {
        let bytes: Vec<Vec<u8>> = (0..depth)
            .map(|z| {
                (0..h * w)
                    .map(|i| {
                        let v = ((i % w + z) / 31 + (i / w + z) / 27 + z / 13) % 2;
                        if (i + z).is_multiple_of(257) {
                            1
                        } else {
                            v as u8
                        }
                    })
                    .collect()
            })
            .collect();
        let mut a = vec![vec![0; h * w]; depth];
        let mut b = a.clone();
        Stream::new(shape, Open, 3, true).run(&bytes, |_, _| unreachable!(), &mut a, |_, _| {});
        Stream::new(shape, Close, 5, true).run(&a, |_, _| unreachable!(), &mut b, |_, _| {});
        (pack(&bytes), pack(&a).concat(), pack(&b).concat())
    };
    let ones: u64 = expected.iter().map(|x| u64::from(x.count_ones())).sum();
    assert!(ones > 0 && ones < (depth * h * w) as u64);
    let dense = src.concat();
    let mut scratch = vec![!0; len];
    let mut a = vec![!0; len];
    let mut b = vec![!0; len];
    let mut open = Stream::<u64>::new(shape, Open, 3, true);
    let mut close = Stream::<u64>::new(shape, Close, 5, true);
    open.use_library();
    close.use_library();
    let mut c = vec![vec![!0; area]; depth];
    let mut d = c.clone();
    let volume = Shape::new(shape.map(|n| n as u64)).unwrap();
    for round in 0..=8 {
        for pos in 0..2 {
            let resident = (round + pos) % 2 == 0;
            let (route, work) = if resident {
                a.fill(!0);
                b.fill(!0);
                scratch.fill(!0);
                ("resident", scratch.capacity() * 8)
            } else {
                for plane in c.iter_mut().chain(&mut d) {
                    plane.fill(!0);
                }
                ("streamed", open.scratch() + close.scratch())
            };
            let before = allocations::count();
            let start = Instant::now();
            if resident {
                Ball::new(3)
                    .unwrap()
                    .approximate()
                    .apply_packed_with_workspace(
                        BinaryView::packed(&dense, volume).unwrap(),
                        Open,
                        &mut scratch,
                        BinaryViewMut::packed(&mut a, volume).unwrap(),
                    )
                    .unwrap();
                Ball::new(5)
                    .unwrap()
                    .approximate()
                    .apply_packed_with_workspace(
                        BinaryView::packed(&a, volume).unwrap(),
                        Close,
                        &mut scratch,
                        BinaryViewMut::packed(&mut b, volume).unwrap(),
                    )
                    .unwrap();
            } else {
                open.run(&src, |_, _| unreachable!(), &mut c, |_, _| {});
                close.run(&c, |_, _| unreachable!(), &mut d, |_, _| {});
            }
            let ns = start.elapsed().as_nanos();
            let allocs = allocations::count() - before;
            assert_eq!(allocs, 0);
            if resident {
                assert!(a == opened && b == expected);
            } else {
                for z in 0..depth {
                    assert!(c[z] == opened[z * area..(z + 1) * area]);
                    assert!(d[z] == expected[z * area..(z + 1) * area]);
                }
            }
            println!("{depth},{h},{w},{route},{round},{pos},{ns},{work},{ones},{allocs}");
        }
    }
}

pub fn run() {
    println!("depth,height,width,route,round,position,ns,scratch_bytes,foreground,allocs");
    for w in [63, 64, 65, 1023, 1024, 1025] {
        trial([32, 257, w]);
    }
    trial([32, 1024, 1024]);
}
