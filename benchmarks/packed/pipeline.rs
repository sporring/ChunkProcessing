//! Compare complete binary pipelines. Stage boundaries exchange one plane.
use super::{
    allocations, bits,
    stream::{Storage, Stream},
};
use chunkprocessing::{
    threshold_into, BinaryFilter::*, BinaryView, BinaryViewMut, Comparison, View,
};
use std::{hint::black_box, time::Instant};

struct Chain<T> {
    open: Stream<T>,
    close: Stream<T>,
    last: Vec<Vec<T>>,
}

impl<T: Storage> Chain<T> {
    fn new(shape: [usize; 3]) -> Self {
        Self {
            open: Stream::new(shape, Open, 3, false),
            close: Stream::new(shape, Close, 5, false),
            last: vec![vec![T::default(); T::area(shape[1], shape[2])]],
        }
    }
    fn bytes(&self) -> usize {
        self.open.scratch() + self.close.scratch() + self.last[0].capacity() * size_of::<T>()
    }
    fn run(
        &mut self,
        mut feed: impl FnMut(&mut Stream<T>, usize, &mut [T]),
        sink: impl FnMut(usize, &[T]),
    ) {
        self.open.rewind();
        self.close
            .run(&[], |z, d| feed(&mut self.open, z, d), &mut self.last, sink);
    }
}

fn count(mask: &[u8]) -> u64 {
    mask.iter().map(|&x| u64::from(x)).sum()
}

fn threshold(src: &[u16], dst: &mut [u8]) {
    threshold_into(
        chunkprocessing::View::new(
            src,
            chunkprocessing::Shape::new([src.len() as u64]).unwrap(),
        )
        .unwrap(),
        black_box(128),
        Comparison::GreaterOrEqual,
        chunkprocessing::ViewMut::new(
            dst,
            chunkprocessing::Shape::new([src.len() as u64]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
}

pub fn trial(shape: [usize; 3], rounds: usize) {
    let [depth, h, w] = shape;
    let plane = chunkprocessing::Shape::new([h as u64, w as u64]).unwrap();
    let n = h * w;
    let source: Vec<Vec<u16>> = (0..depth)
        .map(|z| {
            (0..n)
                .map(|i| {
                    let v = ((i % w + z) / 31 + (i / w + z) / 27 + z / 13) % 2;
                    if (i + z).is_multiple_of(257) {
                        128
                    } else {
                        v as u16 * 255
                    }
                })
                .collect()
        })
        .collect();
    let mut byte = Chain::<u8>::new(shape);
    let mut packed = Chain::<u64>::new(shape);
    let mut library = Chain::<u64>::new(shape);
    library.open.use_library();
    library.close.use_library();
    assert_eq!(library.bytes(), packed.bytes());
    let mut expected = vec![vec![0; n]; depth];
    byte.run(
        |s, z, d| s.pull(z, d, |i, a| threshold(&source[i], a)),
        |z, a| expected[z].copy_from_slice(a),
    );
    let total: u64 = expected
        .iter()
        .flatten()
        .map(|&x| {
            assert!(x <= 1);
            u64::from(x)
        })
        .sum();
    if rounds > 0 {
        assert!(total > 0 && total < (depth * n) as u64);
    }
    let mut middle = vec![0u8; n];
    let mut decoded = vec![0u8; n];
    let mut exchange = vec![0u64; h * w.div_ceil(64)];
    let routes = [
        ("bytes", byte.bytes()),
        (
            "exchange",
            packed.bytes() + middle.capacity() + 8 * exchange.capacity(),
        ),
        ("retained", packed.bytes() + bits::BLOCK),
        ("library", library.bytes() + bits::BLOCK),
    ];
    // One-byte-plane scratch is shared across entry, intermediate and exit
    // conversions using a RefCell. The opening and closing pulls never overlap
    // a borrow of the same exchange buffer.
    let scratch = std::cell::RefCell::new(&mut middle[..]);
    for round in 0..=rounds {
        for pos in 0..routes.len() {
            let (route, payload) = routes[(round + pos) % routes.len()];
            let mut observed = 0u64;
            let verify = round == 0;
            let before = allocations::count();
            let start = Instant::now();
            match route {
                "bytes" => byte.run(
                    |s, z, d| s.pull(z, d, |i, a| threshold(&source[i], a)),
                    |z, a| {
                        observed += count(a);
                        if verify {
                            assert!(expected[z] == a);
                        }
                    },
                ),
                "exchange" => packed.run(
                    |s, z, d| {
                        s.pull(z, &mut exchange, |i, a| {
                            let mut tmp = scratch.borrow_mut();
                            threshold(&source[i], &mut tmp);
                            bits::pack_into(&tmp, w, a);
                        });
                        let mut tmp = scratch.borrow_mut();
                        bits::unpack_into(&exchange, w, &mut tmp);
                        bits::pack_into(&tmp, w, d);
                    },
                    |z, a| {
                        let mut tmp = scratch.borrow_mut();
                        bits::unpack_into(a, w, &mut tmp);
                        observed += count(&tmp);
                        if verify {
                            assert!(expected[z] == *tmp);
                        }
                    },
                ),
                "retained" => packed.run(
                    |s, z, d| {
                        s.pull(z, d, |i, a| {
                            bits::threshold_blocked_into(&source[i], black_box(128), w, a);
                        })
                    },
                    |z, a| {
                        observed += a.iter().map(|x| u64::from(x.count_ones())).sum::<u64>();
                        if verify {
                            bits::unpack_into(a, w, &mut decoded);
                            assert!(expected[z] == decoded);
                        }
                    },
                ),
                "library" => library.run(
                    |s, z, d| {
                        s.pull(z, d, |i, a| {
                            View::new(&source[i], plane)
                                .unwrap()
                                .threshold_into(
                                    black_box(128),
                                    Comparison::GreaterOrEqual,
                                    BinaryViewMut::packed(a, plane).unwrap(),
                                )
                                .unwrap();
                        })
                    },
                    |z, a| {
                        let mask = BinaryView::packed(a, plane).unwrap();
                        observed += mask.count();
                        if verify {
                            mask.copy_into(BinaryViewMut::bytes(&mut decoded, plane).unwrap())
                                .unwrap();
                            assert!(expected[z] == decoded);
                        }
                    },
                ),
                _ => unreachable!(),
            }
            let ns = start.elapsed().as_nanos();
            let allocs = allocations::count() - before;
            assert_eq!(allocs, 0);
            assert_eq!(observed, total);
            println!(
                "{depth},{h},{w},{route},{round},{pos},{ns},{},{observed},{allocs}",
                payload + 2 * n
            );
        }
    }
}

pub fn run() {
    println!("depth,height,width,route,round,position,ns,payload_bytes,foreground,allocs");
    for shape in [[32, 256, 256], [32, 257, 1025], [32, 1024, 1024]] {
        trial(shape, 9);
    }
}
