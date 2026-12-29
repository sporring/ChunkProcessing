//! Single-worker comparison against the shipping binary line kernels.
#[path = "../../tests/support/allocations.rs"]
mod allocations;
mod bits;
mod memory;
mod padding;
mod passes;
mod pipeline;
mod stream;
#[cfg(test)]
mod tests;

use chunkprocessing::{
    threshold_into,
    BinaryFilter::{self, *},
    Comparison,
};
use std::hint::black_box;
use std::time::Instant;
use stream::Stream;

const LEVEL: u16 = 31001;

fn check(src: &[Vec<u8>], dst: &[Vec<u8>]) {
    assert!(src == dst, "byte reference mismatch");
}

fn trial(shape: [usize; 3], filter: BinaryFilter, r: u32, rounds: usize) {
    let [depth, h, w] = shape;
    let n = h * w;
    let words = h * w.div_ceil(64);
    // Spatially coherent foreground and holes with deterministic texture.
    let mut state = 0x45678912u32;
    let intensities: Vec<Vec<u16>> = (0..depth)
        .map(|z| {
            (0..n)
                .map(|i| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    let object = ((i % w + z) / 31 + (i / w + z) / 27 + z / 13) % 2 == 0;
                    if state.is_multiple_of(257) {
                        LEVEL
                    } else {
                        u16::from(object) * 31001 + ((state >> 16) % 31001) as u16
                    }
                })
                .collect()
        })
        .collect();
    let masks: Vec<Vec<u8>> = intensities
        .iter()
        .map(|a| a.iter().map(|&x| u8::from(x >= LEVEL)).collect())
        .collect();
    let stored: Vec<_> = masks
        .iter()
        .map(|a| {
            let mut b = vec![0; words];
            bits::pack_into(a, w, &mut b);
            b
        })
        .collect();
    let mut byte = Stream::<u8>::new(shape, filter, r, true);
    let mut thresh = Stream::<u8>::new(shape, filter, r, false);
    let mut packed = Stream::<u64>::new(shape, filter, r, false);
    let mut retained = Stream::<u64>::new(shape, filter, r, true);
    let mut reference = vec![vec![0; n]; depth];
    let mut output = vec![vec![0; n]; depth];
    let mut packed_output = vec![vec![0; words]; depth];
    let mut scratch = vec![vec![0u64; words]];
    byte.run(&masks, |_, _| unreachable!(), &mut reference, |_, _| {});
    let ones: usize = reference.iter().flatten().map(|&v| usize::from(v)).sum();
    let passes = byte.passes();
    let pad = scratch[0].capacity() * 8;
    let routes = [
        ("bytes", byte.scratch(), n, n),
        ("convert", packed.scratch() + pad, n, n),
        ("threshold_bytes", thresh.scratch(), 2 * n, n),
        ("threshold_bits", packed.scratch() + pad, 2 * n, n),
        (
            "threshold_block",
            packed.scratch() + pad + bits::BLOCK,
            2 * n,
            n,
        ),
        ("retained", retained.scratch(), words * 8, words * 8),
    ];
    let calls = (1_048_576 / (depth * n)).max(1);
    for round in 0..=rounds {
        for position in 0..routes.len() {
            let index = (round + position) % routes.len();
            let (name, workspace, input, final_plane) = routes[index];
            if name == "retained" {
                for a in &mut packed_output {
                    a.fill(u64::MAX);
                }
            } else {
                for a in &mut output {
                    a.fill(77);
                }
            }
            let before = allocations::count();
            let start = Instant::now();
            for _ in 0..calls {
                match name {
                    "bytes" => byte.run(&masks, |_, _| unreachable!(), &mut output, |_, _| {}),
                    "convert" => packed.run(
                        &[],
                        |z, b| bits::pack_into(&masks[z], w, b),
                        &mut scratch,
                        |z, b| bits::unpack_into(b, w, &mut output[z]),
                    ),
                    "threshold_bytes" => thresh.run(
                        &[],
                        |z, b| {
                            threshold_into(
                                chunkprocessing::View::new(
                                    &intensities[z],
                                    chunkprocessing::Shape::new([intensities[z].len() as u64])
                                        .unwrap(),
                                )
                                .unwrap(),
                                black_box(LEVEL),
                                Comparison::GreaterOrEqual,
                                chunkprocessing::ViewMut::new(
                                    b,
                                    chunkprocessing::Shape::new([intensities[z].len() as u64])
                                        .unwrap(),
                                )
                                .unwrap(),
                            )
                            .unwrap()
                        },
                        &mut output,
                        |_, _| {},
                    ),
                    "threshold_bits" => packed.run(
                        &[],
                        |z, b| bits::threshold_into(&intensities[z], black_box(LEVEL), w, b),
                        &mut scratch,
                        |z, b| bits::unpack_into(b, w, &mut output[z]),
                    ),
                    "threshold_block" => packed.run(
                        &[],
                        |z, b| {
                            bits::threshold_blocked_into(&intensities[z], black_box(LEVEL), w, b)
                        },
                        &mut scratch,
                        |z, b| bits::unpack_into(b, w, &mut output[z]),
                    ),
                    "retained" => retained.run(
                        &stored,
                        |_, _| unreachable!(),
                        &mut packed_output,
                        |_, _| {},
                    ),
                    _ => unreachable!(),
                }
                black_box((&output, &packed_output));
            }
            let ns = start.elapsed().as_nanos();
            let allocs = allocations::count() - before;
            assert_eq!(allocs, 0);
            if name == "retained" {
                for (b, dst) in packed_output.iter().zip(&mut output) {
                    bits::unpack_into(b, w, dst);
                }
            }
            check(&reference, &output);
            let budget = workspace + input + final_plane;
            println!("{depth},{h},{w},{filter:?},{r},{passes},{name},{round},{position},{calls},{ns},{workspace},{budget},{ones},{allocs}");
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next();
    if mode.as_deref() == Some("--passes") {
        return passes::run();
    }
    if mode.as_deref() == Some("--padding") {
        return padding::run();
    }
    if mode.as_deref() == Some("--pipeline") {
        return pipeline::run();
    }
    if mode.as_deref() == Some("--rss") {
        return memory::measure(&args.next().unwrap(), &args.next().unwrap());
    }
    println!("depth,height,width,filter,radius,passes,route,round,position,calls,batch_ns,scratch_bytes,stream_bytes,foreground,allocs");
    let smoke = std::env::args().any(|a| a == "--smoke");
    let rounds = if smoke { 2 } else { 6 };
    let shapes = if smoke {
        &[[16, 256, 256], [16, 1024, 1024]][..]
    } else {
        &[
            [32, 64, 64],
            [32, 256, 256],
            [32, 512, 512],
            [32, 1024, 1024],
            [32, 257, 1025],
        ][..]
    };
    for &shape in shapes {
        for (f, r) in [
            (Dilate, 1),
            (Erode, 2),
            (Open, 1),
            (Dilate, 3),
            (Open, 3),
            (Close, 5),
        ] {
            if smoke && !matches!((f, r), (Dilate, 1) | (Open, 3)) {
                continue;
            }
            trial(shape, f, r, rounds);
        }
    }
    if !smoke {
        for d in [16, 128, 1024] {
            trial([d, 128, 128], Open, 3, rounds);
        }
    }
}
