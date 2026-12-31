//! Experimental radius-one +X dilation on complete groups of 64 mask bytes.
//! This is an isolated layout control. The production API retains byte masks.
use chunkprocessing::Shape;
use chunkprocessing::{Ball, BinaryOp, BinaryPlaneWindow, BinaryViewMut};
use std::{hint::black_box, time::Instant};

fn pack(src: &[u8]) -> u64 {
    let mut word = 0;
    for (i, &v) in src.as_chunks::<8>().0.iter().enumerate() {
        // Canonical bytes only. Shift bit 8*j to bit 56+j using multiplication.
        let bits = u64::from_le_bytes(v).wrapping_mul(0x0102_0408_1020_4080) >> 56;
        word |= bits << (8 * i);
    }
    word
}

fn unpack(word: u64, out: &mut [u8]) {
    for (i, dst) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let nibble = ((word >> (4 * i)) & 15) as u32;
        // Place each of four bits at the start of its own byte.
        *dst = (nibble * 0x20_4081 & 0x0101_0101).to_le_bytes();
    }
}

fn packed(src: &[u64], width: usize, out: &mut [u64]) {
    for (a, d) in src.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let last = width - 1;
        for i in 0..last {
            d[i] = a[i] | (a[i] >> 1) | (a[i + 1] << 63);
        }
        d[last] = a[last] | (a[last] >> 1);
    }
}

fn converted(src: &[u8], width: usize, out: &mut [u8]) {
    for (a, d) in src.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        for (i, dst) in d.chunks_exact_mut(64).enumerate() {
            let word = pack(&a[64 * i..64 * i + 64]);
            let carry = u64::from(a.get(64 * i + 64).copied().unwrap_or(0));
            unpack(word | (word >> 1) | (carry << 63), dst);
        }
    }
}

fn main() {
    println!("operation,samples,round,position,route,calls,batch_ns");
    let line = Ball::new(1)
        .unwrap()
        .approximate()
        .decompose()
        .next()
        .unwrap();
    let mut state = 0xda3f2a81u32;
    for w in [64, 256, 512, 1024] {
        let n = w * w;
        let src: Vec<_> = (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 31) as u8
            })
            .collect();
        let words: Vec<_> = src.chunks_exact(64).map(pack).collect();
        let mut bits = vec![0u64; words.len()];
        let planes = [src.as_slice()];
        let window =
            BinaryPlaneWindow::bytes(Shape::new([1, w as u64, w as u64]).unwrap(), 0, &planes)
                .unwrap();
        let expected: Vec<_> = (0..n)
            .map(|i| {
                if i % w == w - 1 {
                    src[i]
                } else {
                    src[i].max(src[i + 1])
                }
            })
            .collect();
        let mut out = vec![0; n];
        let calls = (1048576 / n).max(1);
        for round in 0..=12 {
            for position in 0..3 {
                let route = ["bytes", "packed", "converted"][(round + position) % 3];
                out.fill(99);
                bits.fill(0);
                let start = Instant::now();
                match route {
                    "bytes" => {
                        for _ in 0..calls {
                            line.apply(
                                window,
                                black_box(BinaryOp::Dilate),
                                0,
                                BinaryViewMut::bytes(
                                    black_box(&mut out),
                                    Shape::new([w as u64; 2]).unwrap(),
                                )
                                .unwrap(),
                            )
                            .unwrap();
                        }
                    }
                    "packed" => {
                        for _ in 0..calls {
                            packed(&words, w / 64, black_box(&mut bits));
                        }
                    }
                    _ => {
                        for _ in 0..calls {
                            converted(&src, w, black_box(&mut out));
                        }
                    }
                }
                let ns = start.elapsed().as_nanos();
                if route == "packed" {
                    for (&b, d) in bits.iter().zip(out.chunks_exact_mut(64)) {
                        unpack(b, d);
                    }
                }
                assert!(out == expected);
                println!("dilate-x,{n},{round},{position},{route},{calls},{ns}");
            }
        }
    }
}
