//! Serial benchmark host. All scheduling and workspace stay outside the crate.
mod convolution;
use chunkprocessing::{threshold_into, Ball, BallPass, BinaryOp, Comparison};
use std::hint::black_box;
use std::time::Instant;

fn measure(mut execute: impl FnMut(&mut [u8]), dst: &mut [u8]) {
    for _ in 0..10 {
        let start = Instant::now();
        execute(black_box(dst));
        black_box(&*dst);
        println!("ms {}", start.elapsed().as_secs_f64() * 1000.);
    }
}

// One ring for each intermediate. The next line determines its retention.
struct Ring {
    data: Vec<u8>,
    capacity: usize,
    next: usize,
    staging: Option<Vec<u8>>,
}

fn emit(
    lines: &[BallPass],
    rings: &mut [Ring],
    op: BinaryOp,
    src: &[u8],
    n: usize,
    z: usize,
    dst: &mut [u8],
) {
    let (line, previous) = lines.split_last().unwrap();
    let range = line.input_range(op, n, z).unwrap();
    let plane = n * n;
    // At most three planes per pass for the benchmark radii 1 and 3.
    let mut views = [&[][..]; 3];
    let first = range.start;
    let len = range.len();
    if let Some((ring, earlier)) = rings.split_last_mut() {
        while ring.next < range.end {
            let start = ring.next % ring.capacity * plane;
            emit(
                previous,
                earlier,
                op,
                src,
                n,
                ring.next,
                &mut ring.data[start..start + plane],
            );
            ring.next += 1;
        }
        for (view, i) in views.iter_mut().zip(range) {
            let start = i % ring.capacity * plane;
            *view = &ring.data[start..start + plane];
        }
        // Control: gather every multi-plane window into contiguous scratch.
        // Include the center plane, and reuse the scratch on subsequent calls.
        if let Some(buffer) = &mut ring.staging {
            for (input, target) in views[..len].iter_mut().zip(buffer.chunks_exact_mut(plane)) {
                target.copy_from_slice(input);
                *input = target;
            }
        }
    } else {
        for (view, i) in views.iter_mut().zip(range) {
            *view = &src[i * plane..(i + 1) * plane];
        }
    }
    line.apply(
        chunkprocessing::BinaryPlaneWindow::bytes(
            chunkprocessing::Shape::new([n as u64; 3]).unwrap(),
            first,
            &views[..len],
        )
        .unwrap(),
        op,
        z,
        chunkprocessing::BinaryViewMut::bytes(
            dst,
            chunkprocessing::Shape::new([n as u64; 2]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let (case, n) = (args[1].as_str(), args[2].parse::<usize>().unwrap());
    if case.starts_with("convolve") || case.starts_with("zline") || case == "copy" {
        return convolution::run(case, n, &args[3], &args[4], &args[5..]);
    }
    let mut dst = vec![0u8; n.pow(3)];
    if case.starts_with("threshold") {
        use std::io::Read;
        let mut src = vec![0u16; dst.len()];
        // Input is little endian. Avoid a second full input allocation.
        let mut file = std::fs::File::open(&args[3]).unwrap();
        let mut bytes = vec![0u8; 2 * n * n];
        for plane in src.chunks_mut(n * n) {
            file.read_exact(&mut bytes).unwrap();
            for (p, pair) in plane.iter_mut().zip(bytes.chunks_exact(2)) {
                *p = u16::from_le_bytes([pair[0], pair[1]]);
            }
        }
        let block = if case == "threshold-planes" {
            n * n
        } else {
            src.len()
        };
        measure(
            |out| {
                for (input, output) in src.chunks(block).zip(out.chunks_mut(block)) {
                    threshold_into(
                        chunkprocessing::View::new(
                            input,
                            chunkprocessing::Shape::new([block as u64]).unwrap(),
                        )
                        .unwrap(),
                        128,
                        Comparison::GreaterOrEqual,
                        chunkprocessing::ViewMut::new(
                            output,
                            chunkprocessing::Shape::new([block as u64]).unwrap(),
                        )
                        .unwrap(),
                    )
                    .unwrap();
                }
            },
            &mut dst,
        );
    } else {
        let src = std::fs::read(&args[3]).unwrap();
        let op = if case.starts_with("erode") {
            BinaryOp::Erode
        } else {
            BinaryOp::Dilate
        };
        let radius = if case.contains('3') { 3 } else { 1 };
        let filter = if op == BinaryOp::Erode {
            chunkprocessing::BinaryFilter::Erode
        } else {
            chunkprocessing::BinaryFilter::Dilate
        };
        let lines: Vec<_> = Ball::new(radius)
            .unwrap()
            .approximate()
            .passes(filter)
            .map(|(_, pass)| pass)
            .collect();
        if case.ends_with("-full") {
            // Control: materialize each pass, reusing two full intermediate buffers.
            let mut a = vec![0; src.len()];
            let mut b = vec![0; src.len()];
            measure(
                |out| {
                    for (i, line) in lines.iter().enumerate() {
                        let (input, output) = if i == 0 {
                            (&src, &mut a)
                        } else if i % 2 == 1 {
                            (&a, &mut b)
                        } else {
                            (&b, &mut a)
                        };
                        let target = if i + 1 == lines.len() {
                            &mut *out
                        } else {
                            output.as_mut_slice()
                        };
                        for (z, dest) in target.chunks_mut(n * n).enumerate() {
                            let range = line.input_range(op, n, z).unwrap();
                            let mut views = [&[][..]; 3];
                            let first = range.start;
                            let len = range.len();
                            for (v, j) in views.iter_mut().zip(range) {
                                *v = &input[j * n * n..(j + 1) * n * n];
                            }
                            line.apply(
                                chunkprocessing::BinaryPlaneWindow::bytes(
                                    chunkprocessing::Shape::new([n as u64; 3]).unwrap(),
                                    first,
                                    &views[..len],
                                )
                                .unwrap(),
                                op,
                                z,
                                chunkprocessing::BinaryViewMut::bytes(
                                    dest,
                                    chunkprocessing::Shape::new([n as u64; 2]).unwrap(),
                                )
                                .unwrap(),
                            )
                            .unwrap();
                        }
                    }
                },
                &mut dst,
            );
        } else {
            let mut rings: Vec<_> = lines[1..]
                .iter()
                .map(|line| {
                    let capacity = line.input_range(op, n, n / 2).unwrap().len();
                    Ring {
                        data: vec![0; capacity * n * n],
                        capacity,
                        next: 0,
                        staging: (case.ends_with("-staged") && capacity > 1)
                            .then(|| vec![0; capacity * n * n]),
                    }
                })
                .collect();
            let scratch: usize = rings.iter().map(|ring| ring.data.len()).sum();
            println!("ring_bytes {scratch}");
            measure(
                |out| {
                    for ring in &mut rings {
                        ring.next = 0;
                    }
                    for (z, plane) in out.chunks_mut(n * n).enumerate() {
                        emit(&lines, &mut rings, op, &src, n, z, plane);
                    }
                },
                &mut dst,
            );
        }
    }
    std::fs::write(&args[4], dst).unwrap();
}
