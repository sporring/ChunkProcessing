//! Compare the pre-window plane API, one checked window per call and reuse.
//! Build against two libraries as described in PLANE_WINDOW.md at 2bb1331.
use chunkprocessing::Shape;
use chunkprocessing::{derivatives, median, PlaneWindow, ViewMut};
use std::{hint::black_box, time::Instant};

const FIRST: usize = 40;
const OUTPUTS: usize = 4;
const Z: usize = FIRST + 2;

fn measure<T: PartialEq + Copy + std::fmt::Debug>(
    op: &str,
    w: usize,
    sentinel: T,
    mut run: impl FnMut(usize, usize, &mut [T]),
) {
    let area = w * w;
    let mut reference = vec![sentinel; area * OUTPUTS];
    for (i, p) in reference.chunks_exact_mut(area).enumerate() {
        run(0, Z + i, p);
    }
    let mut dst = vec![sentinel; area * OUTPUTS];
    let repeat = if op == "median" {
        1
    } else {
        (65536 / area).max(1) * 4
    };
    for round in 0..=12 {
        for step in 0..3 {
            let mode = (round + step) % 3;
            dst.fill(sentinel);
            let start = Instant::now();
            for _ in 0..repeat {
                for (i, p) in dst.chunks_exact_mut(area).enumerate() {
                    run(mode, black_box(Z + i), black_box(p));
                    black_box(&*p);
                }
            }
            let ns = start.elapsed().as_nanos();
            assert_eq!(dst, reference, "{op} {mode}");
            println!(
                "{op},{w},{round},{step},{},{},{ns}",
                ["previous", "exact", "reuse"][mode],
                repeat * OUTPUTS
            );
        }
    }
}

fn main() {
    println!("operation,width,round,position,route,calls,batch_ns");
    for w in [32, 256] {
        let dims = [100, w, w];
        let shape = baseline::Shape::new(dims.map(|n| n as u64)).unwrap();
        let data: Vec<Vec<f32>> = (0..8)
            .map(|p| {
                (0..w * w)
                    .map(|i| ((i * 31 + i / 57 + p * 41) % 97) as f32)
                    .collect()
            })
            .collect();
        let table: Vec<_> = data.iter().map(Vec::as_slice).collect();
        let domain = Shape::new(dims.map(|n| n as u64)).unwrap();
        let retained = PlaneWindow::new(domain, FIRST, &table).unwrap();
        let taps: [f32; 27] = std::array::from_fn(|i| (1 + i % 3) as f32 / 32.);
        let mut scratch = [0.; 27];
        // Match the sampling order of the pre-0.2 control.
        let mut kernel = taps;
        kernel.reverse();
        for op in ["fixed", "axis_z", "laplacian", "median"] {
            measure(op, w, f32::NAN, |mode, z, dst| {
                let first = z - 1;
                let i = first - FIRST;
                let exact = || &table[i..i + 3];
                if mode == 0 {
                    match op {
                        "fixed" => {
                            baseline::convolve_f32_plane_into(dims, z, exact(), [3; 3], &taps, dst)
                                .unwrap()
                        }
                        "axis_z" => baseline::convolve_axis_plane_into(
                            dims,
                            z,
                            exact(),
                            baseline::Axis::Z,
                            &taps[..3],
                            dst,
                        )
                        .unwrap(),
                        "laplacian" => {
                            baseline::filters::laplacian_plane_into(dims, z, exact(), [dst])
                                .unwrap()
                        }
                        _ => baseline::filters::median_plane_into(
                            shape,
                            z as u64,
                            exact(),
                            1,
                            dst,
                            &mut scratch,
                        )
                        .unwrap(),
                    }
                } else {
                    let src = if mode == 1 {
                        PlaneWindow::new(domain, first, exact()).unwrap()
                    } else {
                        retained
                    };
                    match op {
                        "fixed" => chunkprocessing::convolve_plane_into(
                            src,
                            z,
                            chunkprocessing::View::new(
                                &kernel,
                                chunkprocessing::Shape::new([3; 3]).unwrap(),
                            )
                            .unwrap(),
                            dst,
                        )
                        .unwrap(),
                        "axis_z" => chunkprocessing::convolve_axis_plane_into(
                            src,
                            z,
                            chunkprocessing::Axis::Z,
                            &kernel[24..],
                            dst,
                        )
                        .unwrap(),
                        "laplacian" => derivatives::laplacian_plane_into(src, z, [dst]).unwrap(),
                        _ => median::median_plane_into(
                            src,
                            z,
                            1,
                            &mut scratch,
                            ViewMut::new(dst, Shape::new([w as u64; 2]).unwrap()).unwrap(),
                        )
                        .unwrap(),
                    }
                }
            });
        }
        let masks: Vec<Vec<_>> = data
            .iter()
            .map(|p| p.iter().map(|&x| u8::from(x > 50.)).collect())
            .collect();
        let table: Vec<_> = masks.iter().map(Vec::as_slice).collect();
        let retained = chunkprocessing::BinaryPlaneWindow::bytes(domain, FIRST, &table).unwrap();
        let old = baseline::binary_lines(2).unwrap().nth(2).unwrap();
        let line = chunkprocessing::Ball::new(2)
            .unwrap()
            .approximate()
            .decompose()
            .nth(2)
            .unwrap();
        measure("dilate_z", w, 99u8, |mode, z, dst| {
            let i = z - 1 - FIRST;
            if mode == 0 {
                old.apply_into(baseline::BinaryOp::Dilate, dims, z, &table[i..i + 4], dst)
                    .unwrap();
            } else {
                let src = if mode == 1 {
                    chunkprocessing::BinaryPlaneWindow::bytes(domain, z - 1, &table[i..i + 4])
                        .unwrap()
                } else {
                    retained
                };
                line.apply(
                    src,
                    chunkprocessing::BinaryOp::Dilate,
                    z,
                    chunkprocessing::BinaryViewMut::bytes(dst, Shape::new([w as u64; 2]).unwrap())
                        .unwrap(),
                )
                .unwrap();
            }
        });
    }
}
