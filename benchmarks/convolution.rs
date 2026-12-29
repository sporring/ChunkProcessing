//! Benchmark-only, native little-endian Float32 streams.
use chunkprocessing::PlaneWindow;
use chunkprocessing::{convolve_plane_into, convolve_windowed_into, Shape, View, ViewMut, Window};
use std::fs::File;
use std::io::{Read, Write};
use std::time::Instant;

fn read_plane(file: &mut File, data: &mut [f32]) {
    // SAFETY: this exclusive slice is initialized, f32 has no padding and all
    // bit patterns are valid. No float access overlaps the temporary byte view.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(data))
    };
    file.read_exact(bytes).unwrap();
}

fn write_plane(file: &mut File, data: &[f32]) {
    // SAFETY: f32 has no padding. The view borrows the same initialized range
    // read-only until write_all returns.
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
    };
    file.write_all(bytes).unwrap();
}

fn open(path: &str, count: usize) -> File {
    let source = File::open(path).unwrap();
    let expected = count.checked_mul(4).unwrap();
    assert_eq!(source.metadata().unwrap().len(), expected as u64);
    source
}

pub fn run(case: &str, n: usize, input: &str, output: &str, extra: &[String]) {
    assert!(cfg!(target_endian = "little") && n > 0 && input != output);
    let (height, width, shape, taps) = match extra {
        [] if case.starts_with("zline") => (n, n, [3, 1, 1], vec![0.25, 0.5, 0.25]),
        [] => {
            let mut weights = vec![1. / 32.; 27];
            weights[13] = 6. / 32.;
            (n, n, [3; 3], weights)
        }
        [h, w, side, path] => {
            let k: usize = side.parse().unwrap();
            assert!(k % 2 == 1 && k <= 11);
            let mut weights = vec![0.; k.checked_pow(3).unwrap()];
            read_plane(&mut open(path, weights.len()), &mut weights);
            // The sweep supplies sampling-order weights for all tools.
            weights.reverse();
            (h.parse().unwrap(), w.parse().unwrap(), [k; 3], weights)
        }
        _ => panic!("Expected height, width, kernel side and weights"),
    };
    let radius = shape[0] / 2;
    let len = height.checked_mul(width).unwrap();
    let count = n.checked_mul(len).unwrap();
    let copy = case == "copy";
    let io = copy || case.contains("-io");
    let depth = if copy {
        1
    } else if io {
        shape[0]
    } else {
        n
    };
    let mut planes = vec![vec![0f32; len]; depth];
    let mut dst = vec![
        0f32;
        if copy {
            0
        } else if io {
            len
        } else {
            count
        }
    ];
    let mut staging = if case.ends_with("-staged") {
        vec![0f32; shape[0] * len]
    } else {
        Vec::new()
    };
    if !io {
        let mut source = open(input, count);
        for plane in &mut planes {
            read_plane(&mut source, plane);
        }
    }

    for _ in 0..10 {
        let start = Instant::now();
        let mut source = io.then(|| open(input, count));
        let mut target = io.then(|| File::create(output).unwrap());
        let mut next = 0;
        for z in 0..n {
            if copy {
                read_plane(source.as_mut().unwrap(), &mut planes[0]);
                write_plane(target.as_mut().unwrap(), &planes[0]);
                continue;
            }
            let range = z.saturating_sub(radius)..(z + radius + 1).min(n);
            if let Some(file) = &mut source {
                while next < range.end {
                    read_plane(file, &mut planes[next % depth]);
                    next += 1;
                }
            }

            let mut views = [&[][..]; 11];
            let window = &mut views[..range.len()];
            for (p, i) in window.iter_mut().zip(range) {
                *p = &planes[i % depth];
            }
            if !staging.is_empty() {
                for (p, tmp) in window.iter_mut().zip(staging.chunks_exact_mut(len)) {
                    tmp.copy_from_slice(p);
                    *p = tmp;
                }
            }
            let offset = if io { 0 } else { z * len };
            let out = &mut dst[offset..offset + len];
            if case == "convolve-window" {
                let plane = [1, height as u64, width as u64];
                let domain = Shape::new([n as u64, height as u64, width as u64]).unwrap();
                let first = z.saturating_sub(radius);
                let view = |i: usize| {
                    View::new(window[i], Shape::new(plane).unwrap())
                        .unwrap()
                        .at([(first + i) as u64, 0, 0])
                        .unwrap()
                };
                let mut table = [view(0); 11];
                for (i, p) in table[..window.len()].iter_mut().enumerate().skip(1) {
                    *p = view(i);
                }
                let src = Window::slabs(domain, 0, &table[..window.len()]).unwrap();
                let weights =
                    View::new(&taps, Shape::new(shape.map(|s| s as u64)).unwrap()).unwrap();
                let dst = ViewMut::new(out, Shape::new(plane).unwrap())
                    .unwrap()
                    .at([z as u64, 0, 0])
                    .unwrap();
                convolve_windowed_into(src, weights, dst).unwrap();
            } else {
                convolve_plane_into(
                    PlaneWindow::new(
                        Shape::new([n as u64, height as u64, width as u64]).unwrap(),
                        z.saturating_sub(radius),
                        window,
                    )
                    .unwrap(),
                    z,
                    View::new(&taps, Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap(),
                    out,
                )
                .unwrap();
            }
            if let Some(file) = &mut target {
                write_plane(file, out);
            }
        }
        if let Some(mut file) = target {
            file.flush().unwrap();
        }
        drop(source);
        std::hint::black_box(&dst);
        println!("ms {}", start.elapsed().as_secs_f64() * 1000.);
    }
    if !io {
        write_plane(&mut File::create(output).unwrap(), &dst);
    }
}
