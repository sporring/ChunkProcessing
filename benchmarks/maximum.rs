//! Resident borrowed XY planes. The benchmark host partitions output Z.
use chunkprocessing::{maximum_windowed_into, Shape, View, ViewMut, Window};
use std::time::Instant;

fn run([d, h, w]: [usize; 3]) {
    let area = h * w;
    let domain = Shape::new([d as u64, h as u64, w as u64]).unwrap();
    let mut state = 1234567u32;
    let planes: Vec<Vec<u16>> = (0..d)
        .map(|_| {
            (0..area)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 16) as u16
                })
                .collect()
        })
        .collect();
    let views: Vec<_> = planes
        .iter()
        .enumerate()
        .map(|(z, p)| {
            View::new(p, Shape::new([1, h as u64, w as u64]).unwrap())
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let mut output = vec![0; area * d];
    // Independent clipped cube oracle, outside timing.
    let mut expected = vec![0; area * d];
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let mut value = 0;
                for p in &planes[z.saturating_sub(1)..d.min(z + 2)] {
                    for j in y.saturating_sub(1)..h.min(y + 2) {
                        let line = &p[j * w..(j + 1) * w];
                        for &v in &line[x.saturating_sub(1)..w.min(x + 2)] {
                            value = value.max(v);
                        }
                    }
                }
                expected[z * area + y * w + x] = value;
            }
        }
    }

    let filter = |first: usize, out: &mut [u16]| {
        let count = out.len() / area;
        let inputs = &views[first.saturating_sub(1)..d.min(first + count + 1)];
        let window = Window::slabs(domain, 0, inputs).unwrap();
        let dst = ViewMut::new(out, Shape::new([count as u64, h as u64, w as u64]).unwrap())
            .unwrap()
            .at([first as u64, 0, 0])
            .unwrap();
        maximum_windowed_into(window, [true; 3], dst).unwrap();
    };
    for workers in [1, 2, 3, 4, 6, 8] {
        let mut times = [0.; 10];
        for ms in &mut times {
            let start = Instant::now();
            if workers == 1 {
                filter(0, &mut output);
            } else {
                let block = d.div_ceil(workers);
                std::thread::scope(|s| {
                    for (i, dst) in output.chunks_mut(block * area).enumerate() {
                        s.spawn(move || filter(i * block, dst));
                    }
                });
            }
            std::hint::black_box(&output);
            *ms = start.elapsed().as_secs_f64() * 1000.;
        }
        assert!(output == expected);
        print!("{d},{h},{w},{workers}");
        for elapsed in times {
            print!(",{elapsed:.6}");
        }
        println!();
    }
}

fn main() {
    println!("depth,height,width,workers,first_ms,warm1_ms,warm2_ms,run1_ms,run2_ms,run3_ms,run4_ms,run5_ms,run6_ms,run7_ms");
    run([24, 32, 64]);
    run([96, 256, 320]);
}
