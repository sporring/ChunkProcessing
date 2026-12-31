//! Additional pilot and independent six-face flood-fill oracle.
use chunkprocessing::Shape;
use chunkprocessing::{
    median::median_windowed_into,
    morphology::{connected_components_windowed_into, label_workspace_len},
    ViewMut, Window,
};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

fn flood(mask: &[u8], n: usize, out: &mut [u32]) {
    let mut queue = std::collections::VecDeque::new();
    let mut count = 0;
    for start in 0..mask.len() {
        if mask[start] == 0 || out[start] != 0 {
            continue;
        }
        count += 1;
        out[start] = count;
        queue.push_back(start);
        while let Some(p) = queue.pop_front() {
            for step in [1, n, n * n] {
                let v = (p / step) % n;
                for (j, ok) in [(p.wrapping_sub(step), v > 0), (p + step, v < n - 1)] {
                    if ok && mask[j] != 0 && out[j] == 0 {
                        out[j] = count;
                        queue.push_back(j);
                    }
                }
            }
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args[2].parse().unwrap();
    let dims = Shape::new([n as u64; 3]).unwrap();
    let rounds: usize = args[5].parse().unwrap();
    let mut output = BufWriter::new(File::create(&args[4]).unwrap());
    if args[1] == "median" {
        let mut file = BufReader::new(File::open(&args[3]).unwrap());
        let mut data = vec![0f32; n * n * n];
        for v in &mut data {
            let mut bytes = [0; 4];
            file.read_exact(&mut bytes).unwrap();
            *v = f32::from_le_bytes(bytes);
        }
        let mut dst = vec![0f32; data.len()];
        let mut scratch = [0f32; 125];
        for _ in 0..rounds {
            let t = Instant::now();
            median_windowed_into(
                Window::whole(&data, dims).unwrap(),
                2,
                &mut scratch,
                ViewMut::new(&mut dst, dims).unwrap(),
            )
            .unwrap();
            println!("ms {}", t.elapsed().as_secs_f64() * 1000.);
        }
        for v in dst {
            output.write_all(&v.to_le_bytes()).unwrap();
        }
    } else {
        let src = std::fs::read(&args[3]).unwrap();
        let mask = Window::whole(&src, dims).unwrap();
        let mut dst = vec![0u32; n * n * n];
        if args[1] == "flood" {
            flood(&src, n, &mut dst);
        } else {
            assert_eq!(args[1], "labels");
            let mut scratch = vec![0u32; label_workspace_len(mask.shape()).unwrap()];
            for _ in 0..rounds {
                let t = Instant::now();
                connected_components_windowed_into(
                    mask,
                    &mut scratch,
                    ViewMut::new(&mut dst, mask.shape()).unwrap(),
                )
                .unwrap();
                println!("ms {}", t.elapsed().as_secs_f64() * 1000.);
            }
        }
        for v in dst {
            output.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    output.flush().unwrap();
}
