//! Time the public scalar Jacobi solver without a per-voxel ABI transition.
use chunkprocessing::{structure_tensor::eigen3, SymmetricMatrix3};
use std::{fs, io::Write, time::Instant};

fn main() {
    let a: [Vec<f32>; 6] = std::array::from_fn(|k| {
        fs::read(format!("input{k}"))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&p| f32::from_ne_bytes(p))
            .collect()
    });
    for n in [4096, 65536, 262144, 1048576] {
        let mut out: [Vec<f32>; 12] = std::array::from_fn(|_| vec![0.; n]);
        let mut times = [0.; 10];
        for t in &mut times {
            let start = Instant::now();
            for i in 0..n {
                let (v, q) = eigen3(SymmetricMatrix3::from_upper_triangle(std::array::from_fn(
                    |k| a[k][i] as f64,
                )))
                .unwrap();
                for j in 0..3 {
                    out[j][i] = v[j] as f32;
                    for k in 0..3 {
                        out[3 + 3 * j + k][i] = q[j][k] as f32;
                    }
                }
            }
            std::hint::black_box(&out);
            *t = start.elapsed().as_secs_f64() * 1e6;
        }
        times[3..].sort_by(f64::total_cmp);
        let mut f = std::io::BufWriter::new(fs::File::create(format!("scalar{n}")).unwrap());
        for v in out.iter().flatten() {
            f.write_all(&v.to_ne_bytes()).unwrap();
        }
        println!(
            "system,{n},scalar,1,{:.5},{:.5},{:.5},{:.5},{:.3},NA,NA",
            times[0],
            times[1],
            times[2],
            times[6],
            n as f64 / times[6]
        );
    }
}
