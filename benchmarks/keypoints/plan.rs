//! Compare the existing zero-exterior StructureTensor against the full captured
//! .NET stream. Every real input plane is a separate allocation.
use chunkprocessing::{
    keypoints::{strict_maxima_plane_into, tensor_response3_into, TensorResponse},
    structure_tensor::StructureTensor,
    Region, Shape, SymmetricMatrix3, View, ViewMut, Window,
};
use std::time::Instant;

const N: usize = 64 * 64;
const DEPTH: usize = 16;
const PAD: usize = 16;
const OUTPUT: usize = DEPTH + 2;

fn main() {
    let path = std::env::args_os()
        .nth(1)
        .expect("Pass the .NET reference output path");
    let bytes = std::fs::read(path).unwrap();
    let source: Vec<Vec<f32>> = (0..DEPTH)
        .map(|z| {
            (0..N)
                .map(|i| ((z * 71 + i * 29 + z * i * 5 + (i / 64) * 53) % 251) as f32)
                .collect()
        })
        .collect();
    let zero = vec![0.; N];
    let depth = DEPTH + 2 * PAD;
    let domain = Shape::new([depth as u64, 64, 64]).unwrap();
    let views: Vec<_> = (0..depth)
        .map(|z| {
            let p = source.get(z.wrapping_sub(PAD)).unwrap_or(&zero);
            View::new(p, Shape::new([1, 64, 64]).unwrap())
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let origin = [(PAD - 1) as u64, 0, 0];
    let shape = Shape::new([OUTPUT as u64, 64, 64]).unwrap();
    let plan = StructureTensor::new(Some((3., 9)), Some((1.5, 5))).unwrap();
    let len = plan
        .workspace_len(domain, Region::new(origin, shape).unwrap())
        .unwrap();
    let mut work = vec![0.; len];
    let mut fields: [Vec<f32>; 6] = std::array::from_fn(|_| vec![0.; N * OUTPUT]);
    let mut scores = vec![0.; N * OUTPUT];
    let mut indices = vec![0; 62 * 62];
    let mut run = |verify: bool| {
        let input = Window::slabs(domain, 0, &views).unwrap();
        let dst = fields
            .each_mut()
            .map(|p| ViewMut::new(p, shape).unwrap().at(origin).unwrap());
        plan.apply_windowed(input, &mut work, SymmetricMatrix3::from_upper_triangle(dst))
            .unwrap();
        tensor_response3_into(
            SymmetricMatrix3::from_upper_triangle(fields.each_ref().map(Vec::as_slice)),
            TensorResponse::Harris(0.005),
            &mut scores,
        )
        .unwrap();
        let plane = |z: usize| &scores[z * N..(z + 1) * N];
        let mut count = 0;
        let mut expected = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        if verify {
            for z in 0..OUTPUT {
                for (k, v) in fields.iter().chain([&scores]).enumerate() {
                    for (i, x) in v[z * N..(z + 1) * N].iter().enumerate() {
                        let reference = expected.next().unwrap();
                        assert_eq!(
                            x.to_bits(),
                            reference,
                            "z={z} field={k} i={i}, {x} vs {}",
                            f32::from_bits(reference)
                        );
                    }
                }
            }
        }
        for z in 0..DEPTH {
            let n = strict_maxima_plane_into(
                [plane(z), plane(z + 1), plane(z + 2)],
                Shape::new([64, 64]).unwrap(),
                0.1,
                &mut indices,
            )
            .unwrap();
            count += n;
            if verify {
                for &i in &indices[..n] {
                    assert_eq!(expected.next(), Some(z as u32));
                    assert_eq!(expected.next(), Some(i as u32));
                }
            }
        }
        if verify {
            assert_eq!(expected.next(), None);
        }
        count
    };
    let start = Instant::now();
    let count = run(false);
    let warmup = start.elapsed();
    assert_eq!(run(true), count);
    let mut samples = [0.; 11];
    for ms in &mut samples {
        let start = Instant::now();
        assert_eq!(run(false), count);
        *ms = start.elapsed().as_secs_f64() * 1000.;
    }
    samples.sort_by(f64::total_cmp);
    assert_eq!(run(true), count);
    println!("StructureTensor Harris zero XY warm={warmup:.3?} median={:.3} ms count={count} scratch={} tensor+score={} indices={}",samples[5],4*len,4*7*N*OUTPUT,4*indices.len());
}
