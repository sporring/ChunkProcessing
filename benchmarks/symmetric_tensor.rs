//! Compile against a916f28 and this checkout using SYMMETRIC_TENSOR.md at 2bb1331.
use chunkprocessing::{keypoints, linear_algebra, structure_tensor, SymmetricMatrix3};
use std::{hint::black_box, time::Instant};

fn measure<const N: usize>(
    name: &str,
    n: usize,
    calls: usize,
    previous: impl Fn([&mut [f32]; N]),
    named: impl Fn([&mut [f32]; N]),
) {
    let output = || std::array::from_fn::<_, N, _>(|_| vec![f32::NAN; n]);
    let mut reference = output();
    let mut dst = output();
    previous(reference.each_mut().map(Vec::as_mut_slice));
    for round in 0..=12 {
        for step in 0..2 {
            let new = (round + step) % 2 == 1;
            for plane in &mut dst {
                plane.fill(f32::NAN);
            }
            let start = Instant::now();
            for _ in 0..calls {
                let out = black_box(dst.each_mut().map(Vec::as_mut_slice));
                if new {
                    named(out);
                } else {
                    previous(out);
                }
                black_box(&dst);
            }
            let ns = start.elapsed().as_nanos();
            for (p, q) in dst.iter().zip(&reference) {
                assert!(p
                    .iter()
                    .zip(q)
                    .all(|(&x, &y)| x.is_finite() && x.to_bits() == y.to_bits()));
            }
            let route = if new { "named" } else { "array" };
            println!("{name},{n},{round},{step},{route},{calls},{ns}");
        }
    }
}

fn main() {
    println!("operation,samples,round,position,route,calls,batch_ns");
    assert_eq!(
        size_of::<SymmetricMatrix3<&[f32]>>(),
        size_of::<[&[f32]; 6]>()
    );
    for n in [4096, 65536, 262144] {
        let input: [Vec<f32>; 6] = std::array::from_fn(|j| {
            (0..n)
                .map(|i| {
                    let x = ((i * (31 + j * 2) + 71 * j + i / 29) % 257) as f32;
                    (x - 128.) / 256. + if matches!(j, 0 | 3 | 5) { 2. } else { 0. }
                })
                .collect()
        });
        let a = input.each_ref().map(Vec::as_slice);
        let gradients = [a[0], a[1], a[2]];
        let batch = 524288 / n;
        measure(
            "outer",
            n,
            batch,
            |out| baseline::components::outer_product3_into(gradients, out).unwrap(),
            |out| {
                linear_algebra::outer_product3_into(
                    gradients,
                    SymmetricMatrix3::from_upper_triangle(out),
                )
                .unwrap()
            },
        );
        measure(
            "harris",
            n,
            batch,
            |[dst]| {
                baseline::keypoints::tensor_response3_into(
                    a,
                    baseline::keypoints::TensorResponse::Harris(0.005),
                    dst,
                )
                .unwrap()
            },
            |[dst]| {
                keypoints::tensor_response3_into(
                    SymmetricMatrix3::from_upper_triangle(a),
                    keypoints::TensorResponse::Harris(0.005),
                    dst,
                )
                .unwrap()
            },
        );
        measure(
            "blob",
            n,
            batch,
            |[dst]| {
                baseline::keypoints::hessian_response3_into(
                    a,
                    baseline::keypoints::HessianResponse::Blob,
                    1.5,
                    dst,
                )
                .unwrap()
            },
            |[dst]| {
                keypoints::hessian_response3_into(
                    SymmetricMatrix3::from_upper_triangle(a),
                    keypoints::HessianResponse::Blob,
                    1.5,
                    dst,
                )
                .unwrap()
            },
        );
        measure(
            "values",
            n,
            (32768 / n).max(1),
            |out| baseline::tensor::symmetric_eigenvalues3_into(a, out).unwrap(),
            |out| {
                structure_tensor::symmetric_eigenvalues3_into(
                    SymmetricMatrix3::from_upper_triangle(a),
                    out,
                )
                .unwrap()
            },
        );
        measure(
            "direction",
            n,
            (32768 / n).max(1),
            |out| baseline::tensor::symmetric_eigenvector3_into(a, 1, out).unwrap(),
            |out| {
                structure_tensor::symmetric_eigenvector3_into(
                    SymmetricMatrix3::from_upper_triangle(a),
                    1,
                    out,
                )
                .unwrap()
            },
        );
        measure(
            "system",
            n,
            (32768 / n).max(1),
            |out| baseline::tensor::symmetric_eigensystem3_into(a, out).unwrap(),
            |out| {
                structure_tensor::symmetric_eigensystem3_into(
                    SymmetricMatrix3::from_upper_triangle(a),
                    out,
                )
                .unwrap()
            },
        );
    }
}
