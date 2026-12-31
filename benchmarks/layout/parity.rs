//! Emit a deterministic Float32 stream for byte comparison across builds.
use chunkprocessing::{resampling::*, *};
use std::io::{self, Write};
fn main() {
    let mut stream = io::BufWriter::new(io::stdout().lock());
    let mut seed = 42u32;
    for t in 0..28u64 {
        let dims = [1 + 7 * t % 13, 1 + 3 * t % 8, 1 + 17 * t % 139];
        let n = dims.into_iter().product::<u64>() as usize;
        let data: Vec<f32> = (0..n)
            .map(|_| {
                seed = 1664525u32.wrapping_mul(seed).wrapping_add(1013904223);
                ((seed as f64 / 4294967296. - 0.5) * 1e6) as f32
            })
            .collect();
        let mut report = |out: &[f32]| {
            for e in out {
                stream.write_all(&e.to_bits().to_le_bytes()).unwrap();
            }
        };
        let dense = Window::whole(&data, Shape::new(dims).unwrap()).unwrap();
        let axis = t as usize % 3;
        let step = [dims[1] * dims[2], dims[2], 1];
        let mut i = 0;
        let mut views = vec![];
        while i < dims[axis] {
            let mut ext = dims;
            ext[axis] = (dims[axis] - i).min(1 + i % 3);
            let mut base = [0; 3];
            base[axis] = i;
            views.push(
                View::strided(
                    &data[(i * step[axis]) as usize..],
                    Shape::new(ext).unwrap(),
                    step.map(|k| k as usize),
                )
                .unwrap()
                .at(base)
                .unwrap(),
            );
            i += ext[axis];
        }
        let slabs = Window::slabs(dense.shape(), axis, &views).unwrap();
        for src in [dense, slabs] {
            let out = [1 + t * 3 % 17, 1 + t % 11, 1 + t * 13 % 135];
            let domain = Shape::new(out).unwrap();
            let mut dst = vec![0.; domain.elements().unwrap()];
            for mode in [Interpolation::Nearest, Interpolation::Linear] {
                resize_windowed_into(src, domain, mode, ViewMut::new(&mut dst, domain).unwrap())
                    .unwrap();
                report(&dst);
            }
            affine_windowed_into(
                src,
                [
                    [0.8, 0.12, 0., 0.3],
                    [0.001, 0.6, 0.5, 0.],
                    [-0.012, 0.1, 0.2, 1.],
                ],
                -1.,
                ViewMut::new(&mut dst, Shape::new(out).unwrap()).unwrap(),
            )
            .unwrap();
            report(&dst);
            for (mode, edge) in [
                (GaussianNumerics::COMPACT_F32, Boundary::default()),
                (GaussianNumerics::FOUR_SIGMA_F64, Boundary::Reflect),
            ] {
                for mask in 0..8 {
                    let sig =
                        std::array::from_fn(|j| if mask & (1 << j) == 0 { 0. } else { 1.175 });
                    let plan = Gaussian::with_options(
                        sig,
                        Some([t as usize % 8, 2, t as usize % 6]),
                        mode,
                    )
                    .unwrap()
                    .boundary(edge);
                    let mut work = vec![0.; plan.required_workspace(src.shape()).unwrap()];
                    let mut dst = vec![0.; n];
                    plan.convolve_windowed(
                        src,
                        &mut work,
                        ViewMut::new(&mut dst, Shape::new(dims).unwrap()).unwrap(),
                    )
                    .unwrap();
                    report(&dst);
                }
            }
        }
    }
}
