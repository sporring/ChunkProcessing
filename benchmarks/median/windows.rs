//! Compare dense and independently owned Z planes. No external runtime.
use chunkprocessing::{
    filters::{median_into, median_scratch_len},
    ImageView, ImageViewMut, Shape, Window,
};
use std::time::Instant;

const D: usize = 16;
const H: usize = 64;
const W: usize = 96;

// Independent full-sort oracle. Keep all setup and checking outside the timer.
fn oracle(input: &[u16], r: usize) -> Vec<u16> {
    let mut cube = vec![0; (2 * r + 1).pow(3)];
    let mut result = Vec::with_capacity(input.len());
    for z in 0..D {
        for y in 0..H {
            for x in 0..W {
                cube.fill(0);
                let mut n = 0;
                for k in z.saturating_sub(r)..=(z + r).min(D - 1) {
                    for j in y.saturating_sub(r)..=(y + r).min(H - 1) {
                        for i in x.saturating_sub(r)..=(x + r).min(W - 1) {
                            cube[n] = input[(k * H + j) * W + i];
                            n += 1;
                        }
                    }
                }
                cube.sort_unstable();
                result.push(cube[cube.len() / 2]);
            }
        }
    }
    result
}

fn run(levels: &str, shift: u32) {
    let dims = [D as u64, H as u64, W as u64];
    let mut seed = 179u32;
    let input: Vec<_> = (0..D * H * W)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> shift) as u16
        })
        .collect();
    let planes: Vec<_> = input.chunks(W * H).map(<[_]>::to_vec).collect();
    let views: Vec<_> = planes
        .iter()
        .enumerate()
        .map(|(z, p)| {
            ImageView::new(p, [1, H as u64, W as u64])
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let layouts = [
        ("dense", Window::whole(&input, dims).unwrap()),
        (
            "slabs",
            Window::slabs(Shape::new(dims).unwrap(), 0, &views).unwrap(),
        ),
    ];
    let mut output = vec![0; input.len()];
    for r in 1..=3 {
        let expected = oracle(&input, r);
        let mut scratch = vec![0; median_scratch_len(r).unwrap()];
        for trial in 0..6 {
            for i in 0..2 {
                let (name, src) = layouts[(trial + i) % 2];
                for (d, v) in output.iter_mut().zip(&expected) {
                    *d = !v;
                }
                let dst = ImageViewMut::new(&mut output, dims).unwrap();
                let start = Instant::now();
                median_into(src, r, dst, &mut scratch).unwrap();
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert!(output == expected, "{levels} {r} {name}");
                println!("{levels},{D},{H},{W},{r},{name},{trial},{ms:.6}");
            }
        }
    }
}

fn main() {
    println!("levels,d,h,w,radius,layout,trial,ms");
    run("random", 16);
    run("eight", 29);
}
