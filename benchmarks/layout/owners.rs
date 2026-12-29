//! Single-threaded owner lookup trial. Compare releases with the same driver.
use chunkprocessing::{
    maximum_windowed_into, threshold_windowed_into, Comparison, Shape, View, ViewMut, Window,
};
use std::time::Instant;

fn run(w: usize) {
    let area = w * w;
    let dims = [32, w as u64, w as u64];
    let shape = Shape::new(dims).unwrap();
    let mut state = 42u32;
    let src: Vec<u16> = (0..area * 32)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) as u16
        })
        .collect();
    let pages: Vec<_> = src.chunks_exact(area).map(<[_]>::to_vec).collect();
    let mut mask = vec![0u8; src.len()];
    let mut out = vec![0u16; src.len()];
    let expected_mask: Vec<_> = src.iter().map(|&v| u8::from(v >= 32768)).collect();
    let mut expected = vec![0u16; src.len()];
    for (i, p) in expected.iter_mut().enumerate() {
        let (z, y, x) = (i / area, (i % area) / w, i % w);
        for k in z.saturating_sub(1)..=(z + 1).min(31) {
            for j in y.saturating_sub(1)..=(y + 1).min(w - 1) {
                for l in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    *p = (*p).max(src[k * area + j * w + l]);
                }
            }
        }
    }
    let plane_views: Vec<_> = pages
        .iter()
        .enumerate()
        .map(|(z, p)| {
            View::new(p, Shape::new([1, dims[1], dims[2]]).unwrap())
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let groups: Vec<Vec<_>> = [1, 2, 4, 8, 16, 32]
        .into_iter()
        .map(|count| {
            let depth = 32 / count;
            src.chunks_exact(area * depth)
                .enumerate()
                .map(|(i, part)| {
                    View::new(part, Shape::new([depth as u64, dims[1], dims[2]]).unwrap())
                        .unwrap()
                        .at([(i * depth) as u64, 0, 0])
                        .unwrap()
                })
                .collect()
        })
        .collect();
    let halves: Vec<_> = [0, w / 2]
        .into_iter()
        .map(|x| {
            View::strided(
                &src[x..],
                Shape::new([32, dims[1], dims[2] / 2]).unwrap(),
                [area, w, 1],
            )
            .unwrap()
            .at([0, 0, x as u64])
            .unwrap()
        })
        .collect();
    let names = [
        "dense", "1", "2", "4", "8", "16", "32", "separate", "clipped", "splitX", "packed",
    ];
    let mut packed = vec![0u16; 3 * area];
    for threshold in [true, false] {
        let op = if threshold { "threshold" } else { "max3" };
        let n = names.len();
        for r in 0..=n {
            for j in 0..n {
                let idx = (r + j) % n;
                let layout = names[idx];
                if threshold {
                    mask.fill(2)
                } else {
                    out.fill(0)
                }
                let start = Instant::now();
                let mut apply = |s: Window<'_, u16, 3>, z: usize, len: usize| {
                    let origin = [z as u64, 0, 0];
                    let size = Shape::new([len as u64, dims[1], dims[2]]).unwrap();
                    if threshold {
                        let dst = ViewMut::new(&mut mask[z * area..], size)
                            .unwrap()
                            .at(origin)
                            .unwrap();
                        threshold_windowed_into(s, 32768, Comparison::GreaterOrEqual, dst).unwrap();
                    } else {
                        let dst = ViewMut::new(&mut out[z * area..], size)
                            .unwrap()
                            .at(origin)
                            .unwrap();
                        maximum_windowed_into(s, [true; 3], dst).unwrap();
                    }
                };
                match layout {
                    "dense" => apply(Window::whole(&src, shape).unwrap(), 0, 32),
                    "separate" => apply(Window::slabs(shape, 0, &plane_views).unwrap(), 0, 32),
                    "splitX" => apply(Window::slabs(shape, 2, &halves).unwrap(), 0, 32),
                    "clipped" | "packed" => {
                        let radius = usize::from(!threshold);
                        for z in 0usize..32 {
                            let lo = z.saturating_sub(radius);
                            let hi = (z + radius + 1).min(32);
                            if layout == "packed" {
                                for (dst, p) in packed.chunks_exact_mut(area).zip(&pages[lo..hi]) {
                                    dst.copy_from_slice(p);
                                }
                                let v = View::new(
                                    &packed,
                                    Shape::new([(hi - lo) as u64, dims[1], dims[2]]).unwrap(),
                                )
                                .unwrap()
                                .at([lo as u64, 0, 0])
                                .unwrap();
                                apply(Window::singleton(shape, v).unwrap(), z, 1);
                            } else {
                                apply(Window::slabs(shape, 0, &plane_views[lo..hi]).unwrap(), z, 1);
                            }
                        }
                    }
                    _ => apply(Window::slabs(shape, 0, &groups[idx - 1]).unwrap(), 0, 32),
                }
                let ns = start.elapsed().as_nanos();
                if threshold {
                    assert_eq!(mask, expected_mask);
                } else {
                    assert_eq!(out, expected);
                }
                println!("{op},{w},{layout},{r},{ns}");
            }
        }
    }
}
fn main() {
    println!("op,width,layout,round,ns");
    for w in [128, 512] {
        run(w);
    }
}
