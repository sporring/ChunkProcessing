//! Row analogues of layout.rs and release/sweep.rs. No image padding.
use super::*;
use chunkprocessing::{convolve_windowed_into, maximum_windowed_into, Window};

fn shape(h: usize, w: usize) -> Shape<3> {
    Shape::new([h as u64, 1, w as u64]).unwrap()
}
fn origin(y: usize) -> [u64; 3] {
    [y as u64, 0, 0]
}
fn source<T>(row: &[T], y: usize, w: usize) -> View<'_, T, 3> {
    View::new(row, shape(row.len() / w, w))
        .unwrap()
        .at(origin(y))
        .unwrap()
}
fn target<T>(data: &mut [T], y: usize, w: usize) -> ViewMut<'_, T, 3> {
    let s = shape(data.len() / w, w);
    ViewMut::new(data, s).unwrap().at(origin(y)).unwrap()
}
fn checksum(mut state: u64, values: &[f32]) -> u64 {
    for v in values {
        state = (state ^ u64::from(v.to_bits())).wrapping_mul(1099511628211);
    }
    state
}
fn oracle(y: usize, x: usize, h: usize, w: usize) -> f32 {
    let (a, b) = (y.saturating_sub(1), (y + 1).min(h - 1));
    let (c, d) = (x.saturating_sub(1), (x + 1).min(w - 1));
    ((a + b + c + d) * (b - a + 1) * (d - c + 1) / 2) as f32
}
pub fn sweep<const CAP: usize>(h: usize, route: &str, q: usize) {
    let w = 512;
    let domain = shape(h, w);
    let list = route != "dense";
    let packed = route == "packed";
    let live = (q + 2).min(h);
    let mut rows = vec![vec![0f32; w]; if list { live } else { 0 }];
    let mut buf = vec![0f32; if packed || !list { live * w } else { 0 }];
    let mut out = vec![0f32; q * w];
    assert!(live <= CAP);
    let capacity = rows.iter().map(Vec::capacity).sum::<usize>() + buf.capacity() + out.capacity();
    let kernel = View::new(&[1f32; 9], shape(3, 3)).unwrap();
    let fill = |row: &mut [f32], y: usize| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = (y + x) as f32;
        }
    };
    let mut hashes = [0u64; 5];
    for (visit, hash) in hashes.iter_mut().enumerate() {
        let mut copied = 0;
        let mut calls = 0;
        let mut copies = 0;
        let mut made = 0;
        let mut first = 0;
        let before = REQUESTS.load(Relaxed);
        let t = Instant::now();
        for y in (0..h).step_by(q) {
            let end = (y + q).min(h);
            let lo = y.saturating_sub(1);
            let hi = (end + 1).min(h);
            if list {
                rows.rotate_left(lo - first);
                first = lo;
                for i in made..hi {
                    fill(&mut rows[i - lo], i);
                }
            } else {
                for (i, row) in buf.chunks_exact_mut(w).enumerate() {
                    fill(row, i);
                }
            }
            made = hi;
            let block = &mut out[..(end - y) * w];
            if packed {
                let c = Instant::now();
                for (dst, src) in buf.chunks_exact_mut(w).zip(&rows[..hi - lo]) {
                    dst.copy_from_slice(src);
                }
                copies += c.elapsed().as_nanos();
                copied += (hi - lo) * w * 4;
            }
            // Keep row descriptors on the stack and expose only the clipped halo.
            let mut active;
            let c = Instant::now();
            let input = if !list {
                Window::whole(&buf, domain).unwrap()
            } else if packed {
                Window::singleton(domain, source(&buf[..(hi - lo) * w], lo, w)).unwrap()
            } else {
                active = [source(&rows[0], lo, w); CAP];
                for i in 1..hi - lo {
                    active[i] = source(&rows[i], lo + i, w);
                }
                Window::slabs(domain, 0, &active[..hi - lo]).unwrap()
            };
            convolve_windowed_into(input, kernel, target(block, y, w)).unwrap();
            calls += c.elapsed().as_nanos();

            *hash = checksum(*hash, block);
            if visit == 4 {
                for (i, v) in block.iter().enumerate() {
                    assert_eq!(v.to_bits(), oracle(y + i / w, i % w, h, w).to_bits());
                }
            }
        }
        let elapsed = t.elapsed().as_nanos();
        let alloc = REQUESTS.load(Relaxed) - before;
        assert_eq!(alloc, 0);
        println!("sweep,{h},{route},{q},{visit},{elapsed},{calls},{copies},{copied},{},{},{alloc},{hash}",(rows.len()*w+buf.len()+out.len())*4,capacity*4);
    }
    assert!(hashes.iter().all(|&v| v == hashes[4]));
}

fn layouts<T: Copy, U: Copy + Default + std::fmt::Debug>(
    w: usize,
    op: &str,
    r: usize,
    a: &[T],
    expected: &[U],
    bits: impl Fn(U) -> u32,
    mut run: impl FnMut(Window<T, 3>, ViewMut<U, 3>),
) {
    let domain = shape(w, w);
    let mut dst = vec![U::default(); w * w];
    let other = *expected
        .iter()
        .find(|&&x| bits(x) != bits(expected[0]))
        .unwrap();
    let rows: Vec<_> = a.chunks_exact(w).map(|p| p.to_vec()).collect();
    let table: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, row)| source(row, i, w))
        .collect();
    let mut buf = vec![a[0]; (2 * r + 1) * w];
    let mut names = vec!["dense", "singleton", "list", "borrowed", "packed"];
    let mut partitions = Vec::new();
    if matches!(w, 128 | 512) && r < 2 {
        for k in [1, 2, 4, 8, 16, 32] {
            partitions.push(
                a.chunks_exact(w * w / k)
                    .enumerate()
                    .map(|(i, x)| source(x, i * w / k, w))
                    .collect::<Vec<_>>(),
            );
        }
    }
    let dense = [View::new(a, domain).unwrap()];
    for control in [false, true] {
        let rounds = if control { 12 } else { 10 };
        if control {
            if partitions.is_empty() {
                break;
            }
            names = vec!["1", "2", "4", "8", "16", "32"];
        }
        let m = names.len();
        for visit in 0..=rounds {
            for j in 0..m {
                let route = if visit <= rounds / 2 {
                    (visit + j) % m
                } else {
                    (visit + m - 1 - j) % m
                };
                for (d, &e) in dst.iter_mut().zip(expected) {
                    *d = if bits(e) == bits(expected[0]) {
                        other
                    } else {
                        expected[0]
                    };
                }
                let before = REQUESTS.load(Relaxed);
                let t = Instant::now();
                if control || route < 3 {
                    let input = if control {
                        Window::slabs(domain, 0, &partitions[route]).unwrap()
                    } else if route == 0 {
                        Window::whole(a, domain).unwrap()
                    } else if route == 1 {
                        Window::slabs(domain, 0, &dense).unwrap()
                    } else {
                        Window::slabs(domain, 0, &table).unwrap()
                    };
                    run(input, ViewMut::new(&mut dst, domain).unwrap());
                } else {
                    for (y, out) in dst.chunks_exact_mut(w).enumerate() {
                        let lo = y.saturating_sub(r);
                        let hi = (y + r + 1).min(w);
                        let input = if route == 3 {
                            Window::slabs(domain, 0, &table[lo..hi]).unwrap()
                        } else {
                            for (slot, row) in buf.chunks_exact_mut(w).zip(&rows[lo..hi]) {
                                slot.copy_from_slice(row);
                            }
                            Window::singleton(domain, source(&buf[..(hi - lo) * w], lo, w)).unwrap()
                        };
                        run(input, target(out, y, w));
                    }
                }
                let ns = t.elapsed().as_nanos();
                let alloc = REQUESTS.load(Relaxed) - before;
                assert_eq!(alloc, 0);
                assert!(
                    dst.iter().zip(expected).all(|(&x, &y)| bits(x) == bits(y)),
                    "{op} {}",
                    names[route]
                );
                let copies = if !control && route == 4 {
                    (w * (2 * r + 1) - r * (r + 1)) * w * size_of::<T>()
                } else {
                    0
                };
                let kind = if control { "slabs" } else { "resident" };
                println!(
                    "{kind},{w},{op},{},{visit},{j},{ns},{alloc},{copies}",
                    names[route]
                );
            }
        }
    }
}
pub fn resident(w: usize) {
    let mut seed = 42u32;
    let a: Vec<_> = (0..w * w)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as u16
        })
        .collect();
    let f: Vec<_> = a.iter().map(|&x| x as f32 - 32768.).collect();
    let masks: Vec<_> = a.iter().map(|&x| u8::from(x >= 32768)).collect();
    let mut maxima = vec![0u16; w * w];
    let mut conv = vec![0f32; w * w];
    let mut med16 = vec![0u16; w * w];
    let mut med32 = vec![0f32; w * w];
    for i in 0..w * w {
        let (y, x) = (i / w, i % w);
        let mut sum = 0;
        for yy in y.saturating_sub(1)..=(y + 1).min(w - 1) {
            for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                maxima[i] = maxima[i].max(a[yy * w + xx]);
                sum += f[yy * w + xx] as i32 * ((yy as i32 - y as i32) * 3 + xx as i32 - x as i32);
            }
        }
        conv[i] = sum as f32 / 512.;
        if w < 512 {
            let mut u = [0u16; 25];
            let mut v = [0f32; 25];
            let mut k = 0;
            for yy in y.saturating_sub(2)..=(y + 2).min(w - 1) {
                for xx in x.saturating_sub(2)..=(x + 2).min(w - 1) {
                    u[k] = a[yy * w + xx];
                    v[k] = f[yy * w + xx];
                    k += 1;
                }
            }
            u.sort_unstable();
            v.sort_unstable_by(f32::total_cmp);
            med16[i] = u[12];
            med32[i] = v[12];
        }
    }
    layouts(w, "threshold", 0, &a, &masks, u32::from, |s, d| {
        s.compare_into(32768, Comparison::GreaterOrEqual, d)
            .unwrap()
    });
    layouts(w, "maximum", 1, &a, &maxima, u32::from, |s, d| {
        maximum_windowed_into(s, [true, false, true], d).unwrap()
    });
    let k: [f32; 9] = std::array::from_fn(|i| (4. - i as f32) / 512.);
    let filter = View::new(&k, shape(3, 3)).unwrap();
    layouts(w, "conv", 1, &f, &conv, f32::to_bits, |s, d| {
        convolve_windowed_into(s, filter, d).unwrap()
    });
    if w < 512 {
        let mut tmp = [0u16; 25];
        let mut work = [0f32; 25];
        layouts(w, "median16", 2, &a, &med16, u32::from, |s, d| {
            median::median_windowed_into(s, 2, &mut tmp, d).unwrap()
        });
        layouts(w, "median32", 2, &f, &med32, f32::to_bits, |s, d| {
            median::median_windowed_into(s, 2, &mut work, d).unwrap()
        });
    }
}

// For exact independent checks use half-grid resizing and a dyadic shear.
// Keep the shear inside the input by using only the left half of the grid.
pub fn traversal(w: usize) {
    use chunkprocessing::resampling::{self, Interpolation::Linear};
    let side = w as u64;
    let shape = Shape::new([side, side]).unwrap();
    let src: Vec<f32> = (0..w * w)
        .map(|i| ((i % w) * 3 + (i / w) * 5 + (i % w) * (i / w)) as f32)
        .collect();
    let dense = View::new(&src, shape).unwrap();
    let rows: Vec<_> = src.chunks_exact(w).map(|r| r.to_vec()).collect();
    let split = |count: usize, uneven: bool| {
        let mut first = 0;
        (0..count)
            .map(|i| {
                let end = (i + 1) * w / count + usize::from(uneven && i + 1 < count && i % 2 == 0);
                let section = View::new(
                    &src[first * w..end * w],
                    Shape::new([(end - first) as u64, side]).unwrap(),
                )
                .unwrap()
                .at([first as u64, 0])
                .unwrap();
                first = end;
                section
            })
            .collect::<Vec<_>>()
    };
    let tables = [
        split(1, false),
        split(2, false),
        split(8, false),
        split(32, false),
        split(8, true),
        rows.iter()
            .enumerate()
            .map(|(i, row)| {
                View::new(row, Shape::new([1, side]).unwrap())
                    .unwrap()
                    .at([i as u64, 0])
                    .unwrap()
            })
            .collect(),
    ];
    let names = ["1", "2", "8", "32", "uneven", "separate", "shear"];
    let mut dst = vec![0f32; (2 * w - 1).pow(2)];
    for visit in 0..=12 {
        for j in 0..names.len() {
            let k = (visit + j) % names.len();
            let shear = k == tables.len();
            let (h, b) = if shear {
                (w, w / 2)
            } else {
                (2 * w - 1, 2 * w - 1)
            };
            let target = Shape::new([h as u64, b as u64]).unwrap();
            let output = &mut dst[..h * b];
            output.fill(f32::NAN);
            let before = REQUESTS.load(Relaxed);
            let t = Instant::now();
            let view = ViewMut::new(output, target).unwrap();
            if shear {
                resampling::affine_plane_into(dense, [[1., 0.25, 0.], [0., 1., 0.]], Linear, view)
                    .unwrap();
            } else {
                resampling::resize_windowed_into(
                    Window::slabs(shape, 0, &tables[k]).unwrap(),
                    target,
                    Linear,
                    view,
                )
                .unwrap();
            }
            let dt = t.elapsed().as_nanos();
            assert_eq!(REQUESTS.load(Relaxed), before);
            for (i, &v) in output.iter().enumerate() {
                let (x, y) = ((i % b) as f32, (i / b) as f32);
                let (u, vv) = if shear {
                    (x + 0.25 * y, y)
                } else {
                    (x * 0.5, y * 0.5)
                };
                assert_eq!(v, 3. * u + 5. * vv + u * vv);
            }
            println!("traversal,{w},{},{visit},{j},{dt}", names[k]);
        }
    }
}
