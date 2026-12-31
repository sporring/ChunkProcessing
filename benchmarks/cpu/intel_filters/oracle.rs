//! Scalar coordinate reference for sigma=1. Each complete pass rounds to f32.
fn sample(src: &[f32], i: usize, stride: usize, len: usize, step: isize, reflect: bool) -> f32 {
    let p = (i / stride % len) as isize;
    let q = p + step;
    let n = len as isize;
    let j = if (0..n).contains(&q) {
        q
    } else if reflect {
        let t = q.rem_euclid(2 * n);
        t.min(2 * n - 1 - t)
    } else {
        return 0.;
    };
    src[(i as isize + (j - p) * stride as isize) as usize]
}

pub fn expected(case: &str, shape: [usize; 3], src: &[f32], taps: &[f32]) -> Vec<f32> {
    if case.starts_with("axis") {
        let stride = match case.as_bytes()[4] {
            b'x' => 1,
            b'y' => shape[2],
            b'z' => shape[1] * shape[2],
            _ => unreachable!(),
        };
        let len = match case.as_bytes()[4] {
            b'x' => shape[2],
            b'y' => shape[1],
            _ => shape[0],
        };
        return (0..src.len())
            .map(|i| {
                taps.iter().rev().enumerate().fold(0f32, |sum, (j, &t)| {
                    let x = sample(
                        src,
                        i,
                        stride,
                        len,
                        j as isize - (taps.len() / 2) as isize,
                        false,
                    );
                    x.mul_add(t, sum)
                })
            })
            .collect();
    }
    let narrow = matches!(case, "compact" | "f32_xyz" | "f32_zyx");
    let xyz = matches!(case, "compact" | "f32_xyz" | "f64_xyz");
    let r: isize = if case == "compact" { 1 } else { 4 };
    let bell = |d: isize| (-0.5 * (d * d) as f64).exp();
    let mut weights: Vec<_> = (-r..=r).map(bell).collect();
    if narrow {
        let total: f32 = weights.iter().map(|&v| v as f32).sum();
        for v in &mut weights {
            *v = (*v as f32 / total) as f64;
        }
    } else {
        // Prescribed nine-point normalization: balanced reduction of eight, then tail.
        let pair = |i: usize| weights[i] + weights[i + 1];
        let norm = ((pair(0) + pair(2)) + (pair(4) + pair(6))) + weights[8];
        for v in &mut weights {
            *v /= norm;
        }
    }
    let mut a = src.to_vec();
    let mut b = vec![0.; a.len()];
    for axis in if xyz { [2, 1, 0] } else { [0, 1, 2] } {
        if shape[axis] == 1 {
            continue;
        }
        let stride = shape[axis + 1..].iter().product();
        let order = match (case, axis) {
            ("dx", 2) | ("dz", 0) => 1,
            ("dxx", 2) => 2,
            _ => 0,
        };
        for (i, pixel) in b.iter_mut().enumerate() {
            let at = |d| sample(&a, i, stride, shape[axis], d, case.ends_with("_reflect"));
            if narrow {
                *pixel = (-r..=r)
                    .zip(&weights)
                    .fold(0f32, |s, (d, &w)| at(d).mul_add(w as f32, s));
                continue;
            }
            let coefficient = |d: isize| {
                weights[(r - d) as usize]
                    * match order {
                        1 => d as f64,
                        2 => (d * d - 1) as f64,
                        _ => 1.,
                    }
            };
            let mut s = if order == 1 {
                0.
            } else {
                coefficient(0).mul_add(at(0) as f64, 0.)
            };
            for d in (1..=r).rev() {
                let left = at(-d) as f64;
                let right = at(d) as f64;
                s = coefficient(d).mul_add(
                    if order == 1 {
                        right - left
                    } else {
                        left + right
                    },
                    s,
                );
            }
            *pixel = s as f32;
        }
        std::mem::swap(&mut a, &mut b);
    }
    a
}
