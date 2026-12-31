#[path = "../intel_filters/oracle.rs"]
mod gaussian;
pub const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
// Orthogonal integer columns of norm three give known eigenvalues.
fn spectrum(i: usize) -> [f32; 3] {
    [
        (7 + i % 3) as f32,
        (3 + i / 3 % 3) as f32,
        (1 + i / 9 % 2) as f32,
    ]
}
pub fn matrix(n: usize) -> [Vec<f32>; 6] {
    let q = [[2., 2., 1.], [2., -1., -2.], [1., -2., 2.]];
    PAIRS.map(|(x, y)| {
        (0..n)
            .map(|i| {
                spectrum(i)
                    .iter()
                    .enumerate()
                    .map(|(j, v)| q[x][j] * q[y][j] * v)
                    .sum()
            })
            .collect()
    })
}
fn at([d, h, w]: [usize; 3], i: usize, [x, y, z]: [i32; 3]) -> Option<usize> {
    let x = (i % w).checked_add_signed(x as isize)?;
    let y = (i / w % h).checked_add_signed(y as isize)?;
    let z = (i / w / h).checked_add_signed(z as isize)?;
    (x < w && y < h && z < d).then(|| (z * h + y) * w + x)
}
pub fn fixed<T: Copy, U: Copy + Default>(
    s: [usize; 3],
    a: &[T],
    len: usize,
    add: impl Fn(U, T, usize) -> U,
    store: impl Fn(U) -> T,
) -> Vec<T> {
    (0..a.len())
        .map(|i| {
            let mut sum = U::default();
            for j in 0..len {
                let k = (len - 1 - j) as i32;
                if let Some(p) = at(
                    s,
                    i,
                    [
                        1 - k % 3,
                        1 - k / 3 % 3,
                        if len == 9 { 0 } else { 1 - k / 9 },
                    ],
                ) {
                    sum = add(sum, a[p], len - 1 - j);
                }
            }
            store(sum)
        })
        .collect()
}
pub fn expected(case: &str, s: [usize; 3], a: &[f32]) -> Vec<f32> {
    let rank = if s[0] == 1 { 2 } else { 3 };
    let mut out = vec![];
    for (component, (x, y)) in PAIRS.into_iter().filter(|&(_, y)| y < rank).enumerate() {
        if component
            >= match case {
                "eigen" => 3,
                "tensor" | "smooth" | "hessian" => 6,
                _ => 1,
            }
        {
            break;
        }
        let field: Vec<_> = (0..a.len())
            .map(|i| {
                let get = |v| at(s, i, v).map_or(0., |p| a[p]);
                let shift = |axis: usize, delta| {
                    let mut v = [0; 3];
                    v[axis] = delta;
                    v
                };
                let grad = |axis| (get(shift(axis, 1)) - get(shift(axis, -1))) * 0.5;
                let [u, v, w] = spectrum(i).map(|x| 9. * x);
                let t = u + v + w;
                let det = u * v * w;
                match case {
                    "harris" => (-((0.005 * t) * t)).mul_add(t, det),
                    "forstner" => det / t,
                    "blob" => det,
                    "tube" => (v as f64 * w as f64 / (u as f64 + 1e-12)) as f32,
                    "eigen" => [u, v, w][component],
                    "partial" => grad(1),
                    "smooth" | "tensor" => grad(x) * grad(y),
                    "hessian" if x == y => get(shift(x, 1)) + get(shift(x, -1)) - 2. * a[i],
                    "hessian" => {
                        let f = |j, k| {
                            let mut b = shift(x, j);
                            b[y] = k;
                            get(b)
                        };
                        (f(1, 1) + f(-1, -1) - f(1, -1) - f(-1, 1)) * 0.25
                    }
                    "sobel" => {
                        let mut g = [0f32; 3];
                        for k in 0..if rank == 2 { 9 } else { 27 } {
                            let v = [
                                k % 3 - 1,
                                k / 3 % 3 - 1,
                                if rank == 2 { 0 } else { k / 9 - 1 },
                            ];
                            for j in 0..rank {
                                let mut val = get(v) * v[j] as f32;
                                for l in 0..rank {
                                    if l != j {
                                        val *= if v[l] == 0 { 0.5 } else { 0.25 }
                                    }
                                }
                                g[j] += val
                            }
                        }
                        g.iter().map(|x| x * x).sum::<f32>().sqrt()
                    }
                    "affine" => {
                        let mut sum = 0.;
                        for k in 0..(1 << rank) {
                            let v = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
                            let Some(p) = at(s, i, v) else { return 0. };
                            sum += a[p]
                                * [0.75, 0.25][v[0] as usize]
                                * 0.5
                                * if rank == 2 {
                                    1.
                                } else {
                                    [0.25, 0.75][v[2] as usize]
                                };
                        }
                        sum
                    }
                    _ => unreachable!(),
                }
            })
            .collect();
        if case == "smooth" {
            out.extend(gaussian::expected("compact", s, &field, &[]))
        } else {
            out.extend(field)
        }
    }
    out
}
