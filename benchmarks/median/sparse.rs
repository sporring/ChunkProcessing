//! Experimental ordered sparse counts. Only the central plane with zero exterior.
use super::{measure, Boundary, MedianSample};
use chunkprocessing::median::MedianOutput;

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Trial<T, const PIVOT: bool>(T);

type Kernel<T, U> = fn(&[&[T]], usize, Boundary<T>, &mut [U], &mut [T]);

impl<T: Copy + Default + Ord, const P: bool> MedianSample for Trial<T, P> {
    fn select_middle(v: &mut [Self]) -> Self {
        *v.select_nth_unstable(v.len() / 2).1
    }
    fn plane_kernel<U: MedianOutput<Self>>(r: usize) -> Option<(usize, Kernel<Self, U>)> {
        Some(((1 + usize::from(P)) * (2 * r + 1).pow(3), apply))
    }
}

// Sorted distinct keys. Remove before inserting to stay within K³ slots.
struct Counts<'a, T> {
    keys: &'a mut [T],
    counts: [u16; 343],
    len: usize,
}
impl<T: Ord + Copy> Counts<'_, T> {
    #[inline]
    fn change(&mut self, value: T, add: bool) {
        let n = self.len;
        let i = self.keys[..n].partition_point(|&v| v < value);
        if i < n && self.keys[i] == value {
            if add {
                self.counts[i] += 1;
            } else {
                self.counts[i] -= 1;
                if self.counts[i] == 0 {
                    self.keys.copy_within(i + 1..n, i);
                    self.counts.copy_within(i + 1..n, i);
                    self.len -= 1;
                }
            }
        } else {
            assert!(add);
            self.keys.copy_within(i..n, i + 1);
            self.counts.copy_within(i..n, i + 1);
            self.keys[i] = value;
            self.counts[i] = 1;
            self.len += 1;
        }
    }

    fn rank(&self, mut k: u16) -> T {
        for i in 0..self.len {
            if k < self.counts[i] {
                return self.keys[i];
            }
            k -= self.counts[i];
        }
        unreachable!()
    }
}

// Keep spatial slots intact. Only partition the side containing the new rank.
fn rank<T: Ord + Copy>(ring: &[T], pivot: T, work: &mut [T]) -> T {
    let k = ring.len() / 2;
    let (mut less, mut greater) = (0, 0);
    for &v in ring {
        less += usize::from(v < pivot);
        greater += usize::from(v > pivot);
    }
    if less <= k && greater <= k {
        return pivot;
    }
    let lower = less > k;
    let mut n = 0;
    for &v in ring {
        work[n] = v;
        n += usize::from(if lower { v < pivot } else { v > pivot });
    }
    let index = if lower { k } else { greater - k - 1 };
    *work[..n].select_nth_unstable(index).1
}

fn apply<T: Ord + Copy + Default, const P: bool, U: MedianOutput<Trial<T, P>>>(
    planes: &[&[Trial<T, P>]],
    w: usize,
    b: Boundary<Trial<T, P>>,
    out: &mut [U],
    work: &mut [Trial<T, P>],
) {
    assert!(b == Boundary::default());
    let k = planes.len();
    let r = k / 2;
    let f = k * k;
    let n = k * f;
    let (keys, ring) = work.split_at_mut(n);
    let mut hist = Counts {
        keys,
        counts: [0; 343],
        len: 0,
    };
    for (y, dst) in out.chunks_exact_mut(w).enumerate() {
        let mut rows = [&[][..]; 49];
        for (i, row) in rows[..f].iter_mut().enumerate() {
            let j = (y + i % k).wrapping_sub(r);
            let p = planes[i / k];
            if j < p.len() / w {
                *row = &p[j * w..][..w];
            }
        }
        hist.len = 0;
        let mut previous = Trial::<T, P>::default();
        for (x, d) in dst.iter_mut().enumerate() {
            for col in (if x == 0 { 0 } else { x + k - 1 })..x + k {
                let i = col.wrapping_sub(r);
                for (j, &row) in rows[..f].iter().enumerate() {
                    let v = row.get(i).copied().unwrap_or_default();
                    if P {
                        ring[(col % k) * f + j] = v;
                    } else {
                        if x > 0 {
                            let old = row.get(i.wrapping_sub(k)).copied().unwrap_or_default();
                            if old == v {
                                continue;
                            }
                            hist.change(old, false);
                        }
                        hist.change(v, true);
                    }
                }
            }
            previous = if P {
                rank(ring, previous, hist.keys)
            } else {
                hist.rank((n / 2) as u16)
            };
            *d = U::store(previous);
        }
    }
}

pub(super) fn run(case: &str, pattern: &str, w: usize) {
    let mut seed = 20261222u64;
    let data: Vec<Vec<u64>> = (0..7)
        .map(|z| {
            (0..w * w)
                .map(|i| {
                    seed ^= seed >> 12;
                    seed ^= seed << 25;
                    seed ^= seed >> 27;
                    let v = seed.wrapping_mul(0x2545f4914f6cdd1d);
                    match pattern {
                        "uniform" => v,
                        "ramp" => ((3 * (i % w) + 5 * (i / w) + 11 * z) % 256) as u64,
                        "repeated" => {
                            [0, 1, u64::MAX / 3, 1 << 63 | 1 << 31, u64::MAX][(v % 5) as usize]
                        }
                        _ => panic!("Use a synthetic pattern for wide integers"),
                    }
                })
                .collect()
        })
        .collect();
    if case.ends_with("u32") {
        run_typed(
            case,
            &data
                .iter()
                .map(|p| p.iter().map(|&v| v as u32).collect())
                .collect::<Vec<_>>(),
            w,
        );
    } else {
        run_typed(case, &data, w);
    }
}

fn run_typed<T: MedianSample + Ord + Into<u64>>(case: &str, input: &[Vec<T>], w: usize) {
    fn trial<T: MedianSample + Ord + Into<u64>, const P: bool>(
        case: &str,
        input: &[Vec<T>],
        w: usize,
    ) {
        let pixels: Vec<_> = input
            .iter()
            .map(|p| p.iter().copied().map(Trial::<T, P>).collect())
            .collect();
        for r in 1..=3 {
            measure(case, &pixels, w, r, Boundary::default(), 3, |v| v.0.into());
        }
    }
    if case.starts_with("sparse-") {
        trial::<T, false>(case, input, w);
    } else if case.starts_with("pivot-") {
        trial::<T, true>(case, input, w);
    } else {
        for r in 1..=3 {
            measure(case, input, w, r, Boundary::default(), 3, Into::into);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check<const P: bool>() {
        let w = 9;
        for r in 1..=3 {
            let k = 2 * r + 1;
            for distinct in [false, true] {
                let input: Vec<_> = (0..k)
                    .map(|z| {
                        (0..w * w)
                            .map(|i| {
                                let v = (i + z * w * w) as u64;
                                Trial::<_, P>(if distinct {
                                    v.wrapping_mul(0x9e3779b97f4a7c15)
                                } else {
                                    [0, 1, 1 << 63, u64::MAX, u64::MAX - 1][v as usize % 5]
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let planes: Vec<_> = input.iter().map(Vec::as_slice).collect();
                let mut out = vec![Trial::<_, P>(0u64); w * w];
                apply(
                    &planes,
                    w,
                    Boundary::default(),
                    &mut out,
                    &mut vec![Trial::<_, P>(0); (1 + usize::from(P)) * k * k * k],
                );
                for (i, pixel) in out.iter().enumerate() {
                    let mut votes = Vec::new();
                    for plane in &planes {
                        for dy in 0..k {
                            for dx in 0..k {
                                let x = (i % w + dx).wrapping_sub(r);
                                let y = (i / w + dy).wrapping_sub(r);
                                votes.push(if x < w && y < w {
                                    plane[y * w + x].0
                                } else {
                                    0
                                });
                            }
                        }
                    }
                    votes.sort_unstable();
                    assert_eq!(pixel.0, votes[votes.len() / 2]);
                }
            }
        }
    }

    #[test]
    fn exact_rank() {
        check::<false>();
        check::<true>();
    }
}
