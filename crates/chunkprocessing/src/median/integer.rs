//! Exact odd integer ranks on clipped, independently borrowed planes.
use super::{Boundary, MedianOutput, MedianSample, Plane, PlaneKernel};

// CPU tuning: include both halos in the 16 KiB rental.
const COLUMNS: usize = 64;
const BINS: usize = 65536;

impl MedianSample for u8 {
    fn select_middle(v: &mut [Self]) -> Self {
        *v.select_nth_unstable(v.len() / 2).1
    }
    fn plane_kernel<U: MedianOutput<Self>>(r: usize) -> Option<(usize, PlaneKernel<Self, U>)> {
        match r {
            1 => Some((27, network::<_, _, 16>)),
            2 | 3 => Some((COLUMNS * 256, columns)),
            _ => None,
        }
    }
}

impl MedianSample for u16 {
    fn select_middle(v: &mut [Self]) -> Self {
        *v.select_nth_unstable(v.len() / 2).1
    }
    fn plane_kernel<U: MedianOutput<Self>>(r: usize) -> Option<(usize, PlaneKernel<Self, U>)> {
        match r {
            1 => Some((27, network::<_, _, 8>)),
            2 => Some((BINS / 2, faces::<_, true>)),
            3 => Some((BINS, faces::<_, false>)),
            _ => None,
        }
    }
}

// Five cubed is only 125 votes. Two byte counters can share a word
// without carry on insertion or borrow on removal. This stays safe Rust
// and is independent of host byte order. Seven cubed needs whole words.
#[inline(always)]
fn update<const PACKED: bool>(bins: &mut [u16], i: usize, add: bool) {
    let (index, delta) = if PACKED {
        (i >> 1, 1u16 << ((i & 1) * 8))
    } else {
        (i, 1)
    };
    if add {
        bins[index] += delta
    } else {
        bins[index] -= delta
    }
}

// CPU tuning: sum 16 bins at a time, then scan just the winning group.
// Even the sum of all packed low and high bytes fits in one byte.
#[inline(always)]
fn locate<const PACKED: bool>(mut bins: &[u16], rank: &mut u16) -> usize {
    let words = if PACKED { 8 } else { 16 };
    let mut base = 0;
    while bins.len() > words {
        let block = &bins[..words];
        let sum = block.iter().sum::<u16>();
        let total = if PACKED {
            (sum & 255) + (sum >> 8)
        } else {
            sum
        };
        if total > *rank {
            break;
        }
        *rank -= total;
        bins = &bins[words..];
        base += 16;
    }
    let block = &bins[..words];
    for i in 0..16 {
        let count = if PACKED {
            (block[i >> 1] >> ((i & 1) * 8)) & 255
        } else {
            block[i]
        };
        if *rank < count {
            return base + i;
        }
        *rank -= count;
    }
    unreachable!("rank outside histogram")
}

// Slide the two YZ faces along X. Clearing the last cube resets the
// hierarchy for the next row without a full histogram fill per row.
fn faces<U: MedianOutput<u16>, const PACKED: bool>(
    src: &[&[u16]],
    w: usize,
    b: Boundary<u16>,
    out: &mut [U],
    bins: &mut [u16],
) {
    let k = src.len();
    let p = Plane {
        src,
        w,
        h: out.len() / w,
        r: k / 2,
        b,
    };
    let r = p.r as isize;
    let group_words = if PACKED { 128 } else { 256 };
    bins.fill(0);
    let mut hi = [0u16; 256];
    let lo = bins;
    for (y, dst) in out.chunks_exact_mut(p.w).enumerate() {
        // A missing YZ row contributes K fill votes throughout the sweep.
        // Leave those votes in the histogram and slide only real rows.
        let mut rows = [&[][..]; 49];
        let mut used = 0;
        for i in 0..k * k {
            let row = p.row(i / k, y as isize + (i % k) as isize - r);
            if !row.is_empty() {
                rows[used] = row;
                used += 1;
            }
        }
        let rows = &rows[..used];
        let votes = ((k * k - used) * k) as u16;
        let fill = usize::from(b.fill());
        let index = if PACKED { fill / 2 } else { fill };
        let delta = if PACKED {
            votes << ((fill & 1) * 8)
        } else {
            votes
        };
        if used * 2 < k * k {
            // Missing YZ rows alone provide a strict majority of fill votes.
            dst.fill_with(|| U::store(b.fill()));
            continue;
        }
        hi[fill / 256] += votes;
        lo[index] += delta;
        for row in rows {
            for x in -r..=r {
                let v = usize::from(p.sample(row, x));
                hi[v / 256] += 1;
                update::<PACKED>(lo, v, true);
            }
        }
        for (x, d) in dst.iter_mut().enumerate() {
            if x > 0 {
                let mut slide = |a: usize, b: usize| {
                    update::<PACKED>(lo, a, false);
                    update::<PACKED>(lo, b, true);
                    if a / 256 != b / 256 {
                        hi[a / 256] -= 1;
                        hi[b / 256] += 1;
                    }
                };
                // CPU tuning: decide once per face, outside the row loop.
                let left = p.coord(x as isize - r - 1, p.w);
                let right = p.coord(x as isize + r, p.w);
                if let (Some(a), Some(b)) = (left, right) {
                    let (pairs, rest) = rows.as_chunks::<2>();
                    for &[i, j] in pairs {
                        slide(i[a] as usize, i[b] as usize);
                        slide(j[a] as usize, j[b] as usize);
                    }
                    for row in rest {
                        slide(row[a] as usize, row[b] as usize);
                    }
                } else {
                    for row in rows {
                        slide(
                            left.map_or(fill, |i| usize::from(row[i])),
                            right.map_or(fill, |i| usize::from(row[i])),
                        );
                    }
                }
            }
            let mut rank = (k * k * k / 2) as u16;
            let high = locate::<false>(&hi, &mut rank);
            let start = high * group_words;
            let low = locate::<PACKED>(&lo[start..start + group_words], &mut rank);
            *d = U::store((high * 256 + low) as u16);
        }
        hi[fill / 256] -= votes;
        lo[index] -= delta;
        let end = p.w as isize - 1;
        for row in rows {
            for x in end - r..=end + r {
                let v = usize::from(p.sample(row, x));
                hi[v / 256] -= 1;
                update::<PACKED>(lo, v, false);
            }
        }
    }
}

// CPU tuning: each strip holds just COLUMNS YZ histograms. Update them
// by two rows of K votes and slide the cube horizontally by two columns.
fn columns<U: MedianOutput<u8>>(
    src: &[&[u8]],
    w: usize,
    b: Boundary<u8>,
    out: &mut [U],
    scratch: &mut [u8],
) {
    let p = Plane {
        src,
        w,
        h: out.len() / w,
        r: src.len() / 2,
        b,
    };
    let scratch = scratch.as_chunks_mut::<256>().0;
    let k = 2 * p.r + 1;
    let r = p.r as isize;
    let block = scratch.len() - 2 * p.r;
    for left in (0..p.w).step_by(block) {
        let len = (p.w - left).min(block);
        let cols = &mut scratch[..len + 2 * p.r];
        cols.fill([0; 256]);
        for y in 0..p.h {
            for z in 0..k {
                let first = if y == 0 { -r } else { y as isize + r };
                for j in first..=y as isize + r {
                    let add = p.row(z, j);
                    let remove = p.row(z, j - k as isize);
                    // CPU tuning: borrow complete interior runs. Only edge
                    // strips and exterior rows need sample-wise resolution.
                    if y != 0
                        && left >= p.r
                        && left + len + p.r <= p.w
                        && !add.is_empty()
                        && !remove.is_empty()
                    {
                        let range = left - p.r..left + len + p.r;
                        let pairs = remove[range.clone()].iter().zip(&add[range]);
                        for (c, (&a, &b)) in cols.iter_mut().zip(pairs) {
                            c[a as usize] -= 1;
                            c[b as usize] += 1;
                        }
                        continue;
                    }
                    for (i, c) in cols.iter_mut().enumerate() {
                        let x = (left + i) as isize - r;
                        if y != 0 {
                            c[p.sample(remove, x) as usize] -= 1
                        }
                        c[p.sample(add, x) as usize] += 1;
                    }
                }
            }
            let mut total = [0u16; 256];
            for col in &cols[..k] {
                for i in 0..256 {
                    total[i] += col[i] as u16
                }
            }
            let start = y * p.w + left;
            for x in 0..len {
                if x != 0 {
                    let (a, b) = (&cols[x - 1], &cols[x + k - 1]);
                    for i in 0..256 {
                        total[i] = total[i] - a[i] as u16 + b[i] as u16
                    }
                }
                let mut rank = (k * k * k / 2) as u16;
                out[start + x] = U::store(locate::<false>(&total, &mut rank) as u8);
            }
        }
    }
}

// CPU tuning: odd-even mergesort on 32 wires, five padded with MAX.
// Each wire represents L independent adjacent output voxels. LLVM can
// discard unused comparisons and lower the lane min/max to packed ops.
#[inline(always)]
fn compare<T: Copy + Ord, const L: usize>(v: &mut [[T; L]; 32], a: usize, b: usize) {
    let (x, y) = (v[a], v[b]);
    for i in 0..L {
        v[a][i] = x[i].min(y[i]);
        v[b][i] = x[i].max(y[i]);
    }
}
#[inline(always)]
fn merge2<T: Copy + Ord, const L: usize>(v: &mut [[T; L]; 32], i: usize, s: usize) {
    compare(v, i, i + s)
}
#[inline(always)]
fn sort2<T: Copy + Ord, const L: usize>(v: &mut [[T; L]; 32], i: usize) {
    compare(v, i, i + 1)
}
macro_rules! stage {
    ($n:literal,$sort:ident,$merge:ident,$half_sort:ident,$half_merge:ident) => {
        #[inline(always)]
        fn $merge<T: Copy + Ord, const L: usize>(v: &mut [[T; L]; 32], i: usize, s: usize) {
            $half_merge(v, i, 2 * s);
            $half_merge(v, i + s, 2 * s);
            for j in 0..($n / 2 - 1) {
                compare(v, i + (2 * j + 1) * s, i + (2 * j + 2) * s)
            }
        }
        #[inline(always)]
        fn $sort<T: Copy + Ord, const L: usize>(v: &mut [[T; L]; 32], i: usize) {
            $half_sort(v, i);
            $half_sort(v, i + $n / 2);
            $merge(v, i, 1);
        }
    };
}
stage!(4, sort4, merge4, sort2, merge2);
stage!(8, sort8, merge8, sort4, merge4);
stage!(16, sort16, merge16, sort8, merge8);
stage!(32, sort32, merge32, sort16, merge16);

fn network<
    T: MedianSample + Ord + std::ops::Not<Output = T>,
    U: MedianOutput<T>,
    const L: usize,
>(
    src: &[&[T]],
    w: usize,
    b: Boundary<T>,
    out: &mut [U],
    _: &mut [T],
) {
    let p = Plane {
        src,
        w,
        h: out.len() / w,
        r: 1,
        b,
    };
    for (y, dst) in out.chunks_exact_mut(p.w).enumerate() {
        let rows: [_; 9] = std::array::from_fn(|i| p.row(i / 3, (y + i % 3) as isize - 1));
        for (x, d) in dst.chunks_mut(L).enumerate() {
            let mut v = [[!T::default(); L]; 32];
            for (row, wires) in rows.iter().zip(v.as_chunks_mut::<3>().0) {
                for (j, wire) in wires.iter_mut().enumerate() {
                    let left = (x * L + j) as isize - 1;
                    if left >= 0 && left as usize + L <= row.len() {
                        wire.copy_from_slice(&row[left as usize..][..L]);
                    } else {
                        *wire = std::array::from_fn(|i| p.sample(row, left + i as isize));
                    }
                }
            }
            sort32(&mut v, 0);
            for (dst, &value) in d.iter_mut().zip(&v[13]) {
                *dst = U::store(value)
            }
        }
    }
}
