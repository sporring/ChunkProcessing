//! Candidate kernels. One radius per monomorphization, no per-voxel dispatch.
use super::median_plane_into;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Method {
    #[cfg(cp_baseline)]
    Baseline,
    Library,
    Fixed,
    Keys,
    Radix,
    Rolling,
    Sorted,
    Pivot,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon,
}
use Method::*;
pub const METHODS: &[Method] = &[
    #[cfg(cp_baseline)]
    Baseline,
    Library,
    Fixed,
    Keys,
    Radix,
    Rolling,
    Sorted,
    Pivot,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon,
];

impl Method {
    // Additional u32 words. Library and Fixed use the f32 cube instead.
    pub fn words(self, r: usize) -> usize {
        let k = 2 * r + 1;
        let n = k * k * k;
        match self {
            #[cfg(cp_baseline)]
            Baseline => 0,
            Library | Fixed => 0,
            Keys | Pivot => n,
            Radix => n + 16,
            Rolling => 2 * n,
            Sorted => 3 * n + k * k,
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Neon => 2 * n,
        }
    }
}

#[inline]
fn key(f: f32) -> u32 {
    let v = f.to_bits();
    v ^ (((v as i32 >> 31) as u32) | 0x80000000)
}
#[inline]
fn decode(v: u32) -> f32 {
    f32::from_bits(v ^ if v >> 31 == 0 { u32::MAX } else { 0x80000000 })
}

// Empty rows stand for positive zero. No padded plane.
pub fn rows<const K: usize, const F: usize>(
    src: &[Vec<f32>],
    w: usize,
    z: usize,
    y: usize,
) -> [&[f32]; F] {
    std::array::from_fn(|i| {
        let j = (y + i % K).wrapping_sub(K / 2);
        src.get((z + i / K).wrapping_sub(K / 2))
            .filter(|p| j < p.len() / w)
            .map_or(&[][..], |p| &p[j * w..][..w])
    })
}

#[inline(always)]
pub fn gather<T: Copy, const K: usize, const F: usize>(
    rows: &[&[f32]; F],
    x: usize,
    out: &mut [T],
    convert: impl Fn(f32) -> T,
) {
    let start = x.wrapping_sub(K / 2);
    for (&row, chunk) in rows.iter().zip(out.as_chunks_mut::<K>().0) {
        if let Some(run) = row.get(start..).and_then(|s| s.first_chunk::<K>()) {
            for j in 0..K {
                chunk[j] = convert(run[j]);
            }
        } else {
            for (j, p) in chunk.iter_mut().enumerate() {
                *p = convert(*row.get(start.wrapping_add(j)).unwrap_or(&0.));
            }
        }
    }
}

#[inline(always)]
fn face(rows: &[&[f32]], x: usize, dst: &mut [u32]) {
    for (&row, v) in rows.iter().zip(dst) {
        *v = key(*row.get(x).unwrap_or(&0.));
    }
}

// MSD selection. Compact only the winning 4-bit bin.
fn radix(a: &mut [u32], counts: &mut [u32]) -> u32 {
    let mut rank = a.len() / 2;
    let mut n = a.len();
    for shift in (0..32).step_by(4).rev() {
        let bin = |v: u32| ((v >> shift) & 15) as usize;
        counts.fill(0);
        for &v in &a[..n] {
            counts[bin(v)] += 1;
        }
        let mut b = 0;
        while rank >= counts[b] as usize {
            rank -= counts[b] as usize;
            b += 1;
        }
        if counts[b] as usize == n {
            continue;
        }
        let mut j = 0;
        for i in 0..n {
            a[j] = a[i];
            j += usize::from(bin(a[i]) == b);
        }
        n = j;
        if n <= 16 {
            return *a[..n].select_nth_unstable(rank).1;
        }
    }
    a[0]
}

// CPU tuning: test the center as a pivot by counting both strict sides.
// The two reductions allow vectorization without changing tie handling.
#[inline]
fn pivot(a: &mut [u32]) -> u32 {
    let k = a.len() / 2;
    let p = a[k];
    let (mut lo, mut hi) = (0u32, 0u32);
    for &v in &*a {
        lo += u32::from(v < p);
        hi += u32::from(v > p);
    }
    if lo.max(hi) as usize <= k {
        return p;
    }
    *a.select_nth_unstable(k).1
}

// Sorted YZ faces and a sorted cube. Remove one copy per departing
// sample in sorted order, merging in the incoming face at the same time.
fn slide(old: &[u32], leaving: &[u32], entering: &[u32], new: &mut [u32]) {
    let (mut i, mut j, mut k) = (0, 0, 0);
    for v in new {
        while j < leaving.len() && old[i] == leaving[j] {
            i += 1;
            j += 1;
        }
        if k < entering.len() && (i == old.len() || entering[k] < old[i]) {
            *v = entering[k];
            k += 1;
        } else {
            *v = old[i];
            i += 1;
        }
    }
}

fn rolling<const K: usize, const F: usize, const SORT: bool>(
    rows: &[&[f32]; F],
    out: &mut [f32],
    work: &mut [u32],
) {
    let n = K * F;
    let (ring, rest) = work.split_at_mut(n);
    let (mut cube, rest) = rest.split_at_mut(n);
    for (i, col) in ring.as_chunks_mut::<F>().0.iter_mut().enumerate() {
        face(rows, i.wrapping_sub(K / 2), col);
        if SORT {
            col.sort_unstable();
        }
    }
    if SORT {
        let (mut next, incoming) = rest.split_at_mut(n);
        cube.copy_from_slice(ring);
        cube.sort_unstable();
        out[0] = decode(cube[n / 2]);
        for (x, d) in out.iter_mut().enumerate().skip(1) {
            let col = &mut ring[(x - 1) % K * F..][..F];
            face(rows, x + K / 2, incoming);
            incoming.sort_unstable();
            slide(cube, col, incoming, next);
            col.copy_from_slice(incoming);
            std::mem::swap(&mut cube, &mut next);
            *d = decode(cube[n / 2]);
        }
    } else {
        for (x, d) in out.iter_mut().enumerate() {
            if x != 0 {
                face(rows, x + K / 2, &mut ring[(x - 1) % K * F..][..F]);
            }
            cube.copy_from_slice(ring);
            *d = decode(*cube.select_nth_unstable(n / 2).1);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[path = "float_neon.rs"]
mod neon;

#[inline(always)]
pub fn select<const N: usize>(method: Method, cube: &mut [f32], work: &mut [u32]) -> f32 {
    if method == Fixed {
        return *cube[..N].select_nth_unstable_by(N / 2, f32::total_cmp).1;
    }
    let (a, rest) = work.split_at_mut(N);
    decode(match method {
        Keys => *a.select_nth_unstable(N / 2).1,
        Radix => radix(a, rest),
        Pivot => pivot(a),
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Neon => neon::median(a, rest),
        _ => unreachable!(),
    })
}

#[inline(always)]
pub fn collect<const K: usize, const F: usize>(
    method: Method,
    rows: &[&[f32]; F],
    x: usize,
    cube: &mut [f32],
    work: &mut [u32],
) {
    if method == Fixed {
        gather::<_, K, F>(rows, x, cube, |v| v);
    } else {
        gather::<_, K, F>(rows, x, work, key);
    }
}

#[allow(clippy::too_many_arguments)]
fn plane<const K: usize, const F: usize, const N: usize>(
    method: Method,
    src: &[Vec<f32>],
    w: usize,
    z: usize,
    out: &mut [f32],
    cube: &mut [f32],
    work: &mut [u32],
) {
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        let lines = rows::<K, F>(src, w, z, y);
        macro_rules! run {
            ($m:ident) => {
                for (x, d) in row.iter_mut().enumerate() {
                    collect::<K, F>($m, &lines, x, cube, work);
                    *d = select::<N>($m, cube, work);
                }
            };
        }
        match method {
            Fixed => run!(Fixed),
            Keys => run!(Keys),
            Radix => run!(Radix),
            Pivot => run!(Pivot),
            Rolling => rolling::<K, F, false>(&lines, row, work),
            Sorted => rolling::<K, F, true>(&lines, row, work),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Neon => run!(Neon),
            #[cfg(cp_baseline)]
            Baseline => unreachable!(),
            Library => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn apply(
    method: Method,
    src: &[Vec<f32>],
    w: usize,
    z: usize,
    r: usize,
    out: &mut [f32],
    cube: &mut [f32],
    work: &mut [u32],
) {
    let h = out.len() / w;
    #[cfg(cp_baseline)]
    if method == Baseline {
        let dz = if src.len() == 1 { 0 } else { r };
        let shape = baseline::Shape::new([src.len() as u64, h as u64, w as u64]).unwrap();
        return baseline::filters::median_plane_into(
            shape,
            z as u64,
            &src[z.saturating_sub(dz)..(z + 1 + dz).min(src.len())],
            r,
            out,
            cube,
        )
        .unwrap();
    }
    if method == Library || [src.len(), h, w].contains(&1) {
        let dz = if src.len() == 1 { 0 } else { r };
        let start = z.saturating_sub(dz);
        let window = chunkprocessing::PlaneWindow::from_owners(
            chunkprocessing::Shape::new([src.len(), h, w].map(|n| n as u64)).unwrap(),
            start,
            &src[start..(z + 1 + dz).min(src.len())],
        )
        .unwrap();
        return median_plane_into(
            window,
            z,
            r,
            cube,
            chunkprocessing::ViewMut::new(
                out,
                chunkprocessing::Shape::new([h as u64, w as u64]).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    }
    match r {
        1 => plane::<3, 9, 27>(method, src, w, z, out, cube, work),
        2 => plane::<5, 25, 125>(method, src, w, z, out, cube, work),
        3 => plane::<7, 49, 343>(method, src, w, z, out, cube, work),
        _ => unreachable!(),
    }
}
