//! Exact Float32 ranks on a ring of YZ face keys.

// CPU numerics: reversible unsigned ordering identical to f32::total_cmp.
// Never compare the original floats or perform arithmetic on their payloads.
#[inline]
pub(super) fn key(value: f32) -> u32 {
    let v = value.to_bits();
    v ^ (((v as i32 >> 31) as u32) | 0x80000000)
}

#[inline]
pub(super) fn decode(v: u32) -> f32 {
    f32::from_bits(v ^ if v >> 31 == 0 { u32::MAX } else { 0x80000000 })
}

// CPU tuning: count four pivots together. Their quality changes only
// the number of survivors. Every bound is proved against the whole cube.
#[inline(always)]
fn select<const N: usize>(ring: &[u32; N], pivots: [u32; 4], scratch: &mut [f32]) -> u32 {
    let k = N / 2;
    let mut less = [0u32; 4];
    let mut greater = [0u32; 4];
    for &v in ring {
        for j in 0..4 {
            less[j] += u32::from(v < pivots[j]);
            greater[j] += u32::from(v > pivots[j]);
        }
    }

    let (mut lo, mut hi, mut skip) = (0, u32::MAX, 0);
    for j in 0..4 {
        if less[j] as usize > k {
            // At least one strictly smaller key exists, so subtraction is safe.
            hi = hi.min(pivots[j] - 1);
        } else if greater[j] as usize > k {
            lo = lo.max(pivots[j] + 1);
            // The excluded lower sets are nested. Count the largest only.
            skip = skip.max(N - greater[j] as usize);
        } else {
            return pivots[j];
        }
    }

    // Store keys as raw bits in the caller's scratch. No cast or aliasing
    // of the slice. The interval necessarily contains the desired rank.
    let mut n = 0;
    for &v in ring {
        scratch[n] = f32::from_bits(v);
        n += usize::from(v.wrapping_sub(lo) <= hi - lo);
    }
    scratch[..n]
        .select_nth_unstable_by_key(k - skip, |v| v.to_bits())
        .1
        .to_bits()
}

// K samples per axis, F = K² keys per face and N = K³ per cube.
// Start at x=0 on each row, then replace just the departing face.
#[inline(always)]
pub(super) fn advance<const K: usize, const F: usize, const N: usize>(
    ring: &mut [u32; N],
    rows: &[&[f32]; F],
    x: usize,
    fill: f32,
    coord: impl Fn(isize) -> Option<usize>,
) {
    let r = (K / 2) as isize;
    let load = |x, face: &mut [u32]| {
        if let Some(i) = coord(x) {
            for (line, dst) in rows.iter().zip(face) {
                *dst = key(*line.get(i).unwrap_or(&fill));
            }
        } else {
            face.fill(key(fill));
        }
    };

    if x == 0 {
        for (i, face) in ring.as_chunks_mut::<F>().0.iter_mut().enumerate() {
            load(i as isize - r, face);
        }
    } else {
        load(x as isize + r, &mut ring[(x - 1) % K * F..][..F]);
    }
}

#[inline(always)]
pub(super) fn rank<const K: usize, const F: usize, const N: usize>(
    ring: &[u32; N],
    x: usize,
    previous: u32,
    scratch: &mut [f32],
) -> u32 {
    // One resident face is a cheap source of neighbors of the
    // previous median. Missing neighbors become extreme bounds.
    let (mut below, mut above) = (0, u32::MAX);
    for &v in &ring[..F] {
        below = below.max(if v < previous { v } else { 0 });
        above = above.min(if v > previous { v } else { u32::MAX });
    }
    let center = ring[(x + K / 2) % K * F + F / 2];
    select(ring, [center, previous, below, above], scratch)
}
