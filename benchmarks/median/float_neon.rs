//! CPU tuning: AArch64-only two-ended SIMD partition of unsigned keys.
use std::arch::aarch64::*;

const fn shuffles() -> [[u8; 16]; 16] {
    let mut table = [[0; 16]; 16];
    let mut mask = 0;
    while mask < 16 {
        let (mut front, mut back) = (0, 4);
        let mut lane = 0;
        while lane < 4 {
            let slot = if mask & (1 << lane) != 0 {
                front += 1;
                front - 1
            } else {
                back -= 1;
                back
            };
            let mut j = 0;
            while j < 4 {
                table[mask][4 * slot + j] = (4 * lane + j) as u8;
                j += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
}
static ORDER: [[u8; 16]; 16] = shuffles();

#[inline(always)]
fn split(a: &[u32], dst: &mut [u32], p: u32) -> (usize, usize) {
    assert!(dst.len() >= a.len());
    let mut left = 0;
    let mut right = a.len();
    let mut equal;
    let end = a.len().saturating_sub(4) / 4 * 4;
    // SAFETY: NEON is enabled for this target. Each iteration consumes
    // four inputs, leaving right-left equal to the unread length before
    // the next pair of stores. Leave at least four extra slots so the right write cannot
    // overwrite any committed left lanes (at most four).
    // The uncommitted middle may be overwritten. No input aliases dst.
    unsafe {
        let weights = vld1q_u32([1, 2, 4, 8].as_ptr());
        let pivot = vdupq_n_u32(p);
        let mut matches = vdupq_n_u32(0);
        for values in a[..end].as_chunks::<4>().0 {
            let v = vld1q_u32(values.as_ptr());
            matches = vsubq_u32(matches, vceqq_u32(v, pivot));
            let mask = vaddvq_u32(vandq_u32(vcltq_u32(v, pivot), weights)) as usize;
            let order = vld1q_u8(ORDER[mask].as_ptr());
            let packed = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(v), order));
            let count = mask.count_ones() as usize;
            vst1q_u32(dst.as_mut_ptr().add(left), packed);
            vst1q_u32(dst.as_mut_ptr().add(right - 4), packed);
            left += count;
            right -= 4 - count;
        }
        equal = vaddvq_u32(matches) as usize;
    }
    for &v in &a[end..] {
        equal += usize::from(v == p);
        if v < p {
            dst[left] = v;
            left += 1;
        } else {
            right -= 1;
            dst[right] = v;
        }
    }
    (left, equal)
}

#[inline]
pub fn median<'a>(mut a: &'a mut [u32], mut b: &'a mut [u32]) -> u32 {
    let mut rank = a.len() / 2;
    for _ in 0..12 {
        if a.len() <= 16 {
            break;
        }
        let m = a.len() / 2;
        let (x, y, z) = (a[m / 2], a[m], a[m + m / 2]);
        let p = x.min(y).max(x.max(y).min(z));
        let (lo, eq) = split(a, b, p);
        let n = a.len();
        if rank < lo {
            a = &mut a[..lo];
            b = &mut b[..lo];
        } else if rank < lo + eq {
            return p;
        } else if lo == 0 {
            break;
        } else {
            rank -= lo;
            a = &mut a[lo..];
            b = &mut b[lo..n];
        }
        std::mem::swap(&mut a, &mut b);
    }
    *a.select_nth_unstable(rank).1
}
