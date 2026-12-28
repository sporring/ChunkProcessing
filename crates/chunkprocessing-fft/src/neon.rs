//! Apple Silicon strided batches. Only caller scratch is reinterpreted.
//! Inputs and destinations keep their public interleaved layout.
use super::C;
#[path = "radix4.rs"]
mod radix4;
use radix4::Four;
pub(super) use radix4::Lanes;
use std::mem::{align_of, size_of};

fn scratch(work: &mut [C]) -> &mut [Four] {
    const {
        assert!(size_of::<Four>() == 4 * size_of::<C>());
        assert!(align_of::<Four>() == align_of::<C>());
        assert!(size_of::<C>() == 2 * size_of::<f32>());
    }
    // SAFETY: both types consist solely of padding-free f32 fields and
    // allow every bit pattern. Same alignment, exclusive lifetime, whole
    // groups only. No assumption of 16-byte alignment or caller padding.
    unsafe { std::slice::from_raw_parts_mut(work.as_mut_ptr().cast(), work.len() / 4) }
}

impl Lanes {
    pub(super) fn length(&self) -> usize {
        self.n
    }

    // CPU tuning: keep fixed volumes on four lines below a 16 KiB stride.
    pub(super) fn work_len(&self, width: usize) -> usize {
        self.n * if width >= 2048 { 16 } else { 4 }
    }

    // Variable-width plans already reserve 16 lines. On M1 the larger
    // group pays off earlier, especially when every row needs a separate
    // block visit. This changes transfer grouping only, never arithmetic.
    pub(super) fn batch_len(&self, width: usize, blocks: usize) -> usize {
        let cutoff = if blocks == self.n { 256 } else { 1024 };
        self.n * if width >= cutoff { 16 } else { 4 }
    }

    pub(super) fn apply<T: AsMut<[C]>>(
        &self,
        src: Option<&[C]>,
        blocks: &mut [T],
        width: usize,
        inverse: bool,
        work: &mut [C],
    ) {
        debug_assert!(work.len() == 4 * self.n || work.len() == 16 * self.n);
        let values = scratch(work);
        if inverse {
            self.run::<true, _>(src, blocks, width, values)
        } else {
            self.run::<false, _>(src, blocks, width, values)
        }
    }

    fn run<const INV: bool, T: AsMut<[C]>>(
        &self,
        src: Option<&[C]>,
        blocks: &mut [T],
        width: usize,
        values: &mut [Four],
    ) {
        let mut start = 0;
        if values.len() == 4 * self.n {
            let end = width - width % 16;
            self.groups::<INV, 4, _>(src, blocks, width, 0..end, values);
            start = end;
        }
        let end = width - width % 4;
        if end > start {
            self.groups::<INV, 1, _>(src, blocks, width, start..end, values);
        }
        if width > end {
            // Inactive lanes hold zero. All active lanes follow the exact
            // same butterflies even when the caller splits the batch.
            let values = &mut values[..self.n];
            let mut rows = values.iter_mut();
            for block in &mut *blocks {
                for row in src.unwrap_or(block.as_mut()).chunks_exact(width) {
                    let v = rows.next().unwrap();
                    *v = Four::default();
                    for (j, c) in row[end..].iter().enumerate() {
                        v.re[j] = c.re;
                        v.im[j] = c.im;
                    }
                }
            }
            self.execute::<INV>(values);
            let mut i = 0usize;
            for block in blocks {
                for row in block.as_mut().chunks_exact_mut(width) {
                    let v = values[i.reverse_bits() >> (self.n.leading_zeros() + 1)];
                    for (j, c) in row[end..].iter_mut().enumerate() {
                        *c = C::new(v.re[j], v.im[j]);
                        if INV {
                            *c *= 1. / self.n as f32;
                        }
                    }
                    i += 1;
                }
            }
        }
    }

    fn groups<const INV: bool, const B: usize, T: AsMut<[C]>>(
        &self,
        src: Option<&[C]>,
        blocks: &mut [T],
        width: usize,
        starts: std::ops::Range<usize>,
        values: &mut [Four],
    ) {
        let n = self.n;
        let values = &mut values[..n * B];
        let bits = n.leading_zeros() + 1;
        let scale = 1. / n as f32;
        for start in starts.step_by(4 * B) {
            let mut i = 0;
            for block in &mut *blocks {
                for row in src.unwrap_or(block.as_mut()).chunks_exact(width) {
                    let g = &row[start..start + 4 * B];
                    for lane in 0..B {
                        let g = &g[4 * lane..];
                        values[lane * n + i] = Four {
                            re: std::array::from_fn(|j| g[j].re),
                            im: std::array::from_fn(|j| g[j].im),
                        };
                    }
                    i += 1;
                }
            }
            for group in values.chunks_exact_mut(n) {
                self.execute::<INV>(group);
            }
            i = 0;
            for block in &mut *blocks {
                for row in block.as_mut().chunks_exact_mut(width) {
                    let pos = i.reverse_bits() >> bits;
                    let dst = &mut row[start..start + 4 * B];
                    for lane in 0..B {
                        let v = values[lane * n + pos];
                        for j in 0..4 {
                            let c = C::new(v.re[j], v.im[j]);
                            dst[lane * 4 + j] = if INV { c * scale } else { c };
                        }
                    }
                    i += 1;
                }
            }
        }
    }
}
