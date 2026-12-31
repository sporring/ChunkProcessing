//! RustFFT fallback for arbitrary lengths, platforms and borrowed blocks.
use super::{Fft, C};

// CPU tuning: at 512 points the staged signals are 4096 bytes apart.
// Eight reduced transfer time on x86-64 but regressed Arm plane reads.
// Keep the plan query and both layouts on this selector (CPU_REVIEW.md).
pub(super) fn group(len: usize, width: usize) -> usize {
    let max_len_for_16 = if cfg!(target_arch = "x86_64") {
        511
    } else {
        512
    };
    if width >= 16 && (16..=max_len_for_16).contains(&len) {
        16
    } else if width >= 8 {
        8
    } else if width >= 4 {
        4
    } else {
        1
    }
}

// Keep the same group boundaries for dense and fragmented signals.
// CPU numerics: RustFFT can round differently for a single signal.
pub(super) fn gather<T: AsMut<[C]>>(
    src: Option<&[C]>,
    blocks: &mut [T],
    width: usize,
    fft: &dyn Fft<f32>,
    inverse: bool,
    work: &mut [C],
) {
    let len = fft.len();
    if len == 1 {
        if let Some(input) = src {
            blocks[0].as_mut().copy_from_slice(input);
        }
        return;
    }
    // Only the dense preserving inverse reads a separate spectrum.
    debug_assert!(src.is_none() || blocks.len() == 1);
    let g = group(len, width);
    let mut start = 0;
    if g == 16 {
        let end = width - width % 16;
        transfer::<16, _>(src, blocks, width, 0..end, fft, inverse, work);
        start = end;
    }
    if width - start >= 8 {
        let end = width - width % 8;
        transfer::<8, _>(src, blocks, width, start..end, fft, inverse, work);
        start = end;
    }
    if width - start >= 4 {
        let end = width - width % 4;
        transfer::<4, _>(src, blocks, width, start..end, fft, inverse, work);
        start = end;
    }
    if start < width {
        transfer::<1, _>(src, blocks, width, start..width, fft, inverse, work);
    }
}

#[inline]
pub(super) fn transfer<const G: usize, T: AsMut<[C]>>(
    src: Option<&[C]>,
    blocks: &mut [T],
    width: usize,
    starts: std::ops::Range<usize>,
    fft: &dyn Fft<f32>,
    inverse: bool,
    work: &mut [C],
) {
    let len = fft.len();
    let scale = 1. / len as f32;
    let (lines, scratch) = work.split_at_mut(G * len);
    for start in starts.step_by(G) {
        let mut i = 0;
        for block in &mut *blocks {
            for row in src.unwrap_or(block.as_mut()).chunks_exact(width) {
                let group = &row[start..start + G];
                for j in 0..G {
                    lines[j * len + i] = group[j];
                }
                i += 1;
            }
        }
        fft.process_with_scratch(lines, scratch);
        i = 0;
        for block in &mut *blocks {
            for row in block.as_mut().chunks_exact_mut(width) {
                let group = &mut row[start..start + G];
                for j in 0..G {
                    let v = lines[j * len + i];
                    group[j] = if inverse { v * scale } else { v };
                }
                i += 1;
            }
        }
    }
}
