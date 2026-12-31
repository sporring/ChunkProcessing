//! Internal single-worker FFT engine for strided batches. The image layer
//! validates shape, coverage and scratch once before executing a plan.
#![deny(unsafe_op_in_unsafe_fn)]

use rustfft::{num_complex::Complex32 as C, Fft, FftPlanner};
use std::sync::Arc;

#[cfg(all(
    feature = "apple-neon",
    target_os = "macos",
    target_arch = "aarch64",
    target_feature = "neon"
))]
mod neon;
mod portable;

/// A plan for a complete axis with a variable number of adjacent signals.
#[derive(Clone)]
pub struct Axis(Kernel);

#[derive(Clone)]
enum Kernel {
    Rust([Arc<dyn Fft<f32>>; 2]),
    #[cfg(all(
        feature = "apple-neon",
        target_os = "macos",
        target_arch = "aarch64",
        target_feature = "neon"
    ))]
    Neon(Arc<neon::Lanes>),
}

impl Axis {
    /// Select once at planning time. Equal axes can share immutable tables.
    pub fn new(planner: &mut FftPlanner<f32>, length: usize) -> Self {
        #[cfg(all(
            feature = "apple-neon",
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "neon"
        ))]
        // CPU tuning: 64 and 128 lost to RustFFT on independent M1 planes.
        // Keep 1024 on RustFFT pending the stricter frequency-bin check.
        if matches!(length, 256 | 512) {
            return Self(Kernel::Neon(Arc::new(neon::Lanes::new(length))));
        }
        Self(Kernel::Rust([
            planner.plan_fft_forward(length),
            planner.plan_fft_inverse(length),
        ]))
    }

    pub fn length(&self) -> usize {
        match &self.0 {
            Kernel::Rust(pair) => pair[0].len(),
            #[cfg(all(
                feature = "apple-neon",
                target_os = "macos",
                target_arch = "aarch64",
                target_feature = "neon"
            ))]
            Kernel::Neon(plan) => plan.length(),
        }
    }

    /// Complex samples. For any width use usize::MAX.
    pub fn work_len(&self, width: usize, inverse: bool) -> usize {
        match &self.0 {
            Kernel::Rust(pair) => {
                let fft = &pair[inverse as usize];
                if fft.len() == 1 {
                    return 0;
                }
                portable::group(fft.len(), width) * fft.len() + fft.get_inplace_scratch_len()
            }
            #[cfg(all(
                feature = "apple-neon",
                target_os = "macos",
                target_arch = "aarch64",
                target_feature = "neon"
            ))]
            Kernel::Neon(plan) => plan.work_len(width),
        }
    }

    /// A separate source is used for the first pass of a preserving inverse.
    pub fn dense(
        &self,
        src: Option<&[C]>,
        mut dst: &mut [C],
        width: usize,
        inverse: bool,
        work: &mut [C],
    ) {
        self.apply::<false, _>(src, std::slice::from_mut(&mut dst), width, inverse, work);
    }

    /// Each block holds complete rows of width complex values.
    pub fn in_place<T: AsMut<[C]>>(
        &self,
        blocks: &mut [T],
        width: usize,
        inverse: bool,
        work: &mut [C],
    ) {
        self.apply::<true, _>(None, blocks, width, inverse, work);
    }

    fn apply<const BATCH: bool, T: AsMut<[C]>>(
        &self,
        src: Option<&[C]>,
        blocks: &mut [T],
        width: usize,
        inverse: bool,
        work: &mut [C],
    ) {
        match &self.0 {
            Kernel::Rust(pair) => {
                portable::gather(src, blocks, width, &*pair[inverse as usize], inverse, work)
            }
            #[cfg(all(
                feature = "apple-neon",
                target_os = "macos",
                target_arch = "aarch64",
                target_feature = "neon"
            ))]
            Kernel::Neon(plan) => {
                let active = if BATCH && work.len() >= plan.work_len(usize::MAX) {
                    plan.batch_len(width, blocks.len())
                } else {
                    plan.work_len(width)
                };
                plan.apply(src, blocks, width, inverse, &mut work[..active]);
            }
        }
    }
}
