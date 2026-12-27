//! Internal instruction selection. Keep the numerical core free of unsafe code.
#![cfg(target_arch = "x86_64")]

/// Run a single plane kernel with FMA where supported. The closure must inline
/// into the specialized function for LLVM to select fused instructions.
#[inline]
pub fn with_fma(kernel: impl FnOnce()) {
    #[target_feature(enable = "fma")]
    unsafe fn fused(kernel: impl FnOnce()) {
        kernel()
    }

    // CPU tuning: std caches feature detection. No AVX2 requirement.
    if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
        // SAFETY: the checks above cover FMA and its AVX prerequisite,
        // including OS support for the extended register state.
        unsafe { fused(kernel) }
    } else {
        kernel()
    }
}
