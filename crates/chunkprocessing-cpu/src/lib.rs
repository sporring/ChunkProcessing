//! Internal instruction selection. Keep the numerical core free of unsafe code.
#![cfg(target_arch = "x86_64")]

/// Run a single plane kernel, passing whether this invocation targets FMA.
/// Inline the closure so LLVM can fold the flag and select fused instructions.
#[inline]
pub fn with_fma(kernel: impl FnOnce(bool)) {
    #[target_feature(enable = "fma")]
    unsafe fn fused(kernel: impl FnOnce(bool)) {
        kernel(true)
    }

    // CPU tuning: std caches feature detection. No AVX2 requirement.
    if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
        // SAFETY: the checks above cover FMA and its AVX prerequisite,
        // including OS support for the extended register state.
        unsafe { fused(kernel) }
    } else {
        kernel(false)
    }
}

// CPU tuning: keep every target feature paired with its runtime check.
// A build already targeting these instructions needs only the ordinary loop.
macro_rules! dispatch {
    ($name:ident, $($feature:tt),+ $(; fallback = $fallback:ident)?) => {
        #[doc = concat!("Run an inlined kernel with ", $(stringify!($feature), " ",)+ "when available.")]
        #[inline]
        pub fn $name<R>(kernel: impl FnOnce() -> R) -> R {
            $(#[target_feature(enable = $feature)])+
            unsafe fn specialized<R>(kernel: impl FnOnce() -> R) -> R {
                kernel()
            }

            if cfg!(all($(target_feature = $feature),+)) {
                return kernel();
            }
            if $(is_x86_feature_detected!($feature))&&+ {
                // SAFETY: all features on specialized are checked above,
                // including AVX register support for the vector paths.
                unsafe { specialized(kernel) }
            } else {
                dispatch!(@fallback kernel $(, $fallback)?)
            }
        }
    };
    (@fallback $kernel:ident) => { $kernel() };
    (@fallback $kernel:ident, $fallback:ident) => { $fallback($kernel) };
}

dispatch!(with_avx2_fma, "avx", "avx2", "fma");
dispatch!(with_avx2, "avx", "avx2");
dispatch!(with_popcnt, "popcnt");
dispatch!(with_avx2_or_popcnt, "avx", "avx2"; fallback = with_popcnt);
