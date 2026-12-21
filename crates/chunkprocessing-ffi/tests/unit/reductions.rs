use crate::*;

#[test]
fn reductions_validate_empty_and_shared_state() {
    use chunkprocessing::reductions::{Moments3, Statistics};
    let mut s = Statistics::default();
    let mut m = Moments3::default();
    let mut counts = [1u64; 256];
    let mut sum = [1f32, 2.];
    unsafe {
        assert_eq!(cp_v1_stats_f32(std::ptr::null(), 0, &mut s), OK);
        assert_eq!(
            cp_v1_histogram_u8(std::ptr::null(), 0, counts.as_mut_ptr(), 256),
            OK
        );
        assert_eq!(counts, [0; 256]);
        let x = counts.as_mut_ptr();
        assert_eq!(cp_v1_merge_counts(x, 256, x, 256), OVERLAP);
        let y = sum.as_mut_ptr();
        assert_eq!(cp_v1_projection_f32(y, 2, 0, y, 2), OVERLAP);
        assert_eq!(sum, [1., 2.]);
        let p = std::ptr::addr_of_mut!(m);
        assert_eq!(cp_v1_moments3_update(p, p.cast(), 1, y, 1, y, 1), OVERLAP);
        assert_eq!(cp_v1_covariance3(p, p.cast(), 9), OVERLAP);
        assert_eq!(m, Moments3::default());
    }
}

#[test]
fn additive_alias_and_failure_status() {
    let mut bins = [0u64; 256];
    let input = [0u8, 1, 2];
    let p = bins.as_mut_ptr();
    // SAFETY: all test storage is live. Overlapping ranges must be rejected.
    unsafe {
        assert_eq!(cp_v1_accumulate_histogram_u8(p.cast(), 3, p, 256), OVERLAP);
        assert_eq!(
            cp_v1_accumulate_histogram_u8(input.as_ptr(), 3, p, 255),
            INVALID
        );
        assert_eq!(
            cp_v1_accumulate_histogram_u8(std::ptr::null(), 0, p, 256),
            OK
        );
        assert_eq!(bins, [0; 256]);
        bins[1] = u64::MAX;
        assert_eq!(
            cp_v1_accumulate_histogram_u8(input.as_ptr(), 3, p, 256),
            OVERFLOW
        );
        assert_eq!(&bins[..3], &[1, u64::MAX, 0]);
    }
}

#[test]
fn equalization_and_noise_check_all_writes_before_borrow() {
    let c = [2u64, 2];
    let mut prefix = [0u64; 3];
    let mut rank = [0u64; 3];
    let mut dst = [77.; 3];
    let input = [0., 5., 0.];
    let edges = [0., 10.];
    let (p, r, d, x, e) = (
        prefix.as_mut_ptr(),
        rank.as_mut_ptr(),
        dst.as_mut_ptr(),
        input.as_ptr(),
        edges.as_ptr(),
    );
    // SAFETY: arrays remain live. Overlapping and misaligned arguments
    // must be rejected before creating mutable references.
    unsafe {
        assert_eq!(
            cp_v1_prepare_equalization(c.as_ptr(), 2, p, 3, p, 2),
            OVERLAP
        );
        assert_eq!(cp_v1_prepare_equalization(r, 2, p, 3, r, 2), OVERLAP);
        assert_eq!(cp_v1_prepare_equalization(c.as_ptr(), 2, p, 3, r, 2), OK);
        let run = |x, e, c, p, r, d| cp_v1_equalize_bins_f64(x, 3, e, 2, c, 2, p, 3, r, 2, d, 3);
        assert_eq!(run(x, e, c.as_ptr(), p, r, r.cast()), OVERLAP);
        assert_eq!(run(x, r.cast(), c.as_ptr(), p, r, d), OVERLAP);
        assert_eq!(run(x, e, c.as_ptr(), p, r, p.cast()), OVERLAP);
        assert_eq!(run(r.cast(), e, c.as_ptr(), p, r, d), OVERLAP);
        assert_eq!(run(x, e, c.as_ptr(), p, r, d.byte_add(1)), INVALID);
        assert_eq!(cp_v1_add_normal_f64(d, 3, 0., 1., 0, 0, d, 3), OVERLAP);
        assert_eq!(
            cp_v1_add_poisson_f64(x, 3, 20., 0, u64::MAX, d, 3),
            OVERFLOW
        );
        assert_eq!(
            cp_v1_salt_and_pepper_f64(x, 3, 0., 0., 1., 0, 0, d, 2),
            INVALID
        );
        assert_eq!(dst, [77.; 3]);
        assert_eq!(rank, [0; 3]);
        assert_eq!(run(x, e, c.as_ptr(), p, r, d), OK);
        assert_eq!(dst, [1.25, 3.75, 1.25]);
    }
}
