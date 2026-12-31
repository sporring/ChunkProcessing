use super::five_tap_groups;

#[test]
fn every_group_tail_preserves_the_ordered_fused_sum() {
    let taps = [1f32, 4097., 0.125, -0.5, 0.17];
    for n in 0..=131 {
        let mut input: Vec<f32> = (0..n + 5)
            .map(|i| (i * 13 % 47) as f32 * 0.03125 - 0.5)
            .collect();
        input[1..5].copy_from_slice(&[-16785408., 4097., 0., 0.]);
        let src = &input[1..];
        let mut dst = vec![123f32; n + 2];
        five_tap_groups(src, &taps, &mut dst[1..1 + n]);
        for (i, w) in src.windows(5).enumerate() {
            let expected = w
                .iter()
                .zip(taps.into_iter().rev())
                .fold(0f32, |s, (x, t)| x.mul_add(t, s));
            assert_eq!(dst[i + 1].to_bits(), expected.to_bits(), "n={n} i={i}");
        }
        assert_eq!((dst[0], dst[n + 1]), (123., 123.));
    }
}

#[test]
fn grouping_requires_a_wide_five_tap_f32_fma_pass() {
    use super::group_five;
    assert!(!group_five::<f32>(511, 5, true, true, false));
    assert!(group_five::<f32>(512, 5, true, true, false));
    assert!(group_five::<f32>(1025, 5, true, true, false));
    assert!(!group_five::<f32>(1024, 5, true, false, false));
    assert!(group_five::<f32>(128, 5, true, false, true));
    for forced in [false, true] {
        assert!(!group_five::<f32>(1024, 5, false, true, forced));
        assert!(!group_five::<f32>(1024, 3, true, true, forced));
        assert!(!group_five::<f64>(1024, 5, true, true, forced));
        assert!(!group_five::<u16>(1024, 5, true, true, forced));
    }
}
