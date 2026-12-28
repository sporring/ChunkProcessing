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
            let expected = w.iter().zip(taps).fold(0f32, |s, (x, t)| x.mul_add(t, s));
            assert_eq!(dst[i + 1].to_bits(), expected.to_bits(), "n={n} i={i}");
        }
        assert_eq!((dst[0], dst[n + 1]), (123., 123.));
    }
}
