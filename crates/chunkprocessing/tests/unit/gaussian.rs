use super::*;

#[test]
fn reflected_pairs_match_physical_boundary_even_for_wide_support() {
    for len in [1, 2, 7, 64, 129, u64::MAX] {
        for c in [0, len / 2, len - 1] {
            for d in [0, 1, 3, 10, len - 1, len, u64::MAX] {
                let at = |i| Boundary::<f64>::Reflect.map(i, len).unwrap();
                let p = i128::from(c);
                assert_eq!(
                    reflected_pair(c, d, len),
                    (at(p - i128::from(d)), at(p + i128::from(d)))
                );
            }
        }
    }
}

#[test]
fn reflected_rows_keep_scalar_rounding_at_edges_and_block_tails() {
    for r in [0, 1, 4, 9, 10, 16] {
        let k = weights(2.5, Some(r), GaussianNumerics::FOUR_SIGMA_F64).unwrap();
        for w in [1, 2, 7, 8, 9, 31, 32, 63, 64, 65, 72, 127, 128, 129, 257] {
            let src: Vec<_> = (0..w).map(|i| (i * 19391 + 7) as u16).collect();
            let mut out = vec![0.; w];
            let floats: Vec<_> = src.iter().copied().map(f64::from).collect();
            reflect_x(&k, &floats, &mut out);
            let mut ints = vec![0; w];
            reflect_x(&k, &src, &mut ints);
            for x in 0..w {
                let at = |i| floats[Boundary::<f64>::Reflect.map(i, w as u64).unwrap() as usize];
                let mut sum = k[r].mul_add(floats[x], 0.);
                for (i, &weight) in k[..r].iter().enumerate() {
                    let d = (r - i) as i128;
                    let pair = at(x as i128 - d) + at(x as i128 + d);
                    sum = weight.mul_add(pair, sum);
                }
                assert_eq!(out[x].to_bits(), sum.to_bits(), "w={w} r={r} x={x}");
                assert_eq!(ints[x], sum as u16);
            }
        }
    }
}
