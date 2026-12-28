use chunkprocessing_fft::Axis;
use rustfft::{
    num_complex::{Complex32 as C, Complex64},
    FftPlanner,
};

#[test]
fn separate_source_and_fragmented_axes_match_a_double_precision_fft() {
    let mut planner = FftPlanner::new();
    let mut reference = FftPlanner::<f64>::new();
    for n in [1, 65, 128, 256, 512, 1024] {
        let axis = Axis::new(&mut planner, n);
        assert_eq!(axis.length(), n);
        let width = 19;
        let input: Vec<_> = (0..n * width)
            .map(|i| {
                C::new(
                    (i * 37 % 251) as f32 / 251. - 0.5,
                    (i * 71 % 263) as f32 / 263. - 0.5,
                )
            })
            .collect();
        for inverse in [false, true] {
            let mut work = vec![C::default(); axis.work_len(width, inverse)];
            let mut dense = vec![C::new(f32::NAN, 0.); n * width];
            axis.dense(Some(&input), &mut dense, width, inverse, &mut work);
            let mut blocks: Vec<_> = input.chunks(7 * width).map(<[_]>::to_vec).collect();
            axis.in_place(&mut blocks, width, inverse, &mut work);
            assert!(
                blocks.iter().flatten().eq(&dense),
                "length {n} inverse {inverse}"
            );
            let fft = if inverse {
                reference.plan_fft_inverse(n)
            } else {
                reference.plan_fft_forward(n)
            };
            for b in 0..width {
                let mut signal: Vec<_> = input[b..]
                    .iter()
                    .step_by(width)
                    .map(|c| Complex64::new(c.re.into(), c.im.into()))
                    .collect();
                fft.process(&mut signal);
                let mut error = 0.;
                let mut norm = 0.;
                for (&v, mut expected) in dense[b..].iter().step_by(width).zip(signal) {
                    if inverse {
                        expected /= n as f64;
                    }
                    error += (Complex64::new(v.re.into(), v.im.into()) - expected).norm_sqr();
                    norm += expected.norm_sqr();
                }
                assert!((error / norm).sqrt() < 2e-5);
            }
        }
    }
}
