#![cfg(feature = "fft")]

use chunkprocessing::{
    fft::{self, Complex32 as C, Plan},
    ImageError::{Buffer, Extent, Kernel, Layout, Overflow, Workspace},
    View, ViewMut,
};

fn near(got: C, expected: C) {
    assert!(
        (got - expected).norm() <= 1e-5 * (1. + expected.norm()),
        "{got} vs {expected}"
    );
}

#[test]
fn one_call_real_uses_the_spatial_width_and_respects_capacity() {
    for w in [1, 4, 5] {
        let shape = [2, 3, w];
        let packed = [2, 3, w / 2 + 1];
        let mut x = [0.; 30];
        x[4 * w as usize + (w - 1) as usize] = 2.;
        let guard = C::new(73., 9.);
        let mut f = [guard; 19];
        fft::forward_real_into(
            View::new(&x, shape).unwrap(),
            ViewMut::new(&mut f, packed).unwrap(),
        )
        .unwrap();
        for l in 0..2 {
            for m in 0..3 {
                for n in 0..packed[2] {
                    let phase = -std::f64::consts::TAU
                        * (l as f64 / 2. + m as f64 / 3. + (n * (w - 1)) as f64 / w as f64);
                    near(
                        f[((l * 3 + m) * packed[2] + n) as usize],
                        C::from_polar(2., phase as f32),
                    );
                }
            }
        }
        let saved = f;
        let mut y = [81.; 31];
        fft::inverse_real_into(
            View::new(&f, packed).unwrap(),
            ViewMut::new(&mut y, shape).unwrap(),
        )
        .unwrap();
        assert_eq!(f, saved);
        let mut z = [81.; 31];
        fft::inverse_real_consume(
            ViewMut::new(&mut f, packed).unwrap(),
            ViewMut::new(&mut z, shape).unwrap(),
        )
        .unwrap();
        assert_eq!(y, z);
        let len = 6 * w as usize;
        assert!(y[..len].iter().zip(x).all(|(&a, b)| (a - b).abs() < 1e-5));
        assert!(y[len..].iter().all(|&a| a == 81.));
        assert!(f[6 * packed[2] as usize..].iter().all(|&v| v == guard));
    }
}

#[test]
fn one_call_complex_and_layout_validation() {
    let shape = [1, 2, 2];
    let a = C::new(2., -3.);
    let x = [C::default(), a, C::default(), C::default()];
    let src = View::new(&x, shape).unwrap();
    let mut y = [a; 5];
    assert_eq!(
        fft::complex_into(src, false, ViewMut::new(&mut y, [1, 1, 4]).unwrap()),
        Err(Layout)
    );
    assert_eq!(
        fft::complex_in_place(ViewMut::strided(&mut y, shape, [6, 3, 1]).unwrap(), false),
        Err(Layout)
    );
    assert_eq!(
        fft::forward_real_into(
            View::new(&[1.; 4], shape).unwrap(),
            ViewMut::new(&mut y, [1, 1, 4]).unwrap()
        ),
        Err(Layout)
    );
    assert_eq!(y, [a; 5]);
    fft::complex_into(src, false, ViewMut::new(&mut y, shape).unwrap()).unwrap();
    assert_eq!(y, [a, -a, a, -a, a]);
    let mut z = [a; 4];
    fft::complex_into(
        View::new(&y, shape).unwrap(),
        true,
        ViewMut::new(&mut z, shape).unwrap(),
    )
    .unwrap();
    assert_eq!(z, x);
    fft::complex_in_place(ViewMut::new(&mut y, shape).unwrap(), true).unwrap();
    assert_eq!(y[..4], x);
    assert_eq!(y[4], a);
}

#[test]
fn one_axis_matches_direct_dft_across_blocks_and_batch_sizes() {
    for length in [1, 5] {
        let plan = Plan::complex_1d(length).unwrap();
        let mut work = vec![C::default(); plan.work_len(false).max(plan.work_len(true))];
        for batch in [1, 3, 11] {
            let input: Vec<_> = (0..length * batch)
                .map(|i| C::new((i % 7) as f32, (i % 3) as f32 - 1.))
                .collect();
            let mut dense = input.clone();
            plan.complex_in_place(&mut dense, false, &mut work).unwrap();
            let mut blocks: Vec<_> = input.chunks(2 * batch).map(<[_]>::to_vec).collect();
            plan.complex_1d_in_place(&mut blocks, batch, false, &mut work)
                .unwrap();
            assert!(blocks.iter().flatten().eq(&dense));
            for k in 0..length {
                for b in 0..batch {
                    let (mut re, mut im) = (0., 0.);
                    for t in 0..length {
                        let v = input[t * batch + b];
                        let (s, c) =
                            (-std::f64::consts::TAU * (k * t) as f64 / length as f64).sin_cos();
                        re += c * v.re as f64 - s * v.im as f64;
                        im += s * v.re as f64 + c * v.im as f64;
                    }
                    near(dense[k * batch + b], C::new(re as f32, im as f32));
                }
            }
            plan.complex_1d_in_place(&mut blocks, batch, true, &mut work)
                .unwrap();
            for (&v, original) in blocks.iter().flatten().zip(input) {
                near(v, original);
            }
        }
    }
}

#[test]
fn invalid_batches_fail_before_writing() {
    assert!(matches!(Plan::complex_1d(0), Err(Extent)));
    assert!(matches!(Plan::complex_1d(usize::MAX), Err(Overflow)));
    let plan = Plan::complex_1d(3).unwrap();
    let mut work = vec![C::default(); plan.work_len(false)];
    let a = C::new(4., 2.);
    for n in [0, 2, 3, 6] {
        let mut blocks = [vec![a; 2], vec![a; n]];
        assert_eq!(
            plan.complex_1d_in_place(&mut blocks, 2, false, &mut work),
            Err(Buffer)
        );
        assert!(blocks.iter().flatten().all(|&v| v == a));
    }
    let mut data = [[a; 6]];
    assert_eq!(
        plan.complex_1d_in_place(&mut data, 0, false, &mut work),
        Err(Buffer)
    );
    assert_eq!(
        plan.complex_in_place(&mut data[0][..5], false, &mut work),
        Err(Buffer)
    );
    let volume = Plan::complex([3, 1, 2]).unwrap();
    assert_eq!(
        volume.complex_1d_in_place(&mut data, 2, false, &mut work),
        Err(Kernel)
    );
    work.pop();
    assert_eq!(
        plan.complex_1d_in_place(&mut data, 2, false, &mut work),
        Err(Workspace)
    );
    assert_eq!(data, [[a; 6]]);
}
