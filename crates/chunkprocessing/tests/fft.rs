#![cfg(feature = "fft")]

use chunkprocessing::Shape;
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
        let shape = Shape::new([2, 3, w]).unwrap();
        let packed = [2, 3, w / 2 + 1];
        let mut x = [0.; 30];
        x[4 * w as usize + (w - 1) as usize] = 2.;
        let guard = C::new(73., 9.);
        let mut f = [guard; 19];
        fft::forward_real_into(
            View::new(&x, shape).unwrap(),
            ViewMut::new(&mut f, Shape::new(packed).unwrap()).unwrap(),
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
        let mut disposable = x;
        let mut packed_out = [guard; 19];
        fft::forward_real_destructive_into(
            ViewMut::new(&mut disposable, shape).unwrap(),
            ViewMut::new(&mut packed_out, Shape::new(packed).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(packed_out, saved);
        let used = 6 * w as usize;
        assert_eq!(disposable[used..], x[used..]);
        let mut y = [81.; 31];
        fft::inverse_real_into(
            View::new(&f, Shape::new(packed).unwrap()).unwrap(),
            ViewMut::new(&mut y, shape).unwrap(),
        )
        .unwrap();
        assert_eq!(f, saved);
        let mut z = [81.; 31];
        fft::inverse_real_destructive_into(
            ViewMut::new(&mut f, Shape::new(packed).unwrap()).unwrap(),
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
    let shape = Shape::new([1, 2, 2]).unwrap();
    let a = C::new(2., -3.);
    let x = [C::default(), a, C::default(), C::default()];
    let src = View::new(&x, shape).unwrap();
    let mut y = [a; 5];
    assert_eq!(
        fft::forward_into(
            src,
            ViewMut::new(&mut y, Shape::new([1, 1, 4]).unwrap()).unwrap()
        ),
        Err(Layout)
    );
    assert_eq!(
        fft::forward_in_place(ViewMut::strided(&mut y, shape, [6, 3, 1]).unwrap()),
        Err(Layout)
    );
    assert_eq!(
        fft::forward_real_into(
            View::new(&[1.; 4], shape).unwrap(),
            ViewMut::new(&mut y, Shape::new([1, 1, 4]).unwrap()).unwrap()
        ),
        Err(Layout)
    );
    let mut padded = [1.; 5];
    assert_eq!(
        fft::forward_real_destructive_into(
            ViewMut::strided(&mut padded, shape, [6, 3, 1]).unwrap(),
            ViewMut::new(&mut y, shape).unwrap(),
        ),
        Err(Layout)
    );
    assert_eq!(padded, [1.; 5]);
    assert_eq!(y, [a; 5]);
    fft::forward_into(src, ViewMut::new(&mut y, shape).unwrap()).unwrap();
    assert_eq!(y, [a, -a, a, -a, a]);
    let mut z = [a; 4];
    fft::inverse_into(
        View::new(&y, shape).unwrap(),
        ViewMut::new(&mut z, shape).unwrap(),
    )
    .unwrap();
    assert_eq!(z, x);
    fft::inverse_in_place(ViewMut::new(&mut y, shape).unwrap()).unwrap();
    assert_eq!(y[..4], x);
    assert_eq!(y[4], a);
    fft::forward_in_place(ViewMut::new(&mut y, shape).unwrap()).unwrap();
    let plan = Plan::complex(shape).unwrap();
    let mut out = [C::default(); 4];
    plan.forward_into(
        &x,
        &mut vec![C::default(); plan.forward_work_len()],
        &mut out,
    )
    .unwrap();
    assert_eq!(out, y[..4]);
}

#[test]
fn one_axis_matches_direct_dft_across_blocks_and_batch_sizes() {
    for length in [1, 5] {
        let plan = Plan::complex_1d(length).unwrap();
        let mut work = vec![C::default(); plan.forward_work_len().max(plan.inverse_work_len())];
        for batch in [1, 3, 11] {
            let input: Vec<_> = (0..length * batch)
                .map(|i| C::new((i % 7) as f32, (i % 3) as f32 - 1.))
                .collect();
            let mut dense = input.clone();
            plan.forward_in_place(&mut dense, &mut work).unwrap();
            let mut blocks: Vec<_> = input.chunks(2 * batch).map(<[_]>::to_vec).collect();
            plan.forward_1d_in_place(&mut blocks, batch, &mut work)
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
            plan.inverse_1d_in_place(&mut blocks, batch, &mut work)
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
    let mut work = vec![C::default(); plan.forward_work_len()];
    let a = C::new(4., 2.);
    for n in [0, 2, 3, 6] {
        let mut blocks = [vec![a; 2], vec![a; n]];
        assert_eq!(
            plan.forward_1d_in_place(&mut blocks, 2, &mut work),
            Err(Buffer)
        );
        assert!(blocks.iter().flatten().all(|&v| v == a));
    }
    let mut data = [[a; 6]];
    assert_eq!(
        plan.forward_1d_in_place(&mut data, 0, &mut work),
        Err(Buffer)
    );
    assert_eq!(
        plan.forward_in_place(&mut data[0][..5], &mut work),
        Err(Buffer)
    );
    let volume = Plan::complex(Shape::new([3, 1, 2]).unwrap()).unwrap();
    assert_eq!(
        volume.forward_1d_in_place(&mut data, 2, &mut work),
        Err(Kernel)
    );
    work.pop();
    assert_eq!(
        plan.forward_1d_in_place(&mut data, 2, &mut work),
        Err(Workspace)
    );
    assert_eq!(data, [[a; 6]]);
}

#[test]
fn preserving_inverse_uses_only_the_supplied_prefix() {
    for shape in [
        [1, 1, 7],
        [1, 64, 35],
        [32, 1, 34],
        [3, 7, 33],
        [64, 32, 31],
        [17, 33, 1],
        [2, 513, 8],
        [1, 512, 35],
        [512, 2, 17],
        [1024, 1, 5],
    ] {
        let [d, h, w] = shape;
        let x: Vec<_> = (0..d * h * w)
            .map(|i| ((i * 11 % 53) as f32 - 26.) / 31.)
            .collect();
        let p = Plan::real(Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap();
        let mut f = vec![C::default(); d * h * (w / 2 + 1)];
        p.forward_real_into(
            &x,
            &mut vec![0.; w],
            &mut vec![C::default(); p.forward_work_len()],
            &mut f,
        )
        .unwrap();
        let saved = f.clone();
        let guard = C::new(-29., 11.);
        let mut scratch = vec![guard; p.inverse_work_len() + 1];
        let mut staging = vec![guard; f.len() + 1];
        let mut dst = vec![99.; x.len()];
        assert_eq!(
            p.inverse_real_into(&f, &mut staging[..f.len() - 1], &mut scratch, &mut dst),
            Err(Workspace)
        );
        assert_eq!(
            p.inverse_real_into(
                &f,
                &mut staging,
                &mut scratch[..p.inverse_work_len() - 1],
                &mut dst
            ),
            Err(Workspace)
        );
        assert_eq!(
            p.inverse_real_into(&f[1..], &mut staging, &mut scratch, &mut dst),
            Err(Buffer)
        );
        assert!(staging.iter().chain(&scratch).all(|&v| v == guard));
        assert!(dst.iter().all(|&v| v == 99.));
        p.inverse_real_into(&f, &mut staging, &mut scratch, &mut dst)
            .unwrap();
        assert_eq!(f, saved);
        assert_eq!(staging[f.len()], guard);
        assert_eq!(scratch[p.inverse_work_len()], guard);
        assert!(dst.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-5));
        let mut reconstructed = vec![0.; x.len()];
        p.inverse_real_destructive_into(&mut f, &mut scratch, &mut reconstructed)
            .unwrap();
        assert_eq!(dst, reconstructed);
    }
}

#[test]
fn batched_axes_match_direct_phase_and_uneven_planes() {
    for n in [16usize, 32, 64, 128, 256, 511, 512, 513, 1024, 65, 521] {
        let p = Plan::complex_1d(n).unwrap();
        let mut work = vec![C::default(); p.forward_work_len().max(p.inverse_work_len())];
        for width in [1, 3, 4, 7, 8, 15, 16, 17, 19, 32, 33] {
            let mut x = vec![C::default(); n * width];
            for j in 0..width {
                x[((j * 17 + 3) % n) * width + j] = C::new(0.75, -0.5);
            }
            let mut a = x.clone();
            let mut slabs: Vec<_> = x.chunks(width * 7).map(<[_]>::to_vec).collect();
            p.forward_in_place(&mut a, &mut work).unwrap();
            p.forward_1d_in_place(&mut slabs, width, &mut work).unwrap();
            assert!(slabs.iter().flatten().eq(&a), "n={n} width={width}");
            for (i, &v) in a.iter().enumerate() {
                let phase = -std::f64::consts::TAU
                    * ((i / width) * (((i % width) * 17 + 3) % n) % n) as f64
                    / n as f64;
                near(
                    v,
                    C::new(0.75, -0.5) * C::new(phase.cos() as f32, phase.sin() as f32),
                );
            }
            p.inverse_1d_in_place(&mut slabs, width, &mut work).unwrap();
            for (&v, original) in slabs.iter().flatten().zip(x) {
                near(v, original);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn x86_axis_workspace_tracks_the_transfer_limit() {
    let mut planner = rustfft::FftPlanner::<f32>::new();
    for (n, lines) in [(256, 16), (511, 16), (512, 8), (513, 8), (1024, 8)] {
        let plan = Plan::complex_1d(n).unwrap();
        for inverse in [false, true] {
            let fft = if inverse {
                planner.plan_fft_inverse(n)
            } else {
                planner.plan_fft_forward(n)
            };
            let size = n * lines + fft.get_inplace_scratch_len();
            assert_eq!(
                if inverse {
                    plan.inverse_work_len()
                } else {
                    plan.forward_work_len()
                },
                size,
                "length {n}"
            );
            let guard = C::new(72., -43.);
            let mut work = vec![guard; size + 2];
            for width in [15, 16, 17] {
                let mut data = vec![C::new(1., -2.); n * width];
                let saved = data.clone();
                let mut blocks: Vec<_> = data.chunks_mut(13 * width).collect();
                assert_eq!(
                    if inverse {
                        plan.inverse_1d_in_place(&mut blocks, width, &mut work[1..size])
                    } else {
                        plan.forward_1d_in_place(&mut blocks, width, &mut work[1..size])
                    },
                    Err(Workspace)
                );
                assert_eq!(data, saved);
                if inverse {
                    plan.inverse_in_place(&mut data, &mut work[1..=size])
                } else {
                    plan.forward_in_place(&mut data, &mut work[1..=size])
                }
                .unwrap();
                assert_eq!((work[0], work[size + 1]), (guard, guard));
            }
        }
    }
}

#[test]
fn complex_preserving_and_in_place_inverse_agree() {
    for shape in [
        [1, 1, 7],
        [1, 32, 17],
        [64, 3, 19],
        [32, 64, 16],
        [5, 11, 33],
        [512, 1, 19],
        [1, 513, 31],
    ] {
        let p = Plan::complex(Shape::new(shape.map(|n| n as u64)).unwrap()).unwrap();
        let x: Vec<_> = (0..shape.iter().product())
            .map(|i: usize| C::new((i % 13) as f32 * 0.2, (i % 31) as f32 * 0.05))
            .collect();
        let mut data = x.clone();
        let mut work = vec![C::default(); p.forward_work_len().max(p.inverse_work_len())];
        p.forward_in_place(&mut data, &mut work).unwrap();
        let mut out = vec![C::default(); x.len()];
        p.inverse_into(&data, &mut work, &mut out).unwrap();
        p.inverse_in_place(&mut data, &mut work).unwrap();
        assert_eq!(out, data);
        for (v, want) in out.into_iter().zip(x) {
            near(v, want);
        }
    }
}

#[test]
fn apple_axis_scratch_is_bounded_and_respects_the_active_prefix() {
    for n in [64, 128, 256, 512] {
        let p = Plan::complex_1d(n).unwrap();
        let size = p.forward_work_len();
        #[cfg(all(
            feature = "cpu-dispatch",
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "neon"
        ))]
        if matches!(n, 256 | 512) {
            assert_eq!(size, 16 * n);
        } else {
            let fft = rustfft::FftPlanner::<f32>::new().plan_fft_forward(n);
            assert_eq!(size, 16 * n + fft.get_inplace_scratch_len());
        }
        let guard = C::new(-59., 17.);
        let mut work = vec![guard; size + 2];
        let width = 2049;
        let mut x = vec![C::default(); width * n + 2];
        x[0] = guard;
        x[width * n + 1] = guard;
        let active = &mut x[1..=width * n];
        for (i, r) in active.chunks_exact_mut(width).enumerate() {
            let v = C::new((i % 31) as f32 / 31., (i % 19) as f32 / 19. - 0.5);
            r.fill(v);
        }
        let first = active[0];
        assert_eq!(
            p.forward_in_place(active, &mut work[..size - 1]),
            Err(Workspace)
        );
        assert_eq!(active[0], first);
        let mut planes: Vec<_> = active.chunks_mut(width).collect();
        p.forward_1d_in_place(&mut planes, width, &mut work[1..=size])
            .unwrap();
        for (k, row) in active.chunks_exact(width).enumerate() {
            assert!(row.iter().all(|v| *v == row[0]));
            let (mut re, mut im) = (0., 0.);
            for t in 0..n {
                let v = C::new((t % 31) as f32 / 31., (t % 19) as f32 / 19. - 0.5);
                let (s, c) = (-std::f64::consts::TAU * (k * t) as f64 / n as f64).sin_cos();
                re += v.re as f64 * c - v.im as f64 * s;
                im += v.re as f64 * s + v.im as f64 * c;
            }
            near(row[0], C::new(re as f32, im as f32));
        }
        assert_eq!(
            (x[0], x[n * width + 1], work[0], work[size + 1]),
            (guard, guard, guard, guard)
        );
    }
}

#[cfg(all(
    feature = "cpu-dispatch",
    target_os = "macos",
    target_arch = "aarch64",
    target_feature = "neon"
))]
#[test]
fn apple_batch_reuses_reserved_lines_without_growing_volume_scratch() {
    for n in [256, 512] {
        let plan = Plan::complex_1d(n).unwrap();
        let guard = C::new(-59., 17.);
        let mut work = vec![guard; 16 * n + 1];
        for width in [1023, 1024, 1025, 2047, 2048, 2049] {
            let used = if width >= 1024 { 16 * n } else { 4 * n };
            let mut input = vec![C::default(); width * n];
            input[..width].fill(C::new(1., -2.));
            work.fill(guard);
            plan.forward_in_place(&mut input, &mut work).unwrap();
            assert!(input.iter().all(|&x| x == C::new(1., -2.)));
            assert_ne!(work[used - 1], guard, "{n} × {width}");
            assert!(work[used..].iter().all(|&x| x == guard));
            let volume = Plan::complex(Shape::new([1, n as u64, width as u64]).unwrap()).unwrap();
            let x = rustfft::FftPlanner::<f32>::new().plan_fft_forward(width);
            let xy = if width >= 2048 { 16 * n } else { 4 * n };
            assert_eq!(
                volume.forward_work_len(),
                xy.max(x.get_inplace_scratch_len())
                    .max(x.get_immutable_scratch_len())
            );
        }
    }
}

#[cfg(all(
    feature = "cpu-dispatch",
    target_os = "macos",
    target_arch = "aarch64",
    target_feature = "neon"
))]
#[test]
fn apple_independent_planes_and_dense_batches_match_across_staging_sizes() {
    for n in [256, 512] {
        let plan = Plan::complex_1d(n).unwrap();
        let guard = C::new(-59., 17.);
        let mut work = vec![guard; 16 * n + 1];
        for width in [255, 256, 257, 511, 1023] {
            let mut dense: Vec<_> = (0..width * n)
                .map(|i| C::new((i % 13) as f32, (i % 37) as f32 - 19.))
                .collect();
            let mut rows: Vec<_> = dense.chunks_exact(width).map(<[_]>::to_vec).collect();
            for inv in [false, true] {
                work.fill(guard);
                if inv {
                    plan.inverse_in_place(&mut dense, &mut work)
                } else {
                    plan.forward_in_place(&mut dense, &mut work)
                }
                .unwrap();
                assert!(work[4 * n..].iter().all(|&x| x == guard));
                if inv {
                    plan.inverse_1d_in_place(&mut rows, width, &mut work)
                } else {
                    plan.forward_1d_in_place(&mut rows, width, &mut work)
                }
                .unwrap();
                assert_eq!(work[16 * n], guard);
                assert_eq!(work[16 * n - 1] != guard, width >= 256);
                assert!(rows
                    .iter()
                    .flatten()
                    .zip(&dense)
                    .all(|(a, b)| a.re.to_bits() == b.re.to_bits()
                        && a.im.to_bits() == b.im.to_bits()));
            }
        }
    }
}

#[test]
fn destructive_forward_matches_preserving_and_validates_before_writes() {
    for w in [1, 2, 5, 16, 97, 128] {
        let shape = Shape::new([2, 3, w as u64]).unwrap();
        let p = Plan::real(shape).unwrap();
        let n = 6 * w;
        let k = 6 * (w / 2 + 1);
        let len = p.forward_work_len();
        let guard = C::new(73., -19.);
        let mut work = vec![guard; len + 2];
        let mut output = vec![guard; k + 2];
        let mut input: Vec<f32> = (0..n + 2).map(|i| (i % 31) as f32 - 7.).collect();
        let original = input.clone();
        let complex = Plan::complex(shape).unwrap();
        for (plan, active, scratch, bins, error) in [
            (&complex, n, len, k, Kernel),
            (&p, n - 1, len, k, Buffer),
            (&p, n, len, k - 1, Buffer),
            (&p, n, len - 1, k, Workspace),
        ] {
            assert_eq!(
                plan.forward_real_destructive_into(
                    &mut input[1..=active],
                    &mut work[1..1 + scratch],
                    &mut output[1..=bins]
                ),
                Err(error)
            );
            assert_eq!(input, original);
            assert!(work.iter().chain(&output).all(|&x| x == guard));
        }
        let mut expected = vec![C::default(); k];
        p.forward_real_into(
            &input[1..=n],
            &mut vec![0.; w],
            &mut work[1..=len],
            &mut expected,
        )
        .unwrap();
        work.fill(guard);
        p.forward_real_destructive_into(&mut input[1..=n], &mut work[1..], &mut output[1..=k])
            .unwrap();
        for (got, want) in output[1..=k].iter().zip(expected) {
            assert_eq!(
                [got.re.to_bits(), got.im.to_bits()],
                [want.re.to_bits(), want.im.to_bits()]
            );
        }
        assert_eq!([input[0], input[n + 1]], [original[0], original[n + 1]]);
        assert_eq!(
            [output[0], output[k + 1], work[0], work[len + 1]],
            [guard; 4]
        );
    }
}
