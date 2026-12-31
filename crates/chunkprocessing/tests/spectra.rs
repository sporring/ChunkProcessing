#[path = "../../../tests/support/fft_reference.rs"]
mod fft_reference;
use chunkprocessing::Shape;
use chunkprocessing::{
    fft::{self, component_into, conjugate_into, shift_into, Complex32, Component},
    types::{complex_from_cartesian_into, complex_from_polar_into},
    ImageError, View, ViewMut,
};
use fft_reference::FftPlan;
use std::f64::consts::TAU;
fn close(x: f32, y: f64) {
    assert!(
        (f64::from(x) - y).abs() <= 1e-5 * (1. + y.abs()),
        "{x} vs {y}"
    )
}
#[test]
fn dft_and_packing() {
    for ([d, h, w], batch) in [
        ([1, 1, 1], 1),
        ([5, 2, 3], 3),
        ([3, 5, 4], 5),
        ([4, 4, 8], 2),
        ([2, 3, 7], 1),
    ] {
        let mut plan =
            FftPlan::new(Shape::new([d as u64, h as u64, w as u64]).unwrap(), batch).unwrap();
        let a: Vec<_> = (0..d * h * w).map(|i| (i * 13 % 19) as f32 / 19.).collect();
        let mut full = vec![[0.; 2]; a.len()];
        let mut packed = vec![[0.; 2]; d * h * (w / 2 + 1)];
        plan.forward_into(&a, &mut full).unwrap();
        plan.forward_real_into(&a, &mut packed).unwrap();
        for start in (0..d).step_by(batch) {
            let b = batch.min(d - start);
            for z in 0..b {
                for y in 0..h {
                    for x in 0..w {
                        let mut expected = [0.; 2];
                        for k in 0..b {
                            for j in 0..h {
                                for i in 0..w {
                                    let phase = -TAU
                                        * ((x * i) as f64 / w as f64
                                            + (y * j) as f64 / h as f64
                                            + (z * k) as f64 / b as f64);
                                    let value = f64::from(a[((start + k) * h + j) * w + i]);
                                    expected[0] += value * phase.cos();
                                    expected[1] += value * phase.sin();
                                }
                            }
                        }
                        for c in 0..2 {
                            close(full[((start + z) * h + y) * w + x][c], expected[c]);
                            if x <= w / 2 {
                                close(
                                    packed[((start + z) * h + y) * (w / 2 + 1) + x][c],
                                    expected[c],
                                );
                            }
                        }
                    }
                }
            }
        }
        let mut dst = vec![0.; a.len()];
        plan.inverse_into(&mut full, &mut dst).unwrap();
        for (&x, &y) in dst.iter().zip(&a) {
            close(x, y.into())
        }
        dst.fill(99.);
        plan.inverse_real_into(&mut packed, &mut dst).unwrap();
        for (&x, &y) in dst.iter().zip(&a) {
            close(x, y.into())
        }
    }
}
#[test]
fn shift_and_validation() {
    let a = std::array::from_fn::<_, 5, _>(|i| Complex32::new(i as f32, -(i as f32)));
    let mut shifted = [Complex32::default(); 5];
    shift_into(
        View::new(&a, Shape::new([5, 1, 1]).unwrap()).unwrap(),
        ViewMut::new(&mut shifted, Shape::new([5, 1, 1]).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(shifted, [a[3], a[4], a[0], a[1], a[2]]);
    let mut b = shifted.map(|v| [v.re, v.im]);
    assert!(FftPlan::new(Shape::new([5, 1, 1]).unwrap(), 0).is_err());
    let mut plan = FftPlan::new(Shape::new([5, 1, 1]).unwrap(), 3).unwrap();
    assert_eq!(plan.forward_into(&[1.; 4], &mut b), Err(ImageError::Buffer));
    assert_eq!(b[0], [3., -3.]);
    plan.forward_into(&[1.; 5], &mut b).unwrap();
    for (&pair, v) in b.iter().zip([3., 0., 0., 2., 0.]) {
        close(pair[0], v);
        close(pair[1], 0.)
    }
    plan.transform_in_place(&mut b, true).unwrap();
    for pair in b {
        close(pair[0], 1.);
        close(pair[1], 0.)
    }
}

#[test]
fn polar_and_cartesian() {
    let mut pairs = [Complex32::default(); 2];
    let mut out = [0.; 2];
    complex_from_cartesian_into(&[3., -1.], &[4., -0.], &mut pairs).unwrap();
    component_into(&pairs, Component::Magnitude, &mut out).unwrap();
    assert_eq!(out, [5., 1.]);
    component_into(&pairs, Component::Phase, &mut out).unwrap();
    assert_eq!(out[1], -std::f32::consts::PI);
    let mut flipped = [Complex32::default(); 2];
    conjugate_into(&pairs, &mut flipped).unwrap();
    assert_eq!(flipped[0], Complex32::new(3., -4.));
    complex_from_polar_into(&[2.], &[std::f64::consts::FRAC_PI_2], &mut pairs[..1]).unwrap();
    close(pairs[0].re, 0.);
    close(pairs[0].im, 2.);
}

#[test]
fn complex_storage_uses_adjacent_real_and_imaginary_samples() {
    use chunkprocessing::types;
    let pair: types::Complex<f32> = types::Complex32::new(3., -4.);
    let wide: fft::Complex<f64> = types::Complex64::new(3., -4.);
    assert_eq!(wide, fft::Complex64::new(3., -4.));
    let mut output = [fft::Complex32::default()];
    conjugate_into(&[pair], &mut output).unwrap();
    assert_eq!(output, [pair.conj()]);
    assert_eq!(size_of::<types::Complex32>(), 8);
    assert_eq!(align_of::<types::Complex32>(), 4);
    assert_eq!(std::mem::offset_of!(types::Complex32, re), 0);
    assert_eq!(std::mem::offset_of!(types::Complex32, im), 4);
    assert_eq!(size_of::<types::Complex64>(), 16);
    #[cfg(feature = "fft")]
    {
        let native: &mut [rustfft::num_complex::Complex32] = &mut output;
        let mut row = [0.; 1];
        let plan = fft::Plan::real(Shape::new([1; 3]).unwrap()).unwrap();
        let mut work = vec![fft::Complex32::default(); plan.forward_work_len()];
        plan.forward_real_into(&[3.], &mut row, &mut work, native)
            .unwrap();
        assert_eq!(output, [fft::Complex32::new(3., 0.)]);
    }
}

#[test]
fn complex_constructors_validate_both_channels_before_writing() {
    let mut dst = [Complex32::new(7., -1.); 2];
    let channels = [1., 2.];
    for construct in [complex_from_cartesian_into, complex_from_polar_into] {
        construct(&[], &[], &mut []).unwrap();
        for (a, b) in [(1, 2), (2, 1), (1, 1)] {
            assert_eq!(
                construct(&channels[..a], &channels[..b], &mut dst),
                Err(ImageError::Buffer)
            );
            assert_eq!(dst, [Complex32::new(7., -1.); 2]);
        }
    }
}
