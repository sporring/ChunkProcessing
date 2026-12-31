// Forward and inverse diagnostic. The runner inserts the production gather function.
use realfft::RealFftPlanner;
use rustfft::{num_complex::Complex32 as C, Fft, FftPlanner};
use std::time::Instant;

include!("gather.rs");

// Test fixed-width transfers without changing the order of the FFTs.
// The final partial group follows the same line order.
fn fixed<const G: usize>(
    data: &mut [C],
    width: usize,
    fft: &dyn Fft<f32>,
    inverse: bool,
    work: &mut [C],
) {
    let len = fft.len();
    let scale = 1.0 / len as f32;
    assert_eq!(data.len(), width * len);
    let (lines, scratch) = work.split_at_mut(len * G);
    for start in (0..width - width % G).step_by(G) {
        for (i, row) in data.chunks_exact(width).enumerate() {
            let group = &row[start..start + G];
            for j in 0..G {
                lines[j * len + i] = group[j];
            }
        }
        fft.process_with_scratch(lines, scratch);
        for (i, row) in data.chunks_exact_mut(width).enumerate() {
            let group = &mut row[start..start + G];
            for j in 0..G {
                let v = lines[j * len + i];
                group[j] = if inverse { v * scale } else { v };
            }
        }
    }
    for start in width - width % G..width {
        let line = &mut lines[..len];
        for (v, row) in line.iter_mut().zip(data.chunks_exact(width)) {
            *v = row[start];
        }
        fft.process_with_scratch(line, scratch);
        for (v, row) in line.iter().zip(data.chunks_exact_mut(width)) {
            row[start] = if inverse { *v * scale } else { *v };
        }
    }
}

fn production(mut data: &mut [C], width: usize, fft: &dyn Fft<f32>, inverse: bool, work: &mut [C]) {
    gather(std::slice::from_mut(&mut data), width, fft, inverse, work)
}

type Pass = fn(&mut [C], usize, &dyn Fft<f32>, bool, &mut [C]);
fn main() {
    let rep: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let passes: [(&str, usize, Pass); 4] = [
        ("production", GROUP, production),
        ("fixed4", 4, fixed::<4>),
        ("fixed8", 8, fixed::<8>),
        ("fixed16", 16, fixed::<16>),
    ];
    for n in [256usize, 512] {
        let input: Vec<_> = (0..n * n * n)
            .map(|i| ((71 * (i / (n * n)) + 137 * (i % (n * n))) % 503) as f32 / 503.0 - 0.5)
            .collect();
        let k = n / 2 + 1;
        let mut f = vec![C::default(); n * n * k];
        let mut row = vec![0.0; n];
        let mut reference = Vec::new();
        let r = RealFftPlanner::new().plan_fft_forward(n);
        let c = FftPlanner::new().plan_fft_forward(n);
        let inv = FftPlanner::new().plan_fft_inverse(n);
        let b = RealFftPlanner::new().plan_fft_inverse(n);
        let mut spectrum = f.clone();
        let mut output = vec![0.0; input.len()];
        let mut expected = Vec::new();
        let scratch = |g: usize| {
            r.get_scratch_len().max(b.get_scratch_len()).max(
                g * n
                    + c.get_inplace_scratch_len()
                        .max(inv.get_inplace_scratch_len()),
            )
        };
        let mut work = vec![C::default(); scratch(16)];
        for visit in 0..5 {
            for order in 0..passes.len() {
                let idx = if visit == 0 {
                    order
                } else {
                    (order + rep + visit) % passes.len()
                };
                let (name, g, pass) = passes[idx];
                let w = &mut work[..scratch(g)];
                let t = Instant::now();
                for (s, d) in input.chunks_exact(n).zip(f.chunks_exact_mut(k)) {
                    row.copy_from_slice(s);
                    r.process_with_scratch(&mut row, d, w).unwrap();
                }
                let x = t.elapsed();
                for p in f.chunks_exact_mut(n * k) {
                    pass(p, k, &*c, false, w);
                }
                let xy = t.elapsed();
                pass(&mut f, n * k, &*c, false, w);
                let xyz = t.elapsed();
                let t = Instant::now();
                spectrum.copy_from_slice(&f);
                let copy = t.elapsed();
                pass(&mut spectrum, n * k, &*inv, true, w);
                let iz = t.elapsed();
                for p in spectrum.chunks_exact_mut(n * k) {
                    pass(p, k, &*inv, true, w);
                }
                let izy = t.elapsed();
                let scale = 1. / n as f32;
                for (s, d) in spectrum.chunks_exact_mut(k).zip(output.chunks_exact_mut(n)) {
                    s[0].im = 0.;
                    s[k - 1].im = 0.;
                    b.process_with_scratch(s, d, w).unwrap();
                    for v in d {
                        *v *= scale;
                    }
                }
                let inverse = t.elapsed();
                if reference.is_empty() {
                    let mut diff = 0.0;
                    let mut norm = 0.0;
                    for (&a, &b) in input.iter().zip(&output) {
                        diff += (a as f64 - b as f64).powi(2);
                        norm += (a as f64).powi(2);
                    }
                    assert!((diff / norm).sqrt() < 2e-5);
                    expected = output.clone();
                    reference = f.clone();
                }
                assert!(f
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.re.to_bits() == b.re.to_bits()
                        && a.im.to_bits() == b.im.to_bits()));
                assert!(output
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                // Control: equal count of contiguous complex FFTs; not a volume transform.
                let t = Instant::now();
                c.process_with_scratch(&mut f, w);
                std::hint::black_box(&f);
                let contiguous = t.elapsed();
                println!(
                    "{n},{rep},{visit},{order},{name},{},{},{},{},{},{},{},{},{},{},{},exact",
                    x.as_nanos(),
                    (xy - x).as_nanos(),
                    (xyz - xy).as_nanos(),
                    xyz.as_nanos(),
                    copy.as_nanos(),
                    (iz - copy).as_nanos(),
                    (izy - iz).as_nanos(),
                    (inverse - izy).as_nanos(),
                    inverse.as_nanos(),
                    contiguous.as_nanos(),
                    w.len() * 8 + n * 4
                );
            }
        }
    }
}
