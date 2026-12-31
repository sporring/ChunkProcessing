//! Single-worker CPU probe. The host driver compares separate release builds.
#[path = "../../tests/support/allocations.rs"]
mod allocations;
mod fft;
mod inputs;
use chunkprocessing::{
    maximum_windowed_into, statistics::Statistics, BinaryView, BinaryViewMut,
    Comparison::GreaterOrEqual, PlaneWindow, Shape, View, ViewMut, Window,
};
use inputs::data;
use std::{hint::black_box, time::Instant};

fn features() {
    macro_rules! report {
        ($detect:ident, $($feature:tt),*) => {$(
            println!("{} {} {}", $feature, cfg!(target_feature = $feature), $detect!($feature));
        )*};
    }
    #[cfg(target_arch = "x86_64")]
    report!(
        is_x86_feature_detected,
        "sse2",
        "sse4.1",
        "popcnt",
        "avx",
        "avx2",
        "fma",
        "avx512f",
        "avx512bw",
        "avx512vpopcntdq"
    );
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::is_aarch64_feature_detected;
        report!(
            is_aarch64_feature_detected,
            "neon",
            "dotprod",
            "i8mm",
            "fp16",
            "sve",
            "sve2"
        );
    }
}

trait Bits: Copy + Default {
    fn bits(self) -> u64;
}
macro_rules! bits {
    ($($t:ty),*) => {$(
        impl Bits for $t {fn bits(self) -> u64 {u64::from(self)}}
    )*}
}
bits!(u8, u16, u64);
impl Bits for f32 {
    fn bits(self) -> u64 {
        self.to_bits().into()
    }
}

fn measure<T: Bits>(
    case: &str,
    [d, h, w]: [usize; 3],
    scratch: usize,
    samples: usize,
    expected: &[T],
    mut run: impl FnMut(&mut [T]),
) {
    let mut dst = vec![T::default(); expected.len()];
    let mut calls = 1;
    for visit in 0..samples + 2 {
        let phase = match visit {
            0 => "first",
            1 => "warmup",
            _ => "sample",
        };
        let begin = allocations::count();
        let start = Instant::now();
        for _ in 0..calls {
            run(black_box(&mut dst));
            black_box(&dst);
        }
        let ns = start.elapsed().as_nanos().max(1);
        let alloc = allocations::count() - begin;
        assert_eq!(alloc, 0, "{case} allocated");
        let mut fingerprint = 0u64;
        for (i, (&value, &reference)) in dst.iter().zip(expected).enumerate() {
            assert_eq!(value.bits(), reference.bits(), "{case} at {i}");
            fingerprint = fingerprint.rotate_left(9).wrapping_add(value.bits());
        }
        println!("{case},{d},{h},{w},{scratch},{phase},{ns},{calls},{alloc},{fingerprint:016x},");
        // Aim for 2 ms batches. Calibrate once after the warm-up.
        if visit == 1 {
            calls = (2_000_000 / ns).clamp(1, 10_000);
        }
    }
}

// Same validated words as packed_count. Isolate independent accumulators
// from AVX2 targeting in the shipping profile.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn count_four(words: &[u64]) -> u64 {
    let (blocks, tail) = words.as_chunks::<4>();
    let mut sums = [0u64; 4];
    for block in blocks {
        for i in 0..4 {
            sums[i] += u64::from(block[i].count_ones());
        }
    }
    sums.iter().sum::<u64>() + tail.iter().map(|v| u64::from(v.count_ones())).sum::<u64>()
}

fn linear(h: usize, w: usize, samples: usize, bandwidth_only: bool) {
    let shape = [1, h, w];
    let x = data(h * w);
    measure("copy_u16", shape, 0, samples, &x, |d| {
        d.copy_from_slice(black_box(&x))
    });
    let expected: Vec<_> = x.iter().map(|&v| u8::from(v >= 32768)).collect();
    measure("threshold_u16", shape, 0, samples, &expected, |d| {
        View::new(black_box(&x), Shape::new([x.len() as u64]).unwrap())
            .unwrap()
            .compare_into(
                32768,
                GreaterOrEqual,
                ViewMut::new(d, Shape::new([x.len() as u64]).unwrap()).unwrap(),
            )
            .unwrap()
    });
    if bandwidth_only {
        return;
    }
    let count = expected.iter().map(|&v| u64::from(v)).sum::<u64>();
    let mask_shape = Shape::new(shape.map(|n| n as u64)).unwrap();
    let mut bytes = vec![0u8; x.len()];
    measure(
        "byte_threshold_count",
        shape,
        bytes.len(),
        samples,
        &[count],
        |d| {
            View::new(black_box(&x), Shape::new([x.len() as u64]).unwrap())
                .unwrap()
                .compare_into(
                    32768,
                    GreaterOrEqual,
                    ViewMut::new(&mut bytes, Shape::new([x.len() as u64]).unwrap()).unwrap(),
                )
                .unwrap();
            d[0] = BinaryView::bytes(&bytes, mask_shape).unwrap().count();
        },
    );
    assert_eq!(bytes, expected);
    // Isolate reductions on already validated masks from creation and padding checks.
    let mask = BinaryView::bytes(&bytes, mask_shape).unwrap();
    measure("byte_count", shape, 0, samples, &[count], |d| {
        d[0] = black_box(mask).count()
    });
    drop(bytes);
    let mut words = vec![0u64; h * w.div_ceil(64)];
    measure(
        "packed_threshold_count",
        shape,
        words.len() * 8,
        samples,
        &[count],
        |d| {
            View::new(black_box(&x), mask_shape)
                .unwrap()
                .compare_into(
                    32768,
                    GreaterOrEqual,
                    BinaryViewMut::packed(&mut words, mask_shape).unwrap(),
                )
                .unwrap();
            d[0] = BinaryView::packed(&words, mask_shape).unwrap().count();
        },
    );
    for (&word, chunk) in words
        .iter()
        .zip(expected.chunks_exact(w).flat_map(|row| row.chunks(64)))
    {
        assert_eq!(
            word,
            chunk
                .iter()
                .enumerate()
                .fold(0u64, |b, (i, &v)| b | (u64::from(v) << i))
        );
    }
    let mask = BinaryView::packed(&words, mask_shape).unwrap();
    measure("packed_count", shape, 0, samples, &[count], |d| {
        d[0] = black_box(mask).count()
    });
    #[cfg(target_arch = "x86_64")]
    if std::env::args().any(|a| a == "--image-trials") {
        assert!(is_x86_feature_detected!("popcnt"));
        measure("packed_count4", shape, 0, samples, &[count], |d| {
            // SAFETY: checked POPCNT before entering the timed loop.
            d[0] = unsafe { count_four(black_box(words.as_slice())) }
        });
    }
    let clipped: Vec<_> = x.iter().map(|&v| v.min(255) as u8).collect();
    measure("saturate_u16_u8", shape, 0, samples, &clipped, |d| {
        View::new(black_box(&x), mask_shape)
            .unwrap()
            .saturating_cast_into(ViewMut::new(d, mask_shape).unwrap())
            .unwrap()
    });
    let scaled: Vec<_> = x
        .iter()
        .map(|&v| ((v as f32) * 0.125).round_ties_even().min(255.) as u8)
        .collect();
    measure("stretch_u16_u8", shape, 0, samples, &scaled, |d| {
        View::new(black_box(&x), mask_shape).unwrap().stretch_into([0.,2048.],[0.,256.],ViewMut::new(d,mask_shape).unwrap()).unwrap()
    });
    if x.len() <= 1 << 20 {
        let a: Vec<_> = x.iter().map(|&v| v as u8).collect();
        let n = a.len() as u64;
        let sum = a.iter().map(|&v| v as u64).sum::<u64>();
        let sq = a.iter().map(|&v| (v as u64).pow(2)).sum::<u64>();
        let variance = (n * sq - sum * sum) as f64 / n as f64 / (n - 1) as f64;
        let oracle = [
            n,
            *a.iter().min().unwrap() as u64,
            *a.iter().max().unwrap() as u64,
            sum,
            (sum as f64 / n as f64).to_bits(),
            variance.to_bits(),
        ];
        measure("stats_u8", shape, 0, samples, &oracle, |d| {
            let s = Statistics::of(black_box(&a));
            d.copy_from_slice(&[
                s.count,
                s.min as u64,
                s.max as u64,
                s.sum as u64,
                s.mean.to_bits(),
                s.variance().to_bits(),
            ]);
        });
    }
}

fn spatial(h: usize, w: usize, samples: usize) {
    let dims = [5, h, w];
    let shape = dims.map(|n| n as u64);
    let x = data(5 * h * w);
    let owners: Vec<_> = x.chunks_exact(h * w).map(<[u16]>::to_vec).collect();
    let planes: Vec<_> = owners
        .iter()
        .enumerate()
        .map(|(z, p)| {
            View::new(p, Shape::new([1, h as u64, w as u64]).unwrap())
                .unwrap()
                .at([z as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let mut expected = vec![0u16; x.len()];
    for (i, v) in expected.iter_mut().enumerate() {
        let (z, y, col) = (i / (w * h), i / w % h, i % w);
        for k in z.saturating_sub(1)..=(z + 1).min(4) {
            for j in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                let base = (k * h + j) * w;
                for &u in &x[base + col.saturating_sub(1)..=base + (col + 1).min(w - 1)] {
                    *v = (*v).max(u);
                }
            }
        }
    }
    for (name, src) in [
        (
            "maximum_dense",
            Window::whole(&x, Shape::new(shape).unwrap()).unwrap(),
        ),
        (
            "maximum_planes",
            Window::slabs(Shape::new(shape).unwrap(), 0, &planes).unwrap(),
        ),
    ] {
        measure(name, dims, 0, samples, &expected, |d| {
            maximum_windowed_into(
                black_box(src),
                [true; 3],
                ViewMut::new(d, Shape::new(shape).unwrap()).unwrap(),
            )
            .unwrap()
        });
    }
    axis_passes(h, w, samples, &x, false);
}

fn axis_passes(h: usize, w: usize, samples: usize, x: &[u16], sweep: bool) {
    // Reuse the original generator's central plane, including its offset.
    let a: Vec<_> = x[2 * h * w..3 * h * w]
        .iter()
        .map(|&v| f32::from(v) / 71. - 300.)
        .collect();
    let center = [a.as_slice()];
    let src = PlaneWindow::new(Shape::new([5, h as u64, w as u64]).unwrap(), 2, &center).unwrap();
    let taps = [0.1f32, -0.23, 0.07, 0.31, 0.43];
    for (name, taps) in [
        ("axis_fma_f32", taps.as_slice()),
        ("axis3_fma_f32", &taps[1..4]),
    ] {
        let r = taps.len() / 2;
        let oracle: Vec<_> = (0..h * w)
            .map(|i| {
                let mut sum = 0f32;
                for (j, &k) in taps.iter().rev().enumerate() {
                    let col = i % w + j;
                    if (r..w + r).contains(&col) {
                        sum = a[i + j - r].mul_add(k, sum);
                    }
                }
                sum
            })
            .collect();
        measure(name, [1, h, w], 0, samples, &oracle, |d| {
            chunkprocessing::convolve_axis_plane_into(
                black_box(src),
                2,
                chunkprocessing::Axis::X,
                black_box(taps),
                d,
            )
            .unwrap()
        });
        if sweep {
            break;
        }
    }
}

fn sweep(samples: usize) {
    for w in [
        127, 128, 129, 132, 255, 256, 257, 260, 511, 512, 513, 516, 1023, 1024, 1025, 1028,
    ] {
        let h = 32768 / w;
        axis_passes(h, w, samples, &data(3 * h * w), true);
    }
    for h in [
        2, 4, 8, 16, 32, 48, 64, 96, 128, 256, 384, 512, 768, 1024, 1536, 2048, 4096,
    ] {
        // Skip duplicates of the standard linear cases and width controls.
        if h != 512 {
            linear(h, 1024, samples, true);
        }
        if h != 32 {
            axis_passes(h, 1024, samples, &data(3 * h * 1024), true);
        }
    }
}

// A common full-sort oracle for two algorithms. Every UInt16 value, including
// exterior zero, has an exact Float32 representation with identical rank.
fn medians(h: usize, w: usize, samples: usize) {
    use chunkprocessing::median::{median_plane_into, median_preferred_scratch_len};
    let dims = [5, h, w];
    let shape = Shape::new(dims.map(|n| n as u64)).unwrap();
    let x = data(5 * h * w);
    let owners: Vec<_> = x.chunks_exact(h * w).map(<[u16]>::to_vec).collect();
    let floats: Vec<Vec<_>> = owners
        .iter()
        .map(|p| p.iter().copied().map(f32::from).collect())
        .collect();
    let mut expected = vec![0u16; h * w];
    for (i, d) in expected.iter_mut().enumerate() {
        let (y, col) = (i / w, i % w);
        let mut votes = [0u16; 125];
        let mut n = 0;
        for plane in &owners {
            for j in y.saturating_sub(2)..=(y + 2).min(h - 1) {
                for k in col.saturating_sub(2)..=(col + 2).min(w - 1) {
                    votes[n] = plane[j * w + k];
                    n += 1;
                }
            }
        }
        votes.sort_unstable();
        *d = votes[62];
    }
    let src =
        PlaneWindow::from_owners(Shape::new(dims.map(|n| n as u64)).unwrap(), 0, &owners).unwrap();
    let mut scratch = vec![0u16; median_preferred_scratch_len::<u16>(shape, 2).unwrap()];
    measure(
        "median5_u16",
        [1, h, w],
        scratch.len() * 2,
        samples,
        &expected,
        |d| {
            median_plane_into(
                black_box(src),
                2,
                2,
                &mut scratch,
                ViewMut::new(d, Shape::new([h as u64, w as u64]).unwrap()).unwrap(),
            )
            .unwrap()
        },
    );
    let src =
        PlaneWindow::from_owners(Shape::new(dims.map(|n| n as u64)).unwrap(), 0, &floats).unwrap();
    let expected: Vec<_> = expected.into_iter().map(f32::from).collect();
    let mut scratch = vec![0f32; median_preferred_scratch_len::<f32>(shape, 2).unwrap()];
    measure(
        "median5_f32",
        [1, h, w],
        scratch.len() * 4,
        samples,
        &expected,
        |d| {
            median_plane_into(
                black_box(src),
                2,
                2,
                &mut scratch,
                ViewMut::new(d, Shape::new([h as u64, w as u64]).unwrap()).unwrap(),
            )
            .unwrap()
        },
    );
}

fn main() {
    let arg = std::env::args().nth(1);
    if arg.as_deref() == Some("--features") {
        features();
        return;
    }
    let quick = std::env::args().any(|a| a == "--quick");
    let samples = if quick { 3 } else { 7 };
    println!(
        "case,depth,height,width,scratch_bytes,phase,elapsed_ns,calls,allocations,fingerprint,relative_l2"
    );
    let sweep_fft = std::env::args().any(|a| a == "--sweep");
    if std::env::args().any(|a| a == "--fft-only") {
        fft::run(quick, sweep_fft, samples);
        return;
    }
    linear(32, 257, samples, false);
    spatial(32, 257, samples);
    medians(32, 257, samples);
    if !quick {
        linear(512, 1024, samples, false);
        spatial(256, 512, samples);
        medians(128, 128, samples);
        linear(2048, 4096, samples, false);
    }
    if sweep_fft {
        if quick {
            axis_passes(32, 1024, samples, &data(3 * 32 * 1024), true);
        } else {
            sweep(samples);
        }
    }
    fft::run(quick, sweep_fft, samples);
}
