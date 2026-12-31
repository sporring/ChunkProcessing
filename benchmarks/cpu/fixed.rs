//! Linked by isolate.py against four independently compiled Rust libraries.
#[path = "../../tests/support/allocations.rs"]
mod allocations;
mod inputs;

use inputs::data;
use shipping::fft::Complex32 as C;
use std::{hint::black_box, time::Instant};

struct Run {
    launch: usize,
    samples: usize,
}

fn residue<T>(v: &[T]) -> usize {
    v.as_ptr() as usize % 4096
}

fn hash(values: impl Iterator<Item = u64>) -> u64 {
    values.fold(0, |h, x| h.rotate_left(9).wrapping_add(x))
}

fn timed<T, W>(
    dst: &mut [T],
    work: &mut [W],
    calls: u128,
    op: &mut impl FnMut(&mut [T], &mut [W]),
) -> u128 {
    let before = allocations::count();
    let start = Instant::now();
    for _ in 0..calls {
        op(black_box(dst), black_box(work));
        black_box(&dst);
    }
    let elapsed = start.elapsed().as_nanos().max(1);
    assert_eq!(allocations::count(), before, "timed allocation");
    elapsed
}

impl Run {
    // All buffers including the in-place FFT workspace are borrowed by both
    // calls. Candidate selection and verification stay outside the timer.
    #[allow(clippy::too_many_arguments)]
    fn pair<T: Copy + PartialEq, W>(
        &self,
        candidate: &str,
        case: &str,
        [d, h, w]: [usize; 3],
        offset: usize,
        inputs: &str,
        dst: &mut [T],
        work: &mut [W],
        reset: impl Fn(&mut [T], &mut [W]),
        check: impl Fn(&[T], &[W]) -> u64,
        mut ordinary: impl FnMut(&mut [T], &mut [W]),
        mut changed: impl FnMut(&mut [T], &mut [W]),
    ) {
        let scratch = size_of_val(work);
        let mut reference = dst.to_vec();
        let mut calls = 1;
        for visit in 0..self.samples + 2 {
            let phase = ["first", "warmup", "sample"][visit.min(2)];
            let mut longest = 0;
            for position in 0..2 {
                let trial = (self.launch - 1 + visit + position) % 2 == 1;
                let profile = if trial { candidate } else { "shipping" };
                reset(dst, work);
                let elapsed = if trial {
                    timed(dst, work, calls, &mut changed)
                } else {
                    timed(dst, work, calls, &mut ordinary)
                };
                longest = longest.max(elapsed);
                if visit == 0 && position == 0 {
                    reference.copy_from_slice(dst);
                } else {
                    assert!(dst == reference, "{candidate} {case} output mismatch");
                }
                // The driver also matches every fingerprint to the separate
                // process that validated against the independent oracle.
                let fingerprint = check(dst, work);
                let (out, aux) = (residue(dst), residue(work));
                println!("{candidate},{case},{d},{h},{w},{offset},{profile},{visit},{position},{inputs}:{out}:{aux},{scratch},{phase},{elapsed},{calls},0,{fingerprint:016x}");
            }
            if visit == 1 && !case.starts_with("fft_") {
                calls = (2_000_000 / longest).clamp(1, 10_000);
            }
        }
    }

    fn spatial(&self, h: usize, w: usize, offset: usize) {
        let dims = [5, h, w];
        let shape = dims.map(|n| n as u64);
        let mut storage = vec![0; 5 * h * w + offset];
        let x = &mut storage[offset..];
        x.copy_from_slice(&data(x.len()));
        let owners: Vec<_> = x
            .chunks_exact(h * w)
            .map(|p| {
                let mut v = vec![0; p.len() + offset];
                v[offset..].copy_from_slice(p);
                v
            })
            .collect();
        macro_rules! windows {
            ($lib:ident, $views:ident) => {
                [
                    $lib::Window::whole(x, $lib::Shape::new(shape).unwrap()).unwrap(),
                    $lib::Window::slabs($lib::Shape::new(shape).unwrap(), 0, &$views).unwrap(),
                ]
            };
        }
        macro_rules! views {
            ($lib:ident) => {
                owners
                    .iter()
                    .enumerate()
                    .map(|(z, p)| {
                        $lib::View::new(
                            &p[offset..],
                            $lib::Shape::new([1, h as u64, w as u64]).unwrap(),
                        )
                        .unwrap()
                        .at([z as u64, 0, 0])
                        .unwrap()
                    })
                    .collect::<Vec<_>>()
            };
        }
        let a = views!(shipping);
        let b = views!(maximum);
        let mut out = vec![0u16; x.len() + offset];
        let planes = owners
            .iter()
            .map(|p| residue(&p[offset..]).to_string())
            .collect::<Vec<_>>()
            .join(":");
        for ((baseline, trial), (case, layout)) in windows!(shipping, a)
            .into_iter()
            .zip(windows!(maximum, b))
            .zip([
                ("maximum_dense", residue(x).to_string()),
                ("maximum_planes", planes),
            ])
        {
            self.pair(
                "maximum",
                case,
                dims,
                offset,
                &layout,
                &mut out[offset..],
                &mut [] as &mut [u8],
                |dst, _| dst.fill(0),
                |dst, _| hash(dst.iter().copied().map(u64::from)),
                |dst, _| {
                    shipping::maximum_windowed_into(
                        black_box(baseline),
                        [true; 3],
                        shipping::ViewMut::new(dst, shipping::Shape::new(shape).unwrap()).unwrap(),
                    )
                    .unwrap()
                },
                |dst, _| {
                    maximum::maximum_windowed_into(
                        black_box(trial),
                        [true; 3],
                        maximum::ViewMut::new(dst, maximum::Shape::new(shape).unwrap()).unwrap(),
                    )
                    .unwrap()
                },
            );
        }
        let mut input = vec![0f32; offset];
        input.extend(
            x[2 * h * w..3 * h * w]
                .iter()
                .map(|&v| f32::from(v) / 71. - 300.),
        );
        let src = &input[offset..];
        let table = [src];
        let a = shipping::PlaneWindow::new(
            shipping::Shape::new(dims.map(|n| n as u64)).unwrap(),
            2,
            &table,
        )
        .unwrap();
        let b =
            axis::PlaneWindow::new(axis::Shape::new(dims.map(|n| n as u64)).unwrap(), 2, &table)
                .unwrap();
        let taps = [0.1f32, -0.23, 0.07, 0.31, 0.43];
        let mut dst = vec![0f32; h * w + offset];
        self.pair(
            "axis",
            "axis_fma_f32",
            [1, h, w],
            offset,
            &residue(src).to_string(),
            &mut dst[offset..],
            &mut [] as &mut [u8],
            |dst, _| dst.fill(f32::NAN),
            |dst, _| hash(dst.iter().map(|x| u64::from(x.to_bits()))),
            |dst, _| {
                shipping::convolve_axis_plane_into(
                    black_box(a),
                    2,
                    shipping::Axis::X,
                    black_box(&taps),
                    dst,
                )
                .unwrap()
            },
            |dst, _| {
                axis::convolve_axis_plane_into(
                    black_box(b),
                    2,
                    axis::Axis::X,
                    black_box(&taps),
                    dst,
                )
                .unwrap()
            },
        );
    }

    fn masks(&self, h: usize, w: usize, offset: usize) {
        let mut pixels = vec![0; offset];
        pixels.extend(data(h * w));
        let src = &pixels[offset..];
        let expected: Vec<_> = src
            .chunks_exact(w)
            .flat_map(|row| row.chunks(64))
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u64, |word, (i, &x)| word | (u64::from(x >= 32768) << i))
            })
            .collect();
        let mut words = vec![0; expected.len() + offset];
        let words = &mut words[offset..];
        let mut result = [0u64];
        macro_rules! pipeline {
            ($lib:ident) => {
                |out, buf| {
                    let shape = $lib::Shape::new([h as u64, w as u64]).unwrap();
                    $lib::View::new(black_box(src), shape)
                        .unwrap()
                        .compare_into(
                            32768,
                            $lib::Comparison::GreaterOrEqual,
                            $lib::BinaryViewMut::packed(buf, shape).unwrap(),
                        )
                        .unwrap();
                    out[0] = $lib::BinaryView::packed(buf, shape).unwrap().count();
                }
            };
        }
        self.pair(
            "count",
            "packed_threshold_count",
            [1, h, w],
            offset,
            &residue(src).to_string(),
            &mut result,
            words,
            |out, buf| {
                out[0] = u64::MAX;
                buf.fill(u64::MAX);
            },
            |v, buf| {
                assert_eq!(buf, expected);
                v[0]
            },
            pipeline!(shipping),
            pipeline!(count),
        );
        let a = shipping::BinaryView::packed(
            words,
            shipping::Shape::new([h as u64, w as u64]).unwrap(),
        )
        .unwrap();
        let b = count::BinaryView::packed(words, count::Shape::new([h as u64, w as u64]).unwrap())
            .unwrap();
        self.pair(
            "count",
            "packed_count",
            [1, h, w],
            offset,
            &residue(words).to_string(),
            &mut result,
            &mut [] as &mut [u8],
            |out, _| out[0] = u64::MAX,
            |v, _| v[0],
            |out, _| out[0] = black_box(a).count(),
            |out, _| out[0] = black_box(b).count(),
        );
    }

    fn fft(&self, n: usize, w: usize) {
        let sample = |v| f32::from(v) / 65536. - 0.5;
        let signal: Vec<_> = data(2 * n * w)
            .chunks_exact(2)
            .map(|v| C::new(sample(v[0]), sample(v[1])))
            .collect();
        let a = shipping::fft::Plan::complex_1d(n).unwrap();
        let mut scratch = vec![C::default(); a.forward_work_len().max(a.inverse_work_len())];
        let mut spectrum = signal.clone();
        a.forward_in_place(&mut spectrum, &mut scratch).unwrap();
        let mut dst = signal.clone();
        macro_rules! control {
            ($lib:ident) => {{
                let b = $lib::fft::Plan::complex_1d(n).unwrap();
                for (inverse, case, src) in [
                    (false, "fft_z_dense_forward", &signal),
                    (true, "fft_z_dense_inverse", &spectrum),
                ] {
                    let (len, other) = if inverse {
                        (a.inverse_work_len(), b.inverse_work_len())
                    } else {
                        (a.forward_work_len(), b.forward_work_len())
                    };
                    assert_eq!(len, other);
                    self.pair(
                        stringify!($lib),
                        case,
                        [n, 1, w],
                        0,
                        &residue(src).to_string(),
                        &mut dst,
                        &mut scratch[..len],
                        |v, _| v.copy_from_slice(src),
                        |v, _| {
                            hash(v.iter().flat_map(|x| {
                                [u64::from(x.re.to_bits()), u64::from(x.im.to_bits())]
                            }))
                        },
                        |v, work| {
                            if inverse {
                                a.inverse_in_place(v, work)
                            } else {
                                a.forward_in_place(v, work)
                            }
                            .unwrap()
                        },
                        |v, work| {
                            if inverse {
                                b.inverse_in_place(v, work)
                            } else {
                                b.forward_in_place(v, work)
                            }
                            .unwrap()
                        },
                    );
                }
            }};
        }
        control!(maximum);
        control!(count);
        control!(axis);
    }
}

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    let sweep = std::env::args().any(|a| a == "--sweep");
    let run = Run {
        launch: std::env::args().nth(1).unwrap().parse().unwrap(),
        samples: if quick { 3 } else { 7 },
    };
    println!("candidate,case,depth,height,width,offset,profile,visit,position,layout,scratch_bytes,phase,elapsed_ns,calls,allocations,fingerprint");
    for offset in 0..=1 {
        run.spatial(32, 257, offset);
        run.masks(32, 257, offset);
        if !quick {
            run.spatial(256, 512, offset);
            run.masks(512, 1024, offset);
            run.masks(2048, 4096, offset);
        }
    }
    run.fft(if quick { 256 } else { 512 }, 4099);
    if sweep && !quick {
        run.fft(512, 2047);
        run.fft(512, 2048);
    }
}
