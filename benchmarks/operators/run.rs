//! Build with the two crates specified in README.md at 2bb1331.
use chunkprocessing as current;
use std::{hint::black_box, time::Instant};

fn measure<T: Copy, Bits: Eq>(
    name: &str,
    n: usize,
    out: &mut [T],
    sentinel: T,
    bits: impl Fn(T) -> Bits,
    old: impl Fn(&mut [T]),
    new: impl Fn(&mut [T]),
) {
    old(out);
    let expected = out.to_vec();
    let calls = (524288 / n).max(1);
    for round in 0..=10 {
        for position in 0..2 {
            let recent = (position + round) % 2 == 0;
            out.fill(sentinel);
            let start = Instant::now();
            for _ in 0..calls {
                if recent {
                    new(black_box(out));
                } else {
                    old(black_box(out));
                }
                black_box(&*out);
            }
            let ns = start.elapsed().as_nanos();
            assert!(
                out.iter()
                    .copied()
                    .map(&bits)
                    .eq(expected.iter().copied().map(&bits)),
                "{name} {n} {round} {position}"
            );
            let route = if recent { "candidate" } else { "baseline" };
            println!("{name},{n},{round},{position},{route},{calls},{ns}");
        }
    }
}

fn main() {
    println!("operation,samples,round,position,route,calls,batch_ns");
    let mut state = 0x4768ee35u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state
    };
    for w in [64, 256, 257, 512, 1024] {
        let n = w * w;
        let words: Vec<u16> = (0..n * 3).map(|_| (next() >> 16) as u16).collect();
        let signed: Vec<i16> = words[..n].iter().map(|&x| x as i16).collect();
        let bytes: Vec<u8> = signed.iter().map(|&x| x as u8).collect();
        let signed_bytes: Vec<i8> = bytes.iter().map(|&x| x as i8).collect();
        let large: Vec<i32> = (0..n).map(|_| next() as i32).collect();
        let mut out = vec![0u8; n];
        let mut wide = vec![0u16; n];
        macro_rules! cast {
            ($name:literal,$src:expr,$dst:expr) => {
                measure(
                    $name,
                    n,
                    $dst,
                    19,
                    std::convert::identity,
                    |d| baseline::intensity::saturating_cast_into($src, d).unwrap(),
                    |d| {
                        let shape = current::Shape::new([n as u64]).unwrap();
                        current::View::new($src, shape)
                            .unwrap()
                            .saturating_cast_into(current::ViewMut::new(d, shape).unwrap())
                            .unwrap()
                    },
                );
            };
        }
        cast!("u16-u8", &words[..n], &mut out);
        cast!("i16-u8", &signed, &mut out);
        cast!("i32-u16", &large, &mut wide);
        cast!("u8-u16", &bytes, &mut wide);

        macro_rules! stats {
            ($name:literal,$src:expr) => {{
                macro_rules! call {
                    ($lib:ident, $module:ident) => {
                        |d: &mut [u64]| {
                            let s = $lib::$module::Statistics::of(black_box($src));
                            d.copy_from_slice(&[
                                s.count,
                                s.min.to_bits(),
                                s.max.to_bits(),
                                s.mean.to_bits(),
                                s.sum.to_bits(),
                                s.variance().to_bits(),
                            ]);
                        }
                    };
                }
                measure(
                    $name,
                    n,
                    &mut [0; 6],
                    0,
                    std::convert::identity,
                    call!(baseline, reductions),
                    call!(current, statistics),
                );
            }};
        }
        stats!("stats-u8", &bytes);
        stats!("stats-i8", &signed_bytes);
        stats!("stats-u16", &words[..n]);
        let xyz: [Vec<f32>; 3] =
            std::array::from_fn(|_| (0..n).map(|_| next() as i32 as f32 * 1e-8).collect());
        let v = xyz.each_ref().map(Vec::as_slice);
        let rows = [[1.23, -0.667, 0.1], [0.2, 0.453, 0.33], [0.43, -0.5, -0.91]];
        let mut vectors = vec![0f32; n * 3];
        macro_rules! vector {
            ($op:ident,$arg:expr,$ty:ident) => {{
                macro_rules! call {
                    (current, linear_algebra) => {
                        |d: &mut [f32]| {
                            let (x, d) = d.split_at_mut(n);
                            let (y, z) = d.split_at_mut(n);
                            current::Vector3(v)
                                .$op(current::$ty(black_box($arg)), current::Vector3([x, y, z]))
                                .unwrap()
                        }
                    };
                    ($lib:ident,$module:ident) => {
                        |d: &mut [f32]| {
                            let (x, d) = d.split_at_mut(n);
                            let (y, z) = d.split_at_mut(n);
                            $lib::$module::$op(v, black_box($arg), [x, y, z]).unwrap()
                        }
                    };
                }
                measure(
                    stringify!($op),
                    n,
                    &mut vectors,
                    f32::NAN,
                    f32::to_bits,
                    call!(baseline, components),
                    call!(current, linear_algebra),
                );
            }};
        }
        vector!(project_into, rows, Matrix3);
        vector!(cross_into, rows[1], Vector3);
        let masks: [Vec<u8>; 3] =
            std::array::from_fn(|_| (0..n).map(|_| (next() >> 31) as u8).collect());
        let planes = masks.each_ref().map(Vec::as_slice);
        macro_rules! line {
            ($name:literal,$r:literal,$i:literal,$op:ident) => {{
                let old = baseline::binary_lines($r).unwrap().nth($i).unwrap();
                let new = current::Ball::new($r)
                    .unwrap()
                    .approximate()
                    .decompose()
                    .nth($i)
                    .unwrap();
                let input = baseline::PlaneWindow::new([3, w, w], 0, &planes).unwrap();
                let src = current::BinaryPlaneWindow::bytes(
                    current::Shape::new([3, w as u64, w as u64]).unwrap(),
                    0,
                    &planes,
                )
                .unwrap();
                measure(
                    $name,
                    n,
                    &mut out,
                    99,
                    std::convert::identity,
                    |d| {
                        old.apply_into(black_box(baseline::BinaryOp::$op), input, 1, d)
                            .unwrap()
                    },
                    |d| {
                        new.apply(
                            src,
                            black_box(current::BinaryOp::$op),
                            1,
                            current::BinaryViewMut::bytes(
                                d,
                                current::Shape::new([w as u64; 2]).unwrap(),
                            )
                            .unwrap(),
                        )
                        .unwrap()
                    },
                );
            }};
        }
        line!("dilate-x", 1, 0, Dilate);
        line!("dilate-z", 1, 2, Dilate);
        line!("dilate-x4", 2, 0, Dilate);

        // A direct two-tap reference uses the same sampling offsets as
        // the production erosion. Both routes read the same three planes.
        for (name, r, index, dx, plane) in [
            ("erode-y-vs-scalar", 1, 1, 0, 1),
            ("erode-xyz-vs-scalar", 5, 9, 1, 2),
        ] {
            let pass = current::Ball::new(r)
                .unwrap()
                .approximate()
                .decompose()
                .nth(index)
                .unwrap();
            let src = current::BinaryPlaneWindow::bytes(
                current::Shape::new([3, w as u64, w as u64]).unwrap(),
                0,
                &planes,
            )
            .unwrap();
            measure(
                name,
                n,
                &mut out,
                99,
                std::convert::identity,
                |d| {
                    for (i, p) in d.iter_mut().enumerate() {
                        let other = if i / w + 1 < w && i % w + dx < w {
                            planes[plane][i + w + dx]
                        } else {
                            0
                        };
                        *p = planes[1][i] & other;
                    }
                },
                |d| {
                    pass.erode(
                        src,
                        1,
                        current::BinaryViewMut::bytes(
                            d,
                            current::Shape::new([w as u64; 2]).unwrap(),
                        )
                        .unwrap(),
                    )
                    .unwrap()
                },
            );
        }

        macro_rules! extrema {
            ($name:literal,$old:ident,$new:ident,$src:expr,$dst:expr,$sentinel:expr,$bits:expr) => {{
                macro_rules! call {
                    ($lib:ident,$op:ident,$shape:expr) => {{
                        let to_shape = $shape;
                        let src =
                            $lib::Window::whole($src, to_shape([3, w as u64, w as u64])).unwrap();
                        move |d| {
                            $lib::$op(
                                src,
                                [true; 3],
                                $lib::ViewMut::new(d, to_shape([1, w as u64, w as u64]))
                                    .unwrap()
                                    .at([1, 0, 0])
                                    .unwrap(),
                            )
                            .unwrap()
                        }
                    }};
                }
                measure(
                    $name,
                    n,
                    $dst,
                    $sentinel,
                    $bits,
                    call!(baseline, $old, std::convert::identity),
                    call!(current, $new, |dims| current::Shape::new(dims).unwrap()),
                );
            }};
        }
        extrema!(
            "maximum-u16",
            maximum_into,
            maximum_windowed_into,
            &words,
            &mut wide,
            91,
            std::convert::identity
        );
        let real: Vec<f32> = words.iter().map(|&x| x as f32).collect();
        extrema!(
            "minimum-f32",
            minimum_into,
            minimum_windowed_into,
            &real,
            &mut vectors[..n],
            f32::NAN,
            f32::to_bits
        );
    }
}
