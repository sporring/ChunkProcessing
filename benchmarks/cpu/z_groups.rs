//! Fixed-length portable Z experiment. See WINDOWS_HANDOVER.md.
#[path = "../../tests/support/fft_reference.rs"]
mod fft_reference;
use fft_reference::FftPlan;
use chunkprocessing::Shape;
#[path = "../../tests/support/allocations.rs"]
mod allocations;
#[path = "../../crates/chunkprocessing-fft/src/portable.rs"]
mod portable;
use chunkprocessing::fft::Plan;
use rustfft::{num_complex::Complex32 as C, Fft, FftPlanner, Length, Direction, FftDirection};
use std::{hint::black_box, time::Instant};

// Keep the original transfer loops, including normalization, for the copy control.
struct Identity(usize);
impl Length for Identity { fn len(&self) -> usize { self.0 } }
impl Direction for Identity { fn fft_direction(&self) -> FftDirection { FftDirection::Forward } }
impl Fft<f32> for Identity {
    fn process_with_scratch(&self, x: &mut [C], _: &mut [C]) { black_box(x); }
    fn get_inplace_scratch_len(&self) -> usize { 0 }
    fn get_outofplace_scratch_len(&self) -> usize { unreachable!() }
    fn get_immutable_scratch_len(&self) -> usize { unreachable!() }
    fn process_outofplace_with_scratch(&self, _: &mut [C], _: &mut [C], _: &mut [C]) { unreachable!() }
    fn process_immutable_with_scratch(&self, _: &[C], _: &mut [C], _: &mut [C]) { unreachable!() }
}

fn pass(g: usize, blocks: &mut [Vec<C>], w: usize, fft: &dyn Fft<f32>, inv: bool, work: &mut [C]) {
    if g == 0 {
        return portable::gather(None, blocks, w, fft, inv, work);
    }
    let mut start = 0;
    macro_rules! batch {
        ($size:literal) => {
            if g >= $size && w - start >= $size {
                let end = w - w % $size;
                portable::transfer::<$size, _>(None, blocks, w, start..end, fft, inv, work);
                start = end;
            }
        };
    }
    batch!(16);
    batch!(8);
    batch!(4);
    if start < w {
        portable::transfer::<1, _>(None, blocks, w, start..w, fft, inv, work);
    }
}

// Same generator and independent reference as cpu/fft.rs.
fn signal(count: usize) -> Vec<f32> {
    let mut state = 37u32;
    (0..count).map(|_| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 16) as f32 / 65536. - 0.5
    }).collect()
}

fn timed(f: impl FnOnce()) -> u128 {
    let before = allocations::count();
    let t = Instant::now();
    f();
    let ns = t.elapsed().as_nanos();
    assert_eq!(before, allocations::count());
    ns
}

fn check(actual: impl Iterator<Item=f32>, expected: &[f32], baseline: &[f32]) {
    let (mut sq, mut norm, mut hash, mut count, mut diff) = (0., 0., 0u64, 0, 0);
    for (i, x) in actual.enumerate() {
        let y = f64::from(expected[i]);
        sq += (f64::from(x) - y).powi(2);
        norm += y * y;
        hash = hash.rotate_left(9).wrapping_add(u64::from(x.to_bits()));
        diff += usize::from(x.to_bits() != baseline[i].to_bits());
        count += 1;
    }
    assert_eq!(count, expected.len());
    let error = (sq / norm).sqrt();
    println!(",0,{hash:016x},{error},{diff}");
    assert!(error.is_finite() && error < 2e-5 && diff == 0);
}

fn floats(x: &[C]) -> Vec<f32> { x.iter().flat_map(|v| [v.re,v.im]).collect() }

fn trial(n: usize, w: usize, launch: usize, volume: bool) {
    let mut planner = FftPlanner::new();
    let plans = [planner.plan_fft_forward(n), planner.plan_fft_inverse(n)];
    let default = portable::group(n, w);
    let mut work = vec![C::default(); 16*n + plans.iter().map(|p| p.get_inplace_scratch_len()).max().unwrap()];
    let reserved = work.capacity()*8;
    let src = signal(if volume { n*n*16 } else { 2*n*w });
    let mut oracle = vec![[0.;2]; n*w];
    let mut spectrum = vec![C::default(); n*w];
    let mut dst = vec![0.; src.len()];
    let mut row = [0.;16];
    let xy = Plan::real(Shape::new([1,n as u64,16]).unwrap()).unwrap();
    if volume {
        FftPlan::new(Shape::new([n as u64,n as u64,16]).unwrap(),n).unwrap().forward_real_into(&src,&mut oracle).unwrap();
        let full = Plan::real(Shape::new([n as u64,n as u64,16]).unwrap()).unwrap();
        full.forward_real_into(&src,&mut row,&mut work,&mut spectrum).unwrap();
        let mut copy = spectrum.clone();
        full.inverse_real_destructive_into(&mut copy,&mut work,&mut dst).unwrap();
    } else {
        let mut reference = FftPlan::new(Shape::new([1,1,n as u64]).unwrap(),1).unwrap();
        let mut line = vec![[0.;2];n];
        for j in 0..w {
            for (i,v) in line.iter_mut().enumerate() {
                let k = 2*(i*w+j);
                *v = [src[k],src[k+1]];
            }
            reference.transform_in_place(&mut line,false).unwrap();
            for (i,&v) in line.iter().enumerate() { oracle[i*w+j] = v; }
        }
        let mut base = vec![src.as_chunks::<2>().0.iter().map(|v| C::new(v[0],v[1])).collect()];
        pass(0,&mut base,w,&*plans[0],false,&mut work);
        spectrum.copy_from_slice(&base[0]);
        pass(0,&mut base,w,&*plans[1],true,&mut work);
        dst = floats(&base[0]);
    }
    let forward = floats(&spectrum);
    let modes: &[&str] = if volume { &["xyz"] } else { &["full","transfer","fft"] };
    for &mode in modes {
        let layouts: &[&str] = match mode {
            "xyz" => &["dense"], "fft" => &["packed"], _ => &["dense","planes"]
        };
        for &layout in layouts {
            let b = if layout == "planes" { n } else { 1 };
            let mut data = vec![vec![C::default(); n*w/b];b];
            let mut output = vec![0.; if volume {src.len()} else {0}];
            for (d,plan) in plans.iter().enumerate() {
                let inv = d == 1;
                let input = if inv { &forward } else { &src };
                let expected = if inv { src.as_slice() } else { oracle.as_flattened() };
                let baseline = if inv { &dst } else { &forward };
                let copy: Vec<_> = if mode == "transfer" {
                    input.iter().map(|x| if inv {x/n as f32} else {*x}).collect()
                } else { vec![] };
                let mut reset: Vec<_> = input.as_chunks::<2>().0.iter().map(|v| C::new(v[0],v[1])).collect();
                if mode == "fft" {
                    reset = (0..n*w).map(|i| reset[i%n*w+i/n]).collect();
                }
                for visit in 0..9 {
                    for order in 0..4 {
                        let method = [0,4,8,16][(launch+visit+order)%4];
                        let g = if method == 0 { default } else { method };
                        let extra = plan.get_inplace_scratch_len();
                        let len = if volume { (if inv { xy.inverse_work_len() } else { xy.forward_work_len() }).max(g*n+extra) } else { g*n+extra };
                        let scratch = &mut work[..len];
                        if !volume || inv {
                            for (a,x) in data.iter_mut().zip(reset.chunks_exact(n*w/b)) {
                                a.copy_from_slice(x);
                            }
                        }
                        let ns = timed(|| match mode {
                            "fft" => {
                                // Pre-gathered, contiguous signals. No scatter or scaling.
                                let mut rest = &mut data[0][..];
                                for size in [16,8,4,1] {
                                    if size > g { continue; }
                                    let k = size*n;
                                    let (head,tail) = rest.split_at_mut(rest.len()/k*k);
                                    for batch in head.chunks_exact_mut(k) {
                                        plan.process_with_scratch(batch,&mut scratch[k..]);
                                    }
                                    rest = tail;
                                }
                            }
                            "transfer" => pass(method,&mut data,w,&Identity(n),inv,scratch),
                            _ => {
                                if volume && !inv {
                                    for (a,x) in src.chunks_exact(n*16).zip(data[0].chunks_exact_mut(w)) {
                                        xy.forward_real_into(a,&mut row,scratch,x).unwrap();
                                    }
                                }
                                pass(method,&mut data,w,&**plan,inv,scratch);
                                if volume && inv {
                                    for (a,x) in data[0].chunks_exact_mut(w).zip(output.chunks_exact_mut(n*16)) {
                                        xy.inverse_real_destructive_into(a,scratch,x).unwrap();
                                    }
                                }
                            }
                        });
                        let direction = ["forward","inverse"][d];
                        let active = len*8 + if volume && !inv {64} else {0};
                        print!("{launch},{n},{w},{mode},{layout},{direction},{visit},{order},{method},{g},{extra},{active},{reserved},{ns}");
                        if volume && inv {
                            check(output.iter().copied(),expected,baseline);
                        } else if mode == "fft" {
                            let scale = if inv {1./n as f32} else {1.};
                            check((0..n*w).flat_map(|i| {
                                let v = data[0][i%w*n+i/w]*scale;
                                [v.re,v.im]
                            }),expected,baseline);
                        } else {
                            let values = data.iter().flatten().flat_map(|v| [v.re,v.im]);
                            if mode == "transfer" { check(values,&copy,&copy); }
                            else { check(values,expected,baseline); }
                        }
                    }
                }
            }
        }
    }
}

fn main() {
    let launch = std::env::args().nth(1).unwrap().parse().unwrap();
    for (n,w) in [(512,4099),(512,2047),(512,2048),(512,2049),(256,4099),(1024,4099),(512,4608)] {
        eprintln!("launch {launch}: {n} x {w}");
        trial(n,w,launch,w == 4608);
    }
}
