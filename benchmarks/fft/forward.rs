//! Paired real forward FFT calls. Restore the same source outside both timers.
#[path = "../../tests/support/allocations.rs"]
mod allocations;
use chunkprocessing::{
    fft::{Complex32, Plan},
    Shape,
};
use std::time::Instant;

fn run([d, h, w]: [usize; 3]) {
    let plan = Plan::real(Shape::new([d, h, w].map(|x| x as u64)).unwrap()).unwrap();
    let original: Vec<_> = (0..d * h * w)
        .map(|i| ((i * 137) % 503) as f32 / 503. - 0.5)
        .collect();
    let mut input = original.clone();
    let mut row = vec![0.; w];
    let mut work = vec![Complex32::default(); plan.forward_work_len()];
    let mut expected = vec![Complex32::default(); d * h * (w / 2 + 1)];
    let mut output = expected.clone();
    plan.forward_real_into(&original, &mut row, &mut work, &mut expected)
        .unwrap();
    for visit in 0..12 {
        for position in 0..2 {
            let destructive = (visit + position) % 2 == 1;
            let name = if destructive {
                "destructive"
            } else {
                "preserving"
            };
            output.fill(Complex32::new(f32::NAN, f32::NAN));
            input.copy_from_slice(&original);
            let before = allocations::count();
            let start = Instant::now();
            if destructive {
                plan.forward_real_destructive_into(&mut input, &mut work, &mut output)
                    .unwrap();
            } else {
                plan.forward_real_into(&input, &mut row, &mut work, &mut output)
                    .unwrap();
            }
            let ns = start.elapsed().as_nanos();
            let allocs = allocations::count() - before;
            assert_eq!(allocs, 0);
            assert!(
                output
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.re.to_bits() == b.re.to_bits()
                        && a.im.to_bits() == b.im.to_bits())
            );
            let scratch = 8 * work.len() + if destructive { 0 } else { 4 * w };
            println!("{d},{h},{w},{visit},{position},{name},{ns},{scratch},{allocs}");
        }
    }
}

fn main() {
    println!("depth,height,width,visit,position,method,ns,scratch_bytes,allocations");
    for shape in [
        [1, 512, 512],
        [7, 65, 97],
        [32, 96, 128],
        [128, 128, 128],
        [32, 512, 512],
        [256, 256, 256],
    ] {
        run(shape);
    }
}
