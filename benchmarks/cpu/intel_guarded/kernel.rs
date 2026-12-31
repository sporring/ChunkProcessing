#[path = "../intel_candidates/kernel.rs"]
mod candidates;
#[path = "../intel_filters/kernel.rs"]
pub mod filters;
pub use candidates::*;

pub fn conv_f32<'a>(
    shape: [usize; 3],
    input: &'a [f32],
    weights: &'a [f32],
) -> (usize, Box<dyn Fn(&mut [f32], &mut [f32]) + 'a>) {
    use chunkprocessing::{convolve_into, Shape, View, ViewMut};
    let shape = Shape::new(shape.map(|n| n as u64)).unwrap();
    let kernel = Shape::new([if weights.len() == 9 { 1 } else { 3 }, 3, 3]).unwrap();
    let src = View::new(input, shape).unwrap();
    let taps = View::new(weights, kernel).unwrap();
    (
        0,
        Box::new(move |dst, _| {
            convolve_into(src, taps, ViewMut::new(dst, shape).unwrap()).unwrap()
        }),
    )
}
