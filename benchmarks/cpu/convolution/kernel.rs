//! Compile the public call site with the same target features as its core.
//! Non-generic entry points keep monomorphization out of the shared timer.
use chunkprocessing::{convolve_into, Shape, View, ViewMut};

#[inline(never)]
pub fn fixed(a: &[f32], s: [usize; 3], k: &[f32], dims: [usize; 3], out: &mut [f32]) {
    fn apply<const D: usize>(
        a: &[f32],
        s: [usize; D],
        k: &[f32],
        dims: [usize; D],
        out: &mut [f32],
    ) {
        let shape = Shape::new(s.map(|n| n as u64)).unwrap();
        let taps = View::new(k, Shape::new(dims.map(|n| n as u64)).unwrap()).unwrap();
        convolve_into(
            View::new(a, shape).unwrap(),
            taps,
            ViewMut::new(out, shape).unwrap(),
        )
        .unwrap();
    }
    if let [1, h, w] = s {
        apply(a, [h, w], k, [dims[1], dims[2]], out)
    } else {
        apply(a, s, k, dims, out)
    }
}

#[inline(never)]
pub fn axis(a: &[f32], s: [usize; 3], k: &[f32], _dims: [usize; 3], out: &mut [f32]) {
    use chunkprocessing::{convolve_axis_plane_into, Axis, PlaneWindow};
    let shape = Shape::new(s.map(|n| n as u64)).unwrap();
    convolve_axis_plane_into(
        PlaneWindow::new(shape, 0, &[a]).unwrap(),
        0,
        Axis::X,
        k,
        out,
    )
    .unwrap();
}
