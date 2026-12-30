//! Generate assembly at a Rust crate boundary without linking or executing.
//! See README.md at 2bb1331. Dynamic slices keep the compiler from folding the inputs.
use chunkprocessing::*;

#[no_mangle]
pub fn narrow(src: &[u16], dst: &mut [u8]) {
    let shape = Shape::new([src.len() as u64]).unwrap();
    View::new(src, shape)
        .unwrap()
        .saturating_cast_into(ViewMut::new(dst, shape).unwrap())
        .unwrap();
}

#[no_mangle]
pub fn signed(src: &[i16], dst: &mut [u8]) {
    let shape = Shape::new([src.len() as u64]).unwrap();
    View::new(src, shape)
        .unwrap()
        .saturating_cast_into(ViewMut::new(dst, shape).unwrap())
        .unwrap();
}

#[no_mangle]
pub fn maximum(src: Window<u16, 3>, dst: ViewMut<u16, 3>) {
    maximum_windowed_into(src, [true; 3], dst).unwrap();
}

#[no_mangle]
pub fn dilate(line: BallPass, src: BinaryPlaneWindow, z: usize, dst: BinaryViewMut<2>) {
    line.apply(src, BinaryOp::Dilate, z, dst).unwrap();
}

#[no_mangle]
pub fn stretch(src: &[u16], dst: &mut [u16], range: [f64; 2]) {
    let shape = Shape::new([src.len() as u64]).unwrap();
    View::new(src, shape)
        .unwrap()
        .stretch_into(range, [0., 65535.], ViewMut::new(dst, shape).unwrap())
        .unwrap();
}
