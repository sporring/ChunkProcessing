use chunkprocessing::{ImageError, Scalar, Shape, View, ViewMut};

pub fn stretch<S: Scalar, U: Scalar>(
    src: &[S],
    input: [f64; 2],
    output: [f64; 2],
    dst: &mut [U],
) -> Result<(), ImageError> {
    let src = View::new(src, Shape::new([src.len() as u64])?)?;
    let shape = Shape::new([dst.len() as u64])?;
    src.stretch_into(input, output, ViewMut::new(dst, shape)?)
}
