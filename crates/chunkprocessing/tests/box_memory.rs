#[path = "../../../tests/support/allocations.rs"]
mod allocations;

use chunkprocessing::{convolution, Shape, View, ViewMut};

#[test]
fn box_coefficients_include_zero_radius_axes() -> Result<(), chunkprocessing::ImageError> {
    let before = allocations::bytes();
    let planar = convolution::Box::new([0, 0])?;
    assert_eq!(allocations::bytes() - before, 2 * size_of::<f64>());

    let before = allocations::bytes();
    let volume = convolution::Box::new([0, 1, 2])?;
    assert_eq!(
        allocations::bytes() - before,
        (1 + 3 + 5) * size_of::<f64>()
    );

    let shape = Shape::new([2, 3])?;
    let input = [1f32; 6];
    let mut output = [0f32; 6];
    let mut workspace = vec![0f32; planar.required_workspace(shape)?];
    let before = allocations::count();
    planar.convolve_with_workspace(
        View::new(&input, shape)?,
        &mut workspace,
        ViewMut::new(&mut output, shape)?,
    )?;
    assert_eq!(allocations::count(), before);
    assert_eq!(output, input);
    drop(volume);
    Ok(())
}
