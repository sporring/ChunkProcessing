//! Borrow nonempty 1D fixtures with their exact logical extents.
use chunkprocessing::{Shape, View, ViewMut};

pub fn line<T>(x: &[T]) -> View<'_, T, 1> {
    View::new(x, Shape::new([x.len() as u64]).unwrap()).unwrap()
}

pub fn line_mut<T>(x: &mut [T]) -> ViewMut<'_, T, 1> {
    let shape = Shape::new([x.len() as u64]).unwrap();
    ViewMut::new(x, shape).unwrap()
}
