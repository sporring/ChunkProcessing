use chunkprocessing::{morphology::*, Shape};
#[path = "../../../tests/support/allocations.rs"]
mod allocations;

#[test]
fn reusable_two_plane_state() {
    let shape = Shape::new([1, 4]).unwrap();
    let mut table = [0u32; 3];
    let mut prev = [0; 4];
    let mut dst = [0; 4];
    let before = allocations::count();
    let mut used = 0;
    for z in 0..4096 {
        let input = if z == 4095 { [1; 4] } else { [1, 0, 0, 1] };
        let old = if z == 0 { &[][..] } else { &prev[..] };
        let LabelScan::Complete(n) =
            label_plane_into(&input, old, shape, used, &mut table, &mut dst).unwrap()
        else {
            panic!()
        };
        std::mem::swap(&mut dst, &mut prev);
        used = n;
    }
    assert_eq!(compact_labels(&mut table), Ok(1));
    remap_labels(&mut prev, &table, 0).unwrap();
    let mut global = [0u32; 3];
    merge_label_faces(&prev, 0, &[1; 4], 1, &mut global).unwrap();
    assert_eq!(compact_labels(&mut global), Ok(1));
    assert_eq!(before, allocations::count());
}
