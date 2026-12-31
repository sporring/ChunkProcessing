use super::{clamp, stretch, ImageError};

#[test]
fn empty_partitions_and_mismatches() {
    let values = [f32::NEG_INFINITY, -1., -0., 0., 1., f32::INFINITY, f32::NAN];
    for lo in values {
        for hi in values {
            assert_eq!(clamp(&[], lo, hi, &mut []), Ok(()));
        }
    }
    let mut dst = [77.; 2];
    assert_eq!(
        clamp(&[1.], f32::NAN, 0., &mut dst),
        Err(ImageError::Buffer)
    );
    assert_eq!(dst, [77.; 2]);
    assert_eq!(
        stretch::<u16, u8>(&[], [0., 4000.], [255., 7.], &mut []),
        Ok(())
    );
    assert_eq!(
        stretch::<u16, u8>(&[], [0., 0.], [255., 7.], &mut []),
        Err(ImageError::Kernel)
    );
}
