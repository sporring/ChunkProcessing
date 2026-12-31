use super::{run, Comparison};
use crate::ImageError;

#[test]
fn offset_slices_and_short_tails_preserve_guard_bytes() {
    let input: Vec<_> = [0, 32767, 32768, 65535, 32767]
        .into_iter()
        .cycle()
        .take(144)
        .collect();
    for (mode, pattern) in [
        (Comparison::Equal, [0, 1, 0, 0, 1]),
        (Comparison::NotEqual, [1, 0, 1, 1, 0]),
        (Comparison::Less, [1, 0, 0, 0, 0]),
        (Comparison::LessOrEqual, [1, 1, 0, 0, 1]),
        (Comparison::Greater, [0, 0, 1, 1, 0]),
        (Comparison::GreaterOrEqual, [0, 1, 1, 1, 1]),
    ] {
        for start in 1..=16 {
            for len in 0..=128 {
                let mut dst = [99; 145];
                let offset = 17 - start;
                let src = &input[start..start + len];
                run(src, 32767, mode, &mut dst[offset..offset + len]).unwrap();
                assert_eq!(&dst[..offset], &[99; 145][..offset]);
                for (i, &value) in dst[offset..offset + len].iter().enumerate() {
                    assert_eq!(value, pattern[(start + i) % 5]);
                }
                assert!(dst[offset + len..].iter().all(|&x| x == 99));
            }
        }
    }
}

#[test]
fn invalid_length_leaves_destination_unchanged() {
    let mut dst = [99];
    let status = run(&[1, 2], 0, Comparison::Greater, &mut dst);
    assert_eq!(status, Err(ImageError::Buffer));
    assert_eq!(dst, [99]);
}

#[test]
fn empty_slices_are_valid() {
    assert_eq!(run(&[], 0, Comparison::Greater, &mut []), Ok(()));
}
