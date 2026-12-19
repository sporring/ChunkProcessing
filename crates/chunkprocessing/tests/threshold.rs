use chunkprocessing::{threshold_into, Comparison, LengthMismatch};
use serde_json::{from_str, from_value, Value};

#[test]
fn matches_each_client_for_whole_and_partitioned_input() {
    let case: Value = from_str(include_str!("../../../tests/fixtures/threshold-u16.json")).unwrap();
    let shape: [usize; 3] = from_value(case["shape_zyx"].clone()).unwrap();
    let samples: Vec<u16> = from_value(case["input"].clone()).unwrap();
    let level: u16 = from_value(case["threshold"].clone()).unwrap();
    let stack: Vec<u8> = from_value(case["stackprocessing_u8"].clone()).unwrap();
    let qim: Vec<bool> = from_value(case["qim3d_bool"].clone()).unwrap();
    assert_eq!(shape.iter().product::<usize>(), samples.len());
    for (mode, expected) in [
        (Comparison::GreaterOrEqual, stack),
        (Comparison::Greater, qim.into_iter().map(u8::from).collect()),
    ] {
        for size in 1..=samples.len() {
            let mut dest = vec![99; samples.len() + 2];
            let out = &mut dest[1..=samples.len()];
            for (src, dst) in samples.chunks(size).zip(out.chunks_mut(size)) {
                threshold_into(src, level, mode, dst).unwrap();
            }
            assert_eq!(out, expected.as_slice(), "mode={mode:?}, chunk size={size}");
            assert_eq!((dest[0], dest[samples.len() + 1]), (99, 99));
        }
    }
}

#[test]
fn invalid_length_leaves_destination_unchanged() {
    let mut dst = [99];
    let status = threshold_into(&[1, 2], 0, Comparison::Greater, &mut dst);
    assert_eq!(status, Err(LengthMismatch));
    assert_eq!(dst, [99]);
}

#[test]
fn empty_slices_are_valid() {
    assert_eq!(threshold_into(&[], 0, Comparison::Greater, &mut []), Ok(()));
}
