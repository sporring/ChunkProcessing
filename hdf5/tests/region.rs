use chunkprocessing_hdf5::{Options, Reader, Writer, DEFAULT_LIMIT};
use std::fs;

#[test]
fn patch_crossing_edges_and_publish_once() {
    let dir = std::env::temp_dir().join(format!("cp-hdf5-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("a.h5");
    let new = || {
        Writer::create::<u16>(
            &path,
            "/entry/data",
            &[3, 5],
            &[2, 3],
            Options {
                deflate: 4,
                shuffle: true,
                ..Default::default()
            },
        )
    };
    drop(new().unwrap());
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    let mut w = new().unwrap();
    assert!(w.write(&[0, 0], &[1, 1], &[1i16]).is_err());
    assert!(w.write(&[0, 0], &[1, 1], &[1u16, 2]).is_err());
    w.write(&[0, 1], &[3, 3], &[1u16; 9]).unwrap();
    w.write(&[1, 2], &[2, 3], &[2u16, 3, 4, 5, 6, 7]).unwrap();
    assert!(!path.exists());
    w.finish().unwrap();
    assert!(new().is_err());
    assert!(Reader::open(&path, "entry/data", 11).is_err());
    let r = Reader::open(&path, "entry/data", DEFAULT_LIMIT).unwrap();
    assert_eq!(r.info().shape, [3, 5]);
    assert_eq!(r.info().chunks, [2, 3]);
    let mut pool = [99u16; 17];
    for start in [&[0][..], &[0, 1], &[u64::MAX, 0]] {
        assert!(r.read_into(start, &[3, 5], &mut pool[1..16]).is_err());
    }
    assert!(r.read_into(&[0, 0], &[3, 5], &mut pool).is_err());
    assert!(r.read_into(&[0, 0], &[1, 1], &mut [0i16]).is_err());
    assert_eq!(pool, [99; 17]);
    r.read_into(&[0, 0], &[3, 5], &mut pool[1..16]).unwrap();
    assert_eq!(pool, [99, 0, 1, 1, 1, 0, 0, 1, 2, 3, 4, 0, 1, 5, 6, 7, 99]);
    drop(r);
    fs::remove_dir_all(dir).unwrap();
}
