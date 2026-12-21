use chunkprocessing_zarr::{Access, ZarrArray};
use std::fs;

#[test]
fn padded_block_contract() {
    let dir = std::env::temp_dir().join(format!("cp-zarr-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let meta = r#"{"zarr_format":3,"node_type":"array","shape":[3,5],"data_type":"uint16",
      "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,4]}},
      "chunk_key_encoding":{"name":"default","configuration":{"separator":"."}},
      "fill_value":7,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}"#;
    fs::write(dir.join("zarr.json"), meta).unwrap();
    assert!(ZarrArray::open(&dir, Access::ReadOnly, 15).is_err());
    let a = ZarrArray::open(&dir, Access::ReadOnly, 16).unwrap();
    assert_eq!(a.shape(), [3, 5]);
    assert_eq!(a.chunks(), [2, 4]);
    assert_eq!(a.direct(), cfg!(target_endian = "little"));
    let mut dst = [23u8; 18];
    for key in [&[0u64][..], &[0, 2], &[2, 0], &[u64::MAX, 0]] {
        assert!(a.read_chunk_into(key, &mut dst[1..17]).is_err());
    }
    assert!(a.read_chunk_into(&[0, 1], &mut dst).is_err());
    assert_eq!(dst, [23; 18]);
    a.read_chunk_into(&[1, 1], &mut dst[1..17]).unwrap();
    assert_eq!(dst[1..17], 7u16.to_ne_bytes().repeat(8));
    assert!(a.write_chunk(&[1, 1], &dst[1..17]).is_err());
    for mode in [Access::Close, Access::SyncAll] {
        let w = ZarrArray::open(&dir, mode, 16).unwrap();
        assert!(w.write_chunk(&[1, 1], &dst[..15]).is_err());
        w.write_chunk(&[1, 1], &dst[1..17]).unwrap();
        assert_eq!(
            fs::read(dir.join("c.1.1")).unwrap(),
            7u16.to_le_bytes().repeat(8)
        );
        w.write_chunk(&[1, 1], &[1; 16]).unwrap();
        a.read_chunk_into(&[1, 1], &mut dst[1..17]).unwrap();
        assert_eq!(&dst[1..17], &[1; 16]);
        assert_eq!((dst[0], dst[17]), (23, 23));
        dst[1..17].copy_from_slice(&7u16.to_ne_bytes().repeat(8));
    }
    for n in [15, 17, 1_048_620] {
        fs::write(dir.join("c.1.1"), vec![0; n]).unwrap();
        assert!(a.read_chunk_into(&[1, 1], &mut dst[1..17]).is_err());
    }
    assert_eq!(fs::read_to_string(dir.join("zarr.json")).unwrap(), meta);
    fs::remove_dir_all(dir).unwrap();
}
