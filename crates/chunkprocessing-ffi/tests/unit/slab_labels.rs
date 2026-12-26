use crate::*;

#[test]
fn validate_before_borrowing_label_spans() {
    let mask = [1, 0, 1];
    let mut ids = [99u32; 4];
    let p = ids.as_mut_ptr();
    let mut table = [0u32; 4];
    let t = table.as_mut_ptr();
    let mut count = 77;
    let empty = std::ptr::null();
    // SAFETY: all nonempty ranges have backing storage. Invalid overlaps
    // and misaligned pointers must be rejected before creating any slices.
    unsafe {
        assert_eq!(
            cp_v1_label_plane_u32(
                1,
                3,
                mask.as_ptr(),
                3,
                empty,
                0,
                0,
                p,
                4,
                p.add(1),
                3,
                &mut count
            ),
            OVERLAP
        );
        assert_eq!(
            cp_v1_label_plane_u32(1, 3, mask.as_ptr(), 3, p, 3, 0, t, 4, p, 3, &mut count),
            OVERLAP
        );
        assert_eq!(
            cp_v1_label_plane_u32(
                1,
                3,
                mask.as_ptr(),
                3,
                empty,
                0,
                0,
                t,
                4,
                p.byte_add(1),
                3,
                &mut count
            ),
            INVALID
        );
        assert_eq!(cp_v1_merge_label_faces_u32(p, 3, 0, p, 3, 1, p, 4), OVERLAP);
        assert_eq!(cp_v1_remap_labels_u32(p, 3, p.add(1), 3, 0), OVERLAP);
        assert_eq!(count, 77);
        assert_eq!(ids, [99; 4]);
        assert_eq!(
            cp_v1_label_plane_u32(1, 3, mask.as_ptr(), 3, empty, 0, 0, t, 2, p, 3, &mut count),
            OK
        );
        assert_eq!(count, 2);
        assert_eq!(ids, [99; 4]);
        let mut wide = [0u64; 3];
        let q = wide.as_mut_ptr();
        assert_eq!(cp_v1_compact_labels_u64(q, 3, q), OVERLAP);
        assert_eq!(cp_v1_compact_labels_u64(q, 3, &mut count), OK);
        assert_eq!(count, 2);
        assert_eq!(wide, [0, 1, 2]);
    }
}
