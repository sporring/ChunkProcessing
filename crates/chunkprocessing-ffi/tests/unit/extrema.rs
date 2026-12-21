use crate::*;

#[test]
fn maximum_checks_every_plane_and_clips_at_large_depth() {
    let mut a = [3u16, 5];
    let b = [0u16, 7];
    let mut dst = [99u16; 2];
    let z = u64::MAX - 1;
    let mut planes = [
        Plane {
            data: a.as_ptr(),
            len: 2,
            z: z - 1,
        },
        Plane {
            data: b.as_ptr(),
            len: 2,
            z,
        },
    ];
    let call = |table, out| unsafe { cp_v1_maximum_u16(u64::MAX, 1, 2, z, table, 2, out, 2) };
    assert_eq!(call(planes.as_ptr(), a.as_mut_ptr()), OVERLAP);
    let table = planes.as_mut_ptr();
    assert_eq!(call(table, table.cast()), OVERLAP);
    planes[1].len = 1;
    assert_eq!(call(planes.as_ptr(), dst.as_mut_ptr()), INVALID);
    planes[1].len = 2;
    planes[1].z -= 1;
    assert_eq!(call(planes.as_ptr(), dst.as_mut_ptr()), INVALID);
    assert_eq!(dst, [99; 2]);
    planes[1].z = z;
    assert_eq!(call(planes.as_ptr(), dst.as_mut_ptr()), OK);
    assert_eq!(dst, [7; 2]);
}

#[test]
fn volume_and_slab_lengths_and_aliases() {
    let a = [1u16, 4, 0, 9, 0, 2];
    let mut out = [77; 6];
    let planes = [
        Plane {
            data: a.as_ptr(),
            len: 4,
            z: 0,
        },
        Plane {
            data: a[4..].as_ptr(),
            len: 2,
            z: 2,
        },
    ];
    unsafe {
        assert_eq!(
            cp_v1_maximum_volume_u16(3, 1, 2, a.as_ptr(), 5, out.as_mut_ptr(), 6),
            INVALID
        );
        assert_eq!(
            cp_v1_maximum_volume_u16(3, 1, 2, a.as_ptr(), 6, a.as_ptr().cast_mut(), 6),
            OVERLAP
        );
        let slab = |n, dst, len| cp_v1_maximum_slabs_u16(3, 1, 2, 0, planes.as_ptr(), n, dst, len);
        assert_eq!(slab(2, out.as_mut_ptr(), 5), INVALID);
        assert_eq!(slab(1, out.as_mut_ptr(), 4), INVALID);
        assert_eq!(
            slab(2, planes.as_ptr().cast::<u16>().cast_mut(), 2),
            OVERLAP
        );
        assert_eq!(slab(2, a[4..].as_ptr().cast_mut(), 2), OVERLAP);
        assert_eq!(out, [77; 6]);
        assert_eq!(slab(2, out.as_mut_ptr(), 6), OK);
        assert_eq!(out, [9; 6]);
    }
}

#[test]
fn slab_stream_keeps_clipped_neighbors_across_short_groups() {
    for depth in [13usize, 131, 1301] {
        for block in [1usize, 4] {
            let mut out = vec![0u16; 35 * block];
            for z in (0..depth).step_by(block) {
                let end = (z + block).min(depth);
                let first = z.saturating_sub(1);
                let owners: Vec<_> = (first..(end + 1).min(depth))
                    .map(|k| vec![k as u16; 35])
                    .collect();
                let table: Vec<_> = owners
                    .iter()
                    .enumerate()
                    .map(|(i, a)| Plane {
                        z: (first + i) as u64,
                        len: 35,
                        data: a.as_ptr(),
                    })
                    .collect();
                assert!(owners.len() <= block + 2);
                // SAFETY: owners, descriptors and disjoint output live through the call.
                let code = unsafe {
                    cp_v1_maximum_slabs_u16(
                        depth as u64,
                        5,
                        7,
                        z as u64,
                        table.as_ptr(),
                        table.len() as u64,
                        out.as_mut_ptr(),
                        (35 * (end - z)) as u64,
                    )
                };
                assert_eq!(code, OK);
                for (i, p) in out.as_chunks::<35>().0.iter().take(end - z).enumerate() {
                    assert_eq!(*p, [(z + i + 1).min(depth - 1) as u16; 35]);
                }
            }
        }
    }
}

#[path = "../../../../tests/support/allocations.rs"]
mod allocations;

#[test]
fn uneven_slabs_validate_every_owner_before_emitting_any_group() {
    let chunks: [&[u16]; 6] = [&[7], &[3, 5, 1], &[2, 4], &[8], &[1, 3], &[6]];
    let mut z = 0;
    let mut table = chunks.map(|chunk| {
        let p = Plane {
            data: chunk.as_ptr(),
            len: chunk.len() as u64,
            z,
        };
        z += p.len;
        p
    });
    let run = |entries: &[Plane<u16>], first, out: &mut [u16]| unsafe {
        cp_v1_maximum_slabs_u16(
            10,
            1,
            1,
            first,
            entries.as_ptr(),
            entries.len() as u64,
            out.as_mut_ptr(),
            out.len() as u64,
        )
    };
    let expected = [7, 7, 5, 5, 4, 8, 8, 8, 6, 6];
    let mut out = [99; 10];
    let before = allocations::count();
    for start in 0..10 {
        for end in start + 1..=10 {
            out.fill(99);
            assert_eq!(run(&table, start as u64, &mut out[start..end]), OK);
            assert_eq!(out[start..end], expected[start..end]);
            assert!(out[..start].iter().chain(&out[end..]).all(|&x| x == 99));
        }
    }
    let used = allocations::count() - before;
    out.fill(99);
    assert_eq!(run(&table[..5], 0, &mut out[..9]), INVALID);
    assert_eq!(run(&table[1..], 1, &mut out[..6]), INVALID);
    table[5].z = 8;
    assert_eq!(run(&table, 0, &mut out[..4]), INVALID);
    table[5].z = 9;
    table[5].data = out.as_ptr();
    assert_eq!(run(&table, 0, &mut out[..4]), OVERLAP);
    assert_eq!(out, [99; 10]);
    assert_eq!(used, 0, "native descriptor storage must stay bounded");
}
