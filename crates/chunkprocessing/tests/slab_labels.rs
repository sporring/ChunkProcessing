use chunkprocessing::{morphology::*, ImageError, Shape};

// Independent flood fill with all six directions, numbered by first seed.
fn reference(mask: &[u8], [d, h, w]: [usize; 3]) -> Vec<usize> {
    let mut ids = vec![0; mask.len()];
    let mut n = 0;
    for seed in 0..mask.len() {
        if mask[seed] == 0 || ids[seed] != 0 {
            continue;
        }
        n += 1;
        ids[seed] = n;
        let mut stack = vec![seed];
        while let Some(i) = stack.pop() {
            for (stride, size) in [(1, w), (w, h), (w * h, d)] {
                let x = (i / stride) % size;
                for j in [
                    i.checked_sub(stride).filter(|_| x > 0),
                    (x + 1 < size).then_some(i + stride),
                ]
                .into_iter()
                .flatten()
                {
                    if mask[j] != 0 && ids[j] == 0 {
                        ids[j] = n;
                        stack.push(j);
                    }
                }
            }
        }
    }
    ids
}

fn verify<L: Label + Default>(mask: &[u8], dims: [usize; 3], piece: usize, expected: &[usize]) {
    let [_, h, w] = dims;
    let area = h * w;
    let shape = Shape::new([h as u64, w as u64]).unwrap();
    let mut all: Vec<(usize, Vec<L>)> = Vec::new();
    let mut global = vec![L::default()];
    for group in mask.chunks(area * piece) {
        let depth = group.len() / area;
        let len =
            slab_parent_len::<L>(Shape::new([depth as u64, h as u64, w as u64]).unwrap()).unwrap();
        assert_eq!(len, 1 + group.len().div_ceil(2));
        let mut parents = vec![L::checked(91).unwrap(); len + 1];
        let mut used = 0;
        let start = all.len();
        let offset = global.len() - 1;
        for plane in group.chunks_exact(area) {
            let prev = if all.len() == start {
                &[][..]
            } else {
                all.last().unwrap().1.as_slice()
            };
            let mut out = vec![L::default(); area];
            let LabelScan::Complete(n) =
                label_plane_into(plane, prev, shape, used, &mut parents[..len], &mut out).unwrap()
            else {
                panic!("bound too small")
            };
            used = n;
            all.push((offset, out));
        }
        let count = compact_labels(&mut parents[..=used]).unwrap();
        assert_eq!(parents[len].index(), 91);
        for (_, out) in &mut all[start..] {
            remap_labels(out, &parents[..=used], 0).unwrap();
        }
        global.resize(global.len() + count, L::default());
        if start > 0 {
            merge_label_faces(
                &all[start - 1].1,
                all[start - 1].0,
                &all[start].1,
                offset,
                &mut global,
            )
            .unwrap();
        }
    }
    assert_eq!(
        compact_labels(&mut global).unwrap(),
        *expected.iter().max().unwrap()
    );
    for ((offset, out), truth) in all.iter_mut().zip(expected.chunks_exact(area)) {
        for part in out.chunks_mut(5) {
            remap_labels(part, &global, *offset).unwrap();
        }
        assert!(out.iter().zip(truth).all(|(&x, &y)| x.index() == y));
    }
}

#[test]
fn partitions_match_flood_fill() {
    for dims in [
        [1, 1, 1],
        [9, 1, 3],
        [7, 4, 1],
        [7, 5, 9],
        [8, 6, 8],
        [65, 2, 3],
    ] {
        let [d, h, w] = dims;
        for pattern in 0..7 {
            let mut seed = 1234567u32;
            let mask: Vec<_> = (0..d * h * w)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let (z, y, x) = (i / (w * h), i / w % h, i % w);
                    match pattern {
                        0 => 0,
                        1 => 255,
                        2 => ((x + y + z + 1) % 2) as u8,
                        3 => u8::from(x == 0 || x == w - 1 || z == d - 1),
                        4 => u8::from(z % 3 != 1 && x == z % w),
                        _ => u8::from(seed % 10 < pattern),
                    }
                })
                .collect();
            let truth = reference(&mask, dims);
            for size in [1, 2, 3, d] {
                verify::<u32>(&mask, dims, size, &truth);
                verify::<u64>(&mask, dims, size, &truth);
            }
        }
    }
}

#[test]
fn retry_and_validation() {
    use ImageError::*;
    let shape = Shape::new([1, 3]).unwrap();
    let mut parents = [0u32, 0, 0, 55];
    let mut out = [88; 3];
    assert_eq!(
        label_plane_into(&[1, 0, 1], &[], shape, 0, &mut parents[..2], &mut out),
        Ok(LabelScan::Insufficient(2))
    );
    assert_eq!(out, [88; 3]);
    assert_eq!(parents, [0, 0, 0, 55]);
    assert_eq!(
        label_plane_into(&[1, 0, 1], &[], shape, 0, &mut parents[..3], &mut out),
        Ok(LabelScan::Complete(2))
    );
    let prev = out;
    assert_eq!(
        label_plane_into(&[1; 3], &prev, shape, 2, &mut parents[..3], &mut out),
        Ok(LabelScan::Complete(2))
    );
    assert_eq!(compact_labels(&mut parents[..3]), Ok(1));
    assert_eq!(parents, [0, 1, 1, 55]);
    let mut state = [0u32, 0, 0];
    assert_eq!(
        label_plane_into(&[1, 0, 1], &[0, 4, 0], shape, 0, &mut state[..1], &mut out),
        Err(Bounds)
    );
    assert_eq!(
        label_plane_into(&[1; 2], &[], shape, 0, &mut state, &mut out),
        Err(Buffer)
    );
    assert!(label_plane_into(&[1; 3], &[], shape, 1, &mut state, &mut out).is_err());
    assert!(label_plane_into(&[1; 3], &[0, 0, 1], shape, 0, &mut state, &mut out).is_err());
    assert!(merge_label_faces(&[1], 0, &[2], 1, &mut state).is_err());
    assert!(merge_label_faces(&[1], 1, &[1], 0, &mut state).is_err());
    assert!(merge_label_faces(&[1], 0, &[1, 0], 1, &mut state).is_err());
    for mut bad in [[0u32, 2, 1], [0, 0, 2], [9, 0, 0]] {
        let saved = bad;
        assert!(compact_labels(&mut bad).is_err());
        assert_eq!(bad, saved);
        assert!(merge_label_faces(&[1], 0, &[1], 1, &mut bad).is_err());
    }
    assert!(remap_labels(&mut [3], &state, 0).is_err());
    assert!(remap_labels(&mut [1], &state, usize::MAX).is_err());
    let mut ids = [0, 1, 2];
    remap_labels(&mut ids, &[0, u64::MAX, 1u64 << 50], 0).unwrap();
    assert_eq!(ids, [0, u64::MAX, 1u64 << 50]);
    assert!(remap_labels(&mut [u64::MAX], &[0, 1], 1).is_err());
    assert_eq!(
        slab_parent_len::<u32>(Shape::new([1, 1, 1 << 33]).unwrap()),
        Err(Overflow)
    );
}

#[test]
fn retry_after_multiple_planes_preserves_the_forest() {
    let shape = Shape::new([1, 5]).unwrap();
    let previous = [1u64, 0, 2, 0, 0];
    let mut table = [0u64, 0, 0, 99];
    let mut out = [77; 5];
    let mask = [1, 1, 1, 0, 1];
    assert_eq!(
        label_plane_into(&mask, &previous, shape, 2, &mut table[..3], &mut out),
        Ok(LabelScan::Insufficient(3))
    );
    assert_eq!(table, [0, 0, 0, 99]);
    assert_eq!(out, [77; 5]);
    assert_eq!(
        label_plane_into(&mask, &previous, shape, 2, &mut table, &mut out),
        Ok(LabelScan::Complete(3))
    );
    assert_eq!(compact_labels(&mut table), Ok(2));
    remap_labels(&mut out, &table, 0).unwrap();
    assert_eq!(out, [1, 1, 1, 0, 2]);
}
