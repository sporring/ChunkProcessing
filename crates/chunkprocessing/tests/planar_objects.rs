use chunkprocessing::{morphology::*, ImageError, Shape, View, ViewMut, Window};
#[path = "../../../tests/support/allocations.rs"]
mod allocations;
type R = Result<(), ImageError>;

#[test]
fn labels_cross_owners_and_keep_first_occurrence() -> R {
    let s = Shape::new([3, 5])?;
    let a = [1u8, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1];
    let src = View::new(&a, s)?;
    let mut labels = [99u32; 16];
    let expected = [1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 2, 2];
    assert_eq!(
        connected_components_into(src, ViewMut::new(&mut labels, s)?)?,
        2
    );
    assert_eq!(&labels[..15], &expected);
    assert_eq!(labels[15], 99);
    let parts = [
        View::new(&[1, 0, 1, 1, 0, 0], Shape::new([3, 2])?)?,
        View::new(&[1, 0, 0, 1, 0, 0, 0, 1, 1], Shape::new([3, 3])?)?.at([0, 2])?,
    ];
    let split = Window::slabs(s, 1, &parts)?;
    let mut wide = [0u64; 15];
    let mut parents = [0u64; 9];
    assert_eq!(label_workspace_len(s)?, 9);
    assert_eq!(slab_parent_len::<u64>(s)?, 9);
    let before = allocations::count();
    assert_eq!(
        label_windowed_into(split, 1, &mut parents, ViewMut::new(&mut wide, s)?)?,
        2
    );
    assert_eq!(wide, expected.map(u64::from));
    assert_eq!(
        label_windowed_into(split, 2, &mut parents, ViewMut::new(&mut wide, s)?)?,
        1
    );
    assert_eq!(wide, a.map(u64::from));
    assert_eq!(before, allocations::count());
    assert_eq!(
        label_into(src, 3, ViewMut::new(&mut wide, s)?),
        Err(ImageError::Kernel)
    );
    assert_eq!(
        label_with_workspace_into(src, 1, &mut parents[..8], ViewMut::new(&mut wide, s)?),
        Err(ImageError::Workspace)
    );
    assert_eq!(
        label_windowed_into(
            Window::singleton(s, parts[0])?,
            1,
            &mut parents,
            ViewMut::new(&mut wide, s)?
        ),
        Err(ImageError::Coverage)
    );
    assert_eq!(wide, a.map(u64::from));
    let (mut starts, mut ends, mut present) = ([[0; 2]; 2], [[0; 2]; 2], [0; 2]);
    bounding_boxes_into(View::new(&labels, s)?, &mut starts, &mut ends, &mut present)?;
    assert_eq!(starts, [[0, 0], [2, 3]]);
    assert_eq!(ends, [[2, 3], [3, 5]]);
    Ok(())
}

#[test]
fn planar_border_closes_only_in_two_dimensions() -> R {
    let s = Shape::new([4, 5])?;
    let a = [0u8, 7, 0, 0, 0, 7, 7, 7, 7, 7, 7, 0, 7, 0, 7, 7, 7, 7, 0, 7];
    let mut out = [99; 20];
    fill_holes(View::new(&a, s)?, 0, 4, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out, a);
    let expected = [4, 7, 0, 0, 0, 7, 7, 7, 7, 7, 7, 4, 7, 4, 7, 7, 7, 7, 4, 7];
    fill_holes(View::new(&a, s)?, 2, 4, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out, expected);
    let parts = [
        View::new(&a[..15], Shape::new([3, 5])?)?,
        View::new(&a[15..], Shape::new([1, 5])?)?.at([3, 0])?,
    ];
    let mut labels = [0; 20];
    let mut parents = [0; 11];
    let mut sizes = [0; 11];
    out.fill(0);
    let before = allocations::count();
    fill_holes_windowed_into(
        Window::slabs(s, 0, &parts)?,
        2,
        4,
        &mut labels,
        &mut parents,
        &mut sizes,
        &mut out,
    )?;
    assert_eq!(before, allocations::count());
    assert_eq!(out, expected);
    let v = Shape::new([1, 4, 5])?;
    fill_holes(View::new(&a, v)?, 2, 4, ViewMut::new(&mut out, v)?)?;
    assert_eq!(out, a);
    let s = Shape::new([1, 4])?;
    fill_holes(View::new(&[0; 4], s)?, 4, 9, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out[..4], [9; 4]);
    remove_small_objects(View::new(&[2, 0, 8, 7], s)?, 1, ViewMut::new(&mut out, s)?)?;
    assert_eq!(out[..4], [0, 0, 8, 7]);
    Ok(())
}

#[test]
fn distances_match_exhaustive_search() -> R {
    let s = Shape::new([3, 4])?;
    let mut edt = [0.; 12];
    let mut signed = [0.; 12];
    for mask in 0u32..4096 {
        let a: [u8; 12] = std::array::from_fn(|i| ((mask >> i) & 1) as u8);
        let src = View::new(&a, s)?;
        let before = allocations::count();
        edt_with_workspace_into(src, &mut [[0.; 3]; 4], ViewMut::new(&mut edt, s)?)?;
        signed_distance_with_workspace_into(
            src,
            3,
            &mut [0.; 12],
            &mut [0.; 12],
            ViewMut::new(&mut signed, s)?,
        )?;
        assert_eq!(before, allocations::count());
        for i in 0..12usize {
            let d2 = |j: usize| (j % 4).abs_diff(i % 4).pow(2) + (j / 4).abs_diff(i / 4).pow(2);
            let e = (0..12)
                .filter(|&j| a[j] == 0)
                .map(d2)
                .min()
                .unwrap_or((1 + i / 4).pow(2) + (i % 4).pow(2));
            assert!((edt[i] - (e as f64).sqrt()).abs() < 1e-12);
            let d = (0..12).filter(|&j| a[j] != a[i]).map(d2).min().unwrap_or(9);
            if d >= 9 {
                assert!(signed[i].is_nan())
            } else {
                assert_eq!(
                    signed[i],
                    (d as f32).sqrt() * if a[i] == 0 { 1. } else { -1. }
                )
            }
        }
    }
    Ok(())
}

#[test]
fn row_strips_require_only_real_support() -> R {
    let s = Shape::new([12, 5])?;
    assert_eq!(distance_scratch_for(s, 2, 2)?, (30, 18));
    assert_eq!(distance_input_range(s, 5, 2, 2)?, 3..9);
    let mut a = [1u8; 60];
    a[21] = 0;
    a[37] = 0;
    let mut expected = [0.; 60];
    signed_distance_into(View::new(&a, s)?, 2, ViewMut::new(&mut expected, s)?)?;
    let mut out = [9.; 10];
    let target = Shape::new([2, 5])?;
    let mut plan = DistanceWorkspace::new(s, 2, 2)?;
    for end in [8, 9] {
        let win = Window::singleton(
            s,
            View::new(&a[15..], Shape::new([end - 3, 5])?)?.at([3, 0])?,
        )?;
        let before = allocations::count();
        let result = plan.signed_windowed_into(win, ViewMut::new(&mut out, target)?.at([5, 0])?);
        assert_eq!(before, allocations::count());
        if end == 8 {
            assert_eq!(result, Err(ImageError::Coverage));
            assert_eq!(out, [9.; 10]);
        } else {
            result?;
            for (x, y) in out.iter().zip(&expected[25..35]) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }
    let mut dst = [4.; 60];
    assert_eq!(
        edt_with_workspace_into(
            View::new(&a, s)?,
            &mut [[0.; 3]; 11],
            ViewMut::new(&mut dst, s)?
        ),
        Err(ImageError::Workspace)
    );
    assert_eq!(dst, [4.; 60]);
    Ok(())
}
