use chunkprocessing::{geometry::*, tensor::*, *};
#[test]
fn crop_resize_affine() {
    let a: Vec<_> = (0..27)
        .map(|i| (i % 3 + 10 * (i / 3 % 3) + 100 * (i / 9)) as f32)
        .collect();
    let src = Window::whole(&a, [3; 3]).unwrap();
    let mut b = [0.; 3];
    crop_into(
        src,
        [1, 1, 0],
        ImageViewMut::new(&mut b, [1, 1, 3]).unwrap(),
    )
    .unwrap();
    assert_eq!(b, [110., 111., 112.]);
    let map = [[1., 0., 0., 0.], [0., 1., 0., 0.5], [0., 0., 1., 0.5]];
    affine_into(src, map, -1., ImageViewMut::new(&mut b, [1, 1, 3]).unwrap()).unwrap();
    assert_eq!(b, [55., 56., -1.]);
    assert!(affine_into(
        src,
        [[0.; 4]; 3],
        0.,
        ImageViewMut::new(&mut b, [1, 1, 3]).unwrap()
    )
    .is_err());
    let partial = Window::dense(src.shape(), ImageView::new(&a, [1, 3, 3]).unwrap()).unwrap();
    assert_eq!(
        affine_into(
            partial,
            map,
            0.,
            ImageViewMut::new(&mut b, [1, 1, 3]).unwrap()
        ),
        Err(ImageError::Coverage)
    );
    assert_eq!(b, [55., 56., -1.]);
    for (mode, mid) in [(Interpolation::Linear, 5.), (Interpolation::Nearest, 10.)] {
        resize_into(
            Window::whole(&[0., 10.], [1, 1, 2]).unwrap(),
            Shape::new([1, 1, 3]).unwrap(),
            mode,
            ImageViewMut::new(&mut b, [1, 1, 3]).unwrap(),
        )
        .unwrap();
        assert_eq!(b, [0., mid, 10.]);
    }
}
#[test]
fn matrix_and_pca() {
    let (d, q) = eigen3([1., 0., 0., 3., 0., 2.]).unwrap();
    assert_eq!(d, [3., 2., 1.]);
    assert_eq!(q[0][1].abs(), 1.);
    let (d, q) = eigen3([2., 1., 0., 2., 0., 1.]).unwrap();
    for (i, v) in q.iter().enumerate() {
        let [x, y, z] = *v;
        assert!((d[i] - [3., 1., 1.][i]).abs() < 1e-10);
        assert!((2. * x + y - d[i] * x).abs() < 1e-10 && (2. * y + x - d[i] * y).abs() < 1e-10);
        assert!((x * x + y * y + z * z - 1.).abs() < 1e-10);
        for b in &q[..i] {
            assert!((b[0] * x + b[1] * y + b[2] * z).abs() < 1e-10)
        }
    }
    let mut p = Pca::new(3).unwrap();
    let mut m = [0.; 9];
    assert!(p.covariance_into(&mut m).is_err());
    p.update(&[&[0f32], &[0.], &[0.]]).unwrap();
    p.update(&[&[2f32], &[0.], &[0.]]).unwrap();
    p.covariance_into(&mut m).unwrap();
    assert_eq!(m, [1., 0., 0., 0., 0., 0., 0., 0., 0.]);
    let mut v = [0.; 3];
    p.solve_into(&mut v, &mut m, &mut [0.; 9]).unwrap();
    assert_eq!(v, [1., 0., 0.]);
    let mut p = Pca::new(2).unwrap();
    p.update(&[&[0., 2.], &[0., 4.]]).unwrap();
    p.solve_into(&mut v[..2], &mut m[..4], &mut [0.; 4])
        .unwrap();
    assert!((v[0] - 5.).abs() < 1e-10 && v[1].abs() < 1e-10);
}
#[test]
fn tensor_uses_global_halo() {
    let a: Vec<_> = (0..729).map(|i| (i % 9) as f32).collect();
    let s = Shape::new([9; 3]).unwrap();
    let out = Region::new([4, 0, 0], [1, 9, 9]).unwrap();
    let plan = TensorPlan::new(Some((1., 1)), Some((1., 1))).unwrap();
    let n = plan.workspace_len(s, out).unwrap();
    assert_eq!(
        n,
        plan.workspace_len(Shape::new([900, 9, 9]).unwrap(), out)
            .unwrap()
    );
    let mut work = vec![0.; n];
    let mut data = [[77.; 81]; 6];
    let pieces: Vec<_> = a
        .as_chunks::<81>()
        .0
        .iter()
        .enumerate()
        .map(|(i, x)| {
            ImageView::new(x, [1, 9, 9])
                .unwrap()
                .at([i as u64, 0, 0])
                .unwrap()
        })
        .collect();
    for first in [2, 1] {
        let src = Window::slabs(s, 0, &pieces[first..8]).unwrap();
        let dst = data.each_mut().map(|x| {
            ImageViewMut::new(x, [1, 9, 9])
                .unwrap()
                .at([4, 0, 0])
                .unwrap()
        });
        let res = plan.apply_into(src, dst, &mut work);
        if first == 2 {
            assert_eq!(res, Err(ImageError::Coverage));
            assert_eq!(data, [[77.; 81]; 6]);
        } else {
            res.unwrap();
        }
    }
    for (i, v) in data.iter().enumerate() {
        assert!((v[40] - if i == 0 { 1. } else { 0. }).abs() < 1e-5);
    }
}

#[test]
fn tensor_uneven_output_matches_whole() {
    let dims = [7, 4, 5];
    let shape = Shape::new(dims).unwrap();
    let input: Vec<_> = (0..140).map(|i| (i * 73 % 31) as f32 - 15.).collect();
    let plan = TensorPlan::new(Some((1., 2)), Some((1., 1))).unwrap();
    let src = Window::whole(&input, dims).unwrap();
    let mut whole = [[0.; 140]; 6];
    let mut scratch = vec![0.; plan.workspace_len(shape, src.region()).unwrap()];
    plan.apply_into(
        src,
        whole
            .each_mut()
            .map(|p| ImageViewMut::new(p, dims).unwrap()),
        &mut scratch,
    )
    .unwrap();
    let mut result = [[0.; 140]; 6];
    for start in [0usize, 3, 6] {
        let depth = (7 - start).min(3);
        let dst = result.each_mut().map(|p| {
            ImageViewMut::new(&mut p[start * 20..], [depth as u64, 4, 5])
                .unwrap()
                .at([start as u64, 0, 0])
                .unwrap()
        });
        plan.apply_into(src, dst, &mut scratch).unwrap();
    }
    assert_eq!(whole, result);
}

#[test]
fn resize_repeats_singleton_axes_even_for_positioned_outputs() {
    for mode in [Interpolation::Nearest, Interpolation::Linear] {
        for dims in [[1, 1, 3], [1, 3, 1], [3, 1, 1]] {
            let axis = dims.iter().position(|&n| n == 3).unwrap();
            let src = Window::whole(&[1., 2., 3.], dims).unwrap();
            let shape = Shape::new([3; 3]).unwrap();
            let mut out = [0.; 27];
            resize_into(
                src,
                shape,
                mode,
                ImageViewMut::new(&mut out, [3; 3]).unwrap(),
            )
            .unwrap();
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(v, (1 + [i / 9, i / 3 % 3, i % 3][axis]) as f32);
            }
            let mut last = [0.];
            resize_into(
                src,
                shape,
                mode,
                ImageViewMut::new(&mut last, [1; 3])
                    .unwrap()
                    .at([2; 3])
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(last, [3.]);
        }
        let mut out = [0.; 9];
        resize_into(
            Window::whole(&[7.], [1; 3]).unwrap(),
            Shape::new([1, 3, 3]).unwrap(),
            mode,
            ImageViewMut::new(&mut out, [1, 3, 3]).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [7.; 9]);
    }
}
