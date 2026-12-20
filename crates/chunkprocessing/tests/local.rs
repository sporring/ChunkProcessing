use chunkprocessing::{filters::*, intensity::*, reductions::*, *};
#[test]
fn minimum_seams() {
    let a = [1, 4, 2, 9, 3];
    for cut in 1..5 {
        let v = [
            ImageView::new(&a, [cut]).unwrap(),
            ImageView::new(&a[cut as usize..], [5 - cut])
                .unwrap()
                .at([cut])
                .unwrap(),
        ];
        let mut b = [77; 6];
        minimum_into(
            Window::slabs(Shape::new([5]).unwrap(), 0, &v).unwrap(),
            [true],
            ImageViewMut::new(&mut b, [5]).unwrap(),
        )
        .unwrap();
        assert_eq!(b, [1, 1, 2, 2, 3, 77]);
    }
}
#[test]
fn box_and_differences() {
    let src = Window::whole(&[3., 6., 9.], [1, 1, 3]).unwrap();
    let mut dst = [0.; 3];
    let plan = box_filter([0, 0, 1]).unwrap();
    plan.apply_f32(
        src,
        ImageViewMut::new(&mut dst, [1, 1, 3]).unwrap(),
        &mut [0.; 6],
    )
    .unwrap();
    assert_eq!(dst, [3., 6., 5.]);
    for order in 1..=6 {
        let signal: Vec<f32> = (-3..=3).map(|x| (x as f32).powi(order as i32)).collect();
        let mut out = [0.];
        derivative_into(
            Window::whole(&signal, [1, 1, 7]).unwrap(),
            2,
            order,
            ImageViewMut::new(&mut out, [1; 3])
                .unwrap()
                .at([0, 0, 3])
                .unwrap(),
        )
        .unwrap();
        assert_eq!(out[0], [-1., 2., -6., 24., -120., 720.][order - 1]);
    }
    assert!(box_filter([0, usize::MAX, 0]).is_err());
}
#[test]
fn sobel_grid_median_and_missing_coverage() {
    let a: Vec<_> = (0..125).map(|i| (i % 5) as f32).collect();
    let parts: Vec<_> = a
        .as_chunks::<25>()
        .0
        .iter()
        .enumerate()
        .map(|(i, p)| {
            ImageView::new(p, [1, 5, 5])
                .unwrap()
                .at([i as u64, 0, 0])
                .unwrap()
        })
        .collect();
    let shape = Shape::new([5; 3]).unwrap();
    let grid = Window::grid(shape, [1, 5, 5], &parts).unwrap();
    let mut out = [99.; 2];
    fn point(s: &mut [f32]) -> ImageViewMut<'_, f32, 3> {
        ImageViewMut::new(s, [1; 3]).unwrap().at([2; 3]).unwrap()
    }
    sobel_into(grid, point(&mut out)).unwrap();
    assert_eq!(out, [2., 99.]);
    median_into(grid, 1, point(&mut out), &mut [0.; 27]).unwrap();
    assert_eq!(out[0], 2.);
    let only = Window::dense(shape, parts[2]).unwrap();
    assert_eq!(sobel_into(only, point(&mut out)), Err(ImageError::Coverage));
    assert_eq!(
        median_into(grid, 1, point(&mut out), &mut [0.; 26]),
        Err(ImageError::Workspace)
    );
    assert_eq!(out, [2., 99.]);
    let mut b = [99u8];
    median_into(
        Window::whole(&[7], [1; 3]).unwrap(),
        1,
        ImageViewMut::new(&mut b, [1; 3]).unwrap(),
        &mut [0; 27],
    )
    .unwrap();
    assert_eq!(b, [7]);
}
#[test]
fn intensity_contract() {
    use Operand::*;
    let a = [2., 4.];
    let mut b = [0.; 2];
    arithmetic_into(Scalar(8.), Samples(&a), Arithmetic::Divide, &mut b).unwrap();
    assert_eq!(b, [4., 2.]);
    assert!(arithmetic_into(Samples(&a), Samples(&[1., 0.]), Arithmetic::Divide, &mut b).is_err());
    assert_eq!(b, [4., 2.]);
    arithmetic_into(Samples(&a), Scalar(8.), Arithmetic::Subtract, &mut b).unwrap();
    assert_eq!(b, [-6., -4.]);
    let mut m = [0; 2];
    for (op, expected) in [
        (Relation::Less, [1, 0]),
        (Relation::Equal, [0, 1]),
        (Relation::LessEqual, [1, 1]),
        (Relation::NotEqual, [1, 0]),
        (Relation::Greater, [0, 0]),
        (Relation::GreaterEqual, [0, 1]),
    ] {
        compare_into(&a, &[3., 4.], op, &mut m).unwrap();
        assert_eq!(m, expected);
    }
    mask_into(&a, &m, -1., &mut b).unwrap();
    assert_eq!(b, [-1., 4.]);
    range_into(&a, [2., 4.], &mut m).unwrap();
    assert_eq!(m, [1, 1]);
    logic_into(&[3, 1], &[1, 1], Logic::Xor, &mut m).unwrap();
    assert_eq!(m, [2, 0]);
    not_into(&[255, 0], &mut m).unwrap();
    assert_eq!(m, [0, 1]);
    cast_into(&[0u16, 65535], &mut b).unwrap();
    assert_eq!(b, [0., 65535.]);
}
#[test]
fn distributions() {
    let mut bins = [0; 256];
    histogram_into(&[-128i8, 0, 127, -128], &mut bins).unwrap();
    assert_eq!([bins[0], bins[128], bins[255]], [2, 1, 1]);
    let mut counts = [0; 3];
    let keys = [0., 5., 10.];
    binned_into(&[-1., 0., 4., 5., 10., 20., f64::NAN], &keys, &mut counts).unwrap();
    assert_eq!(counts, [3, 1, 2]);
    assert!(merge_counts(&mut counts, &[1, 1, u64::MAX]).is_err());
    assert_eq!(counts, [3, 1, 2]);
    for estimate in [otsu, moments] {
        assert_eq!(estimate(&keys, &[3, 0, 3]).unwrap(), 5.);
        assert_eq!(estimate(&keys, &[0, 1, 0]).unwrap(), 5.);
        assert!(estimate(&keys, &[0; 3]).is_err());
    }
    assert_eq!(quantile(&keys, &[3, 0, 3], 0.5).unwrap(), 0.);
    assert_eq!(quantile(&keys, &[3, 0, 3], 1.).unwrap(), 10.);
    assert_eq!(otsu(&keys, &[1, 1, 1]).unwrap(), 2.5);
    for cut in 0..=3 {
        let a = [0., 2., 4.];
        let mut s = Statistics::from_samples(&a[..cut]);
        s.merge(Statistics::from_samples(&a[cut..])).unwrap();
        assert_eq!(
            (
                s.count,
                s.min,
                s.max,
                s.sum,
                s.mean,
                s.variance(),
                s.std_dev()
            ),
            (3, 0., 4., 6., 2., 4., 2.)
        );
    }
}

#[test]
fn explicit_narrowing_and_unary() {
    let source = [
        -1.,
        0.5,
        1.5,
        2.5,
        255.7,
        65536.,
        f32::INFINITY,
        f32::NAN,
        f32::NEG_INFINITY,
    ];
    let mut a = [1; 9];
    let mut b = [1; 9];
    cast_u8_into(&source, &mut a).unwrap();
    cast_u16_into(&source, &mut b).unwrap();
    assert_eq!(a, [0, 0, 2, 2, 255, 255, 255, 0, 0]);
    assert_eq!(b, [0, 0, 2, 2, 256, 65535, 65535, 0, 0]);
    let mut c = [0.; 2];
    unary_into(&[2., -3.], Unary::ShiftScale(3., 4.), &mut c).unwrap();
    assert_eq!(c, [20., 0.]);
    assert!(unary_into(&[0., 1.], Unary::Clamp(2., 0.), &mut c).is_err());
    assert_eq!(c, [20., 0.]);
}
#[test]
fn sobel_borrowed_x_seams() {
    let [d, h, w] = [3, 4, 131];
    let data: Vec<_> = (0..d * h * w).map(|i| (i % 19) as f32).collect();
    let dims = [d, h, w];
    for split in [1, 64, 130] {
        let parts = [
            ImageView::strided(&data, [d, h, split], [524, 131, 1]).unwrap(),
            ImageView::strided(&data[split as usize..], [d, h, w - split], [524, 131, 1])
                .unwrap()
                .at([0, 0, split])
                .unwrap(),
        ];
        let src = Window::slabs(Shape::new(dims).unwrap(), 2, &parts).unwrap();
        let mut out = vec![0.; data.len()];
        sobel_into(src, ImageViewMut::new(&mut out, dims).unwrap()).unwrap();
        for (i, &v) in out.iter().enumerate() {
            let p = [i / 524, i / 131 % 4, i % 131];
            let mut grad = [0f32; 3];
            for t in 0..27 {
                let q = [t / 9, t / 3 % 3, t % 3];
                let idx = std::array::from_fn::<_, 3, _>(|j| (p[j] + q[j]).wrapping_sub(1));
                if (0..3).any(|j| idx[j] >= dims[j] as usize) {
                    continue;
                }
                let a = data[idx[0] * 524 + idx[1] * 131 + idx[2]];
                for axis in 0..3 {
                    let weights = [0.25, 0.5, 0.25];
                    grad[axis] += a
                        * [-1., 0., 1.][q[axis]]
                        * weights[q[(axis + 1) % 3]]
                        * weights[q[(axis + 2) % 3]];
                }
            }
            assert_eq!(v, grad.iter().map(|g| g * g).sum::<f32>().sqrt());
        }
    }
}

#[test]
fn ordered_reductions() {
    let mut bins = [0; 256];
    bins[1] = 2;
    bins[3] = 2;
    let mut eq = Equalizer::new(&bins, [0., 8.]).unwrap();
    let mut dst = [99; 6];
    eq.apply_u8(&[1], &mut dst[..1]).unwrap();
    eq.apply_u8(&[1, 2, 3, 3, 1], &mut dst[1..]).unwrap();
    assert_eq!(dst, [1, 3, 4, 5, 7, 1]);
    eq.reset();
    eq.apply_u8(&[1], &mut dst[..1]).unwrap();
    assert_eq!(dst[0], 1);
    assert!(eq.apply_u16(&[1], &mut [0]).is_err());
    for (op, expected) in [
        (Projection::Identity, 1.),
        (Projection::Abs, 7.),
        (Projection::Square, 25.),
    ] {
        let mut sum = [0.];
        for p in [-3, 4] {
            accumulate_projection(&[p], op, &mut sum).unwrap();
        }
        assert_eq!(sum, [expected]);
    }
}

#[test]
fn pointwise_binding_arithmetic() {
    use chunkprocessing::intensity::{
        arithmetic_into, threshold_u8_into, Arithmetic::*, Operand::*,
    };
    let mut out = [0.; 4];
    let a = [0., -0., f32::NAN, 2.];
    let b = [-0., 0., 3., f32::NAN];
    for op in [MinimumRight, MaximumRight] {
        arithmetic_into(Samples(&a), Samples(&b), op, &mut out).unwrap();
        assert_eq!(out.map(f32::to_bits), b.map(f32::to_bits));
    }
    arithmetic_into(Scalar(1.), Samples(&a), DivideIeee, &mut out).unwrap();
    assert_eq!(&out[..2], &[f32::INFINITY, f32::NEG_INFINITY]);
    assert!(out[2].is_nan());
    assert_eq!(out[3], 0.5);
    let mut mask = [9; 4];
    threshold_u8_into(&[0, 1, 2, 255], 2, &mut mask).unwrap();
    assert_eq!(mask, [0, 0, 1, 1]);
}

#[test]
fn sobel_fuses_squared_components_in_xyz_order() {
    // Each face impulse contributes one quarter of its value to one component.
    // Scalar fmaf and sqrtf give 1105327220. Split squares give 1105327219.
    let mut input = [0.; 27];
    for (i, bits) in [(14, 1099401096), (16, 1097674029), (22, 1099462776)] {
        input[i] = 4. * f32::from_bits(bits);
    }
    let mut dst = [0.; 27];
    sobel_into(
        Window::whole(&input, [3; 3]).unwrap(),
        ImageViewMut::new(&mut dst, [3; 3]).unwrap(),
    )
    .unwrap();
    assert_eq!(dst[13].to_bits(), 1105327220);
}
