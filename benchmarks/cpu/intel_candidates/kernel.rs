use chunkprocessing::{
    derivatives::*, resampling::*, Boundary, Shape, StructureTensor, SymmetricMatrix2,
    SymmetricMatrix3, View, ViewMut,
};
type Op<'a, T> = (usize, Box<dyn Fn(&mut [T], &mut [f32]) + 'a>);
pub fn prepare<'a>(
    case: &'a str,
    s: [usize; 3],
    a: &'a [f32],
    mats: [&'a [f32]; 6],
) -> Op<'a, f32> {
    let [d, h, w] = s.map(|i| i as u64);
    let m = SymmetricMatrix3::from_array(mats);
    match case {
        "harris" => {
            return (
                0,
                Box::new(move |dst, _| harris_response3_into(m, 0.005, dst).unwrap()),
            )
        }
        "forstner" => {
            return (
                0,
                Box::new(move |dst, _| forstner_response3_into(m, dst).unwrap()),
            )
        }
        "blob" | "tube" => {
            let kind = if case == "blob" {
                HessianResponse::Blob
            } else {
                HessianResponse::Tube
            };
            return (
                0,
                Box::new(move |dst, _| hessian_response3_into(m, kind, 1., dst).unwrap()),
            );
        }
        "eigen" => {
            return (
                0,
                Box::new(move |dst, _| {
                    let mut chunks = dst.chunks_exact_mut(a.len());
                    m.eigenvalues_into(std::array::from_fn(|_| chunks.next().unwrap()))
                        .unwrap()
                }),
            )
        }
        "affine" if d == 1 => {
            let shape = Shape::new([h, w]).unwrap();
            let src = View::new(a, shape).unwrap();
            return (
                0,
                Box::new(move |dst, _| {
                    affine_plane_into(
                        src,
                        [[1., 0., 0.25], [0., 1., 0.5]],
                        Interpolation::Linear,
                        ViewMut::new(dst, shape).unwrap(),
                    )
                    .unwrap()
                }),
            );
        }
        "affine" => {
            let shape = Shape::new([d, h, w]).unwrap();
            let src = View::new(a, shape).unwrap();
            return (
                0,
                Box::new(move |dst, _| {
                    affine_into(
                        src,
                        [[1., 0., 0., 0.25], [0., 1., 0., 0.5], [0., 0., 1., 0.75]],
                        0.,
                        ViewMut::new(dst, shape).unwrap(),
                    )
                    .unwrap()
                }),
            );
        }
        _ => {}
    }
    macro_rules! spatial {
        ($dims:expr,$matrix:ident) => {{
            let shape = Shape::new($dims).unwrap();
            let src = View::new(a, shape).unwrap();
            let plan = StructureTensor::new(None, (case == "smooth").then_some((1., 1))).unwrap();
            let size = if matches!(case, "tensor" | "smooth") {
                plan.required_workspace(shape, src.region()).unwrap()
            } else {
                0
            };
            (
                size,
                Box::new(move |dst: &mut [f32], work: &mut [f32]| {
                    match case {
                        "sobel" => sobel_into(src, ViewMut::new(dst, shape).unwrap()),
                        "partial" => {
                            partial_into(src, $dims.len() - 2, 1, ViewMut::new(dst, shape).unwrap())
                        }
                        _ => {
                            let mut chunks = dst.chunks_exact_mut(a.len());
                            let field = $matrix::from_array(std::array::from_fn(|_| {
                                ViewMut::new(chunks.next().unwrap(), shape).unwrap()
                            }));
                            if case == "hessian" {
                                hessian_into(src, Boundary::Constant(0.), field)
                            } else {
                                plan.apply_with_workspace(src, work, field)
                            }
                        }
                    }
                    .unwrap()
                }),
            )
        }};
    }
    if d == 1 {
        spatial!([h, w], SymmetricMatrix2)
    } else {
        spatial!([d, h, w], SymmetricMatrix3)
    }
}
macro_rules! conv {
    ($name:ident,$t:ty,$wt:ty) => {
        pub fn $name<'a>(s: [usize; 3], a: &'a [$t], k: &'a [$wt]) -> Op<'a, $t> {
            let [d, h, w] = s.map(|i| i as u64);
            macro_rules! fixed {
                ($dims:expr) => {{
                    let shape = Shape::new($dims).unwrap();
                    let src = View::new(a, shape).unwrap();
                    let taps = View::new(k, Shape::new($dims.map(|_| 3)).unwrap()).unwrap();
                    (
                        0,
                        Box::new(move |dst: &mut [$t], _: &mut [f32]| {
                            chunkprocessing::convolve_into(
                                src,
                                taps,
                                ViewMut::new(dst, shape).unwrap(),
                            )
                            .unwrap()
                        }),
                    )
                }};
            }
            if d == 1 {
                fixed!([h, w])
            } else {
                fixed!([d, h, w])
            }
        }
    };
}
conv!(conv_u16, u16, f32);
conv!(conv_i32, i32, f32);
conv!(conv_f64, f64, f64);
