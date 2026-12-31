//! Compile each non-generic caller with the same target flags as its core.
use chunkprocessing::{
    convolve_axis_plane_into, derivatives::GaussianPartial, Axis, Boundary, Gaussian,
    GaussianNumerics, PlaneWindow, Shape, View, ViewMut,
};

type Call<'a> = Box<dyn Fn(&mut [f32], &mut [f32]) + 'a>;

pub fn prepare<'a>(
    case: &str,
    shape: [usize; 3],
    input: &'a [f32],
    taps: &'a [f32],
) -> (usize, Call<'a>) {
    let [d, h, w] = shape;
    if case.starts_with("axis") {
        let axis = match case.as_bytes()[4] {
            b'x' => Axis::X,
            b'y' => Axis::Y,
            b'z' => Axis::Z,
            _ => unreachable!(),
        };
        let domain = Shape::new(shape.map(|n| n as u64)).unwrap();
        let planes: Vec<_> = input.chunks_exact(h * w).collect();
        return (
            0,
            Box::new(move |dst, _| {
                let src = PlaneWindow::new(domain, 0, &planes).unwrap();
                for (z, out) in dst.chunks_exact_mut(h * w).enumerate() {
                    convolve_axis_plane_into(src, z, axis, taps, out).unwrap();
                }
            }),
        );
    }
    if case == "window" {
        let domain = Shape::new(shape.map(|n| n as u64)).unwrap();
        let sigma = if d == 1 { [0., 1., 1.] } else { [1.; 3] };
        let plan = Gaussian::new(sigma).unwrap();
        let src = chunkprocessing::Window::whole(input, domain).unwrap();
        let work = plan.required_workspace(domain).unwrap();
        return (
            work,
            Box::new(move |dst, work| {
                plan.convolve_windowed(src, work, ViewMut::new(dst, domain).unwrap())
                    .unwrap()
            }),
        );
    }
    if d == 1 {
        filter(case, [h, w], input)
    } else {
        filter(case, shape, input)
    }
}

fn filter<'a, const D: usize>(case: &str, dims: [usize; D], input: &'a [f32]) -> (usize, Call<'a>) {
    let shape = Shape::new(dims.map(|n| n as u64)).unwrap();
    let src = View::new(input, shape).unwrap();
    let boundary = if case.ends_with("_reflect") {
        Boundary::Reflect
    } else {
        Boundary::Constant(0.)
    };
    if case.starts_with('d') {
        let mut orders = [0; D];
        orders[D - 1] = if case == "dxx" { 2 } else { 1 };
        if case == "dz" {
            orders[0] = 1;
            orders[D - 1] = 0;
        }
        let plan = GaussianPartial::new([1.; D], orders)
            .unwrap()
            .boundary(boundary);
        let work = plan.required_workspace(shape).unwrap();
        (
            work,
            Box::new(move |dst, work| {
                plan.convolve_with_workspace(src, work, ViewMut::new(dst, shape).unwrap())
                    .unwrap()
            }),
        )
    } else {
        let mut options = if case == "compact" || case.starts_with("f32") {
            GaussianNumerics::COMPACT_F32
        } else {
            GaussianNumerics::FOUR_SIGMA_F64
        };
        if case == "f32_zyx" {
            options.order = chunkprocessing::PassOrder::Zyx;
        }
        if case == "f64_xyz" {
            options.order = chunkprocessing::PassOrder::Xyz;
        }
        let radius = case.starts_with("f32").then_some([4; D]);
        let plan = Gaussian::with_options([1.; D], radius, options)
            .unwrap()
            .boundary(boundary);
        let work = plan.required_workspace(shape).unwrap();
        (
            work,
            Box::new(move |dst, work| {
                plan.convolve_with_workspace(src, work, ViewMut::new(dst, shape).unwrap())
                    .unwrap()
            }),
        )
    }
}
