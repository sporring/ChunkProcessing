use chunkprocessing::{
    geometry::{marching_tetrahedra_padded_plane_into, SurfaceArea},
    types::Triangle,
    ImageError, Point3, Scalar, Shape, View,
};

fn p(x: f64, y: f64, z: f64) -> Point3<f64> {
    Point3 { x, y, z }
}
fn origins(z: f64) -> [Point3<f64>; 2] {
    [p(0., 0., z), p(0., 0., z + 1.)]
}
fn batch_volume<T: Scalar>(
    src: &[T],
    [d, h, w]: [usize; 3],
    iso: f64,
    capacity: usize,
) -> Vec<Triangle<f64>> {
    let shape = Shape::new([h as u64, w as u64]).unwrap();
    let data: Vec<_> = src.chunks_exact(h * w).map(|p| p.to_vec()).collect();
    let mut result = vec![];
    let guard = Triangle {
        a: p(111., 222., 333.),
        b: p(0., 1., 2.),
        c: p(3., 4., 5.),
    };
    let mut out = vec![guard; capacity + 2];
    for z in 0..=d {
        let planes = [z.checked_sub(1), (z < d).then_some(z)]
            .map(|i| i.map(|i| View::new(&data[i], shape).unwrap()));
        let mut cursor = 0;
        loop {
            out.fill(guard);
            let batch = marching_tetrahedra_padded_plane_into(
                planes,
                origins(z as f64 - 1.),
                iso,
                cursor,
                &mut out[1..=capacity],
            )
            .unwrap();
            assert_eq!(out[0], guard);
            assert!(out[1 + batch.written..].iter().all(|&t| t == guard));
            result.extend_from_slice(&out[1..1 + batch.written]);
            let Some(next) = batch.next_cell else { break };
            assert!(next > cursor && next < (w + 1) * (h + 1));
            cursor = next;
        }
    }
    result
}

#[test]
fn isolated_voxel_has_closed_boundary_and_reference_winding() {
    let v = View::new(&[1_u8], Shape::new([1; 3]).unwrap()).unwrap();
    let mesh = v.marching_tetrahedra_padded(0.5).unwrap();
    assert_eq!(mesh.len(), 24);
    assert_eq!(
        mesh[0],
        Triangle {
            a: p(-0.5, -0.5, -0.5),
            b: p(0., -0.5, 0.),
            c: p(0., -0.5, -0.5)
        }
    );
    let mut edges = std::collections::BTreeMap::new();
    for &Triangle { a, b, c } in &mesh {
        for [u, v] in [[a, b], [b, c], [c, a]] {
            let mut edge = [u, v].map(|q| q.xyz().map(|x| (x * 2.) as i32));
            edge.sort();
            *edges.entry(edge).or_insert(0) += 1;
        }
    }
    assert!(edges.values().all(|&count| count == 2));
    assert_eq!(mesh, batch_volume(&[1u8], [1; 3], 0.5, 12));
    let tied = v.marching_tetrahedra_padded(1.).unwrap();
    assert_eq!(tied.len(), 24);
    assert_eq!(tied.surface_area([1.; 3]).unwrap(), 0.);
    assert!(v.marching_tetrahedra_padded(0.).unwrap().is_empty());
    assert!(v.marching_tetrahedra_padded(1.1).unwrap().is_empty());
}

#[test]
fn two_inside_vertex_order_midpoint_and_translated_origins() {
    let s = Shape::new([2, 2]).unwrap();
    let lower = View::new(&[1., 0., 0., 0.], s).unwrap();
    let upper = View::new(&[0., 0., 0., 1.], s).unwrap();
    let mut out = [Triangle::default(); 12];
    let origins = [p(10., 20., 30.), p(10., 20., 31.)];
    let batch = marching_tetrahedra_padded_plane_into(
        [Some(lower), Some(upper)],
        origins,
        0.5,
        4,
        &mut out,
    )
    .unwrap();
    assert_eq!((batch.written, batch.next_cell), (12, Some(5)));
    assert_eq!(
        out[0],
        Triangle {
            a: p(10.5, 20., 30.5),
            b: p(11., 20.5, 31.),
            c: p(11., 20.5, 30.5)
        }
    );
    assert_eq!(
        out[1],
        Triangle {
            a: out[0].a,
            b: out[0].c,
            c: p(10.5, 20., 30.)
        }
    );
    let tiny = View::new(&[1e-14], Shape::new([1; 3]).unwrap()).unwrap();
    assert_eq!(
        tiny.marching_tetrahedra_padded(1e-15).unwrap()[0].a,
        p(-0.5, -0.5, -0.5)
    );
    let lo = View::new(&[-f64::MAX; 4], s).unwrap();
    let hi = View::new(&[f64::MAX; 4], s).unwrap();
    marching_tetrahedra_padded_plane_into([Some(lo), Some(hi)], origins, 0., 4, &mut out).unwrap();
    assert_eq!(out[0].a.z, 30.5);
}

#[test]
fn volume_and_independent_planes_agree_for_every_type_and_capacity() {
    let shape = Shape::new([3, 4, 5]).unwrap();
    let src: [u8; 60] = std::array::from_fn(|i| ((i * 17 + 2) % 11) as u8);
    let mesh = View::new(&src, shape)
        .unwrap()
        .marching_tetrahedra_padded(5.25)
        .unwrap();
    assert!(mesh.len() > 50);
    macro_rules! check {($($t:ty),*)=>{$({
        let data=src.map(|x|x as $t);
        assert_eq!(View::new(&data,shape).unwrap().marching_tetrahedra_padded(5.25).unwrap(),mesh);
        for n in [12,13,39,512] {assert_eq!(batch_volume(&data,[3,4,5],5.25,n),mesh);}
    })*}}
    check!(u8, i8, u16, i16, u32, i32, f32, f64);
}

#[test]
fn mesh_validation_precedes_mutation() {
    let s = Shape::new([2, 3]).unwrap();
    let v = View::new(&[1f32; 6], s).unwrap();
    let other = View::new(&[1.; 6], Shape::new([3, 2]).unwrap()).unwrap();
    let mut out = [Triangle::default(); 12];
    for (planes, org, iso, start, n) in [
        ([None, None], origins(0.), 0.5, 0, 12),
        ([Some(v), Some(other)], origins(0.), 0.5, 0, 12),
        ([Some(v), None], origins(0.), f64::NAN, 0, 12),
        ([Some(v), None], origins(0.), 0.5, 0, 11),
        ([Some(v), None], origins(0.), 0.5, 12, 12),
        ([Some(v), None], origins(0.1), 0.5, 0, 12),
        ([Some(v), None], origins(f64::MAX), 0.5, 0, 12),
        ([Some(v.at([0, 1]).unwrap()), None], origins(0.), 0.5, 0, 12),
    ] {
        assert!(
            marching_tetrahedra_padded_plane_into(planes, org, iso, start, &mut out[..n]).is_err()
        );
        assert_eq!(out, [Triangle::default(); 12]);
    }
    for value in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            View::new(&[value], Shape::new([1; 3]).unwrap())
                .unwrap()
                .marching_tetrahedra_padded(0.5),
            Err(ImageError::Kernel)
        );
    }
}

#[test]
fn area_uses_xyz_units_and_skips_degenerate_faces() {
    let a = p(0., 0., 0.);
    let b = p(1., 0., 0.);
    let c = p(0., 1., 0.);
    let faces = [
        Triangle { a, b, c },
        Triangle {
            a,
            b: c,
            c: p(0., 0., 1.),
        },
        Triangle { a, b, c: b },
    ];
    assert_eq!(faces.surface_area([2., 3., 5.]).unwrap(), 10.5);
    assert_eq!([].surface_area([1.; 3]).unwrap(), 0.);
    let tilted = Triangle {
        a: p(9., 9., 9.),
        b: p(10., 8., 9.),
        c: p(10., 9., 8.),
    };
    assert!(([tilted].surface_area([1.; 3]).unwrap() - 3f64.sqrt() / 2.).abs() < 1e-12);
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(faces.surface_area([1., bad, 1.]).is_err());
    }
}
