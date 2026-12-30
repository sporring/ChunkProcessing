use crate::*;

#[test]
fn rejects_bad_ranges_without_writes() {
    let mut data = [1u16, 2, 3];
    let input = data.as_ptr();
    let mut mask = [77; 3];
    let out = mask.as_mut_ptr();
    // These intentionally invalid ranges must be rejected before dereferencing.
    unsafe {
        assert_eq!(cp_v1_threshold(input, 3, 2, 1, out, 2), INVALID);
        assert_eq!(cp_v1_threshold(input, 3, 2, 2, out, 3), INVALID);
        assert_eq!(
            cp_v1_threshold(input, 3, 2, 0, data.as_mut_ptr().cast(), 3),
            OVERLAP
        );
        assert_eq!(cp_v1_threshold(std::ptr::null(), 3, 2, 1, out, 3), INVALID);
        assert_eq!(
            cp_v1_threshold(input.cast::<u8>().add(1).cast(), 3, 2, 1, out, 3),
            INVALID
        );
        assert_eq!(
            cp_v1_threshold(input, u64::MAX, 2, 1, out, u64::MAX),
            INVALID
        );
        assert_eq!(
            cp_v1_threshold(std::ptr::null(), 0, 0, 0, std::ptr::null_mut(), 0),
            OK
        );
    }
    assert_eq!(mask, [77; 3]);
    assert_eq!(data, [1, 2, 3]);
}

#[test]
fn binary_and_component_borrows() {
    let mut plan = [0; 27];
    let mut src = [1u8, 0, 0, 1];
    let mut out = [99; 2];
    let mut p = [
        Plane {
            data: src.as_ptr(),
            len: 2,
            z: 0,
        },
        Plane {
            data: src[2..].as_ptr(),
            len: 2,
            z: 1,
        },
    ];
    unsafe {
        assert_eq!(cp_v1_binary_plan(1, plan.as_mut_ptr(), 27), OK);
        assert_eq!(&plan[..7], &[3, 0, 0, 0, 0, 0, 1]);
        let apply = |ptr, n, dst| cp_v1_binary_line(1, 2, 0, 2, 1, 2, 0, ptr, n, dst, 2);
        assert_eq!(apply(p.as_ptr(), 1, out.as_mut_ptr()), INVALID);
        assert_eq!(apply(p.as_ptr(), 2, src.as_mut_ptr()), OVERLAP);
        assert_eq!(out, [99; 2]);
        assert_eq!(apply(p.as_ptr(), 2, out.as_mut_ptr()), OK);
        assert_eq!(out, [1; 2]);
        p[1].z = 0;
        assert_eq!(apply(p.as_ptr(), 2, out.as_mut_ptr()), INVALID);
        let b = out.as_mut_ptr();
        assert_eq!(cp_v1_rgb_split(src.as_ptr(), 3, b, 1, b, 1, b, 1), OVERLAP);
        let mut v = [3f32, 4., 0.];
        assert_eq!(
            cp_v1_magnitude_f32(
                v.as_ptr(),
                1,
                v.as_ptr(),
                1,
                v.as_ptr(),
                1,
                v.as_mut_ptr(),
                1
            ),
            OVERLAP
        );
    }
}

#[test]
fn logic_checks_lengths_codes_and_aliases() {
    let a: Vec<u8> = (0..65536).map(|i| (i >> 8) as u8).collect();
    let b: Vec<u8> = (0..65536).map(|i| i as u8).collect();
    let n = a.len() as u64;
    let mut dst = vec![73; a.len() + 2];
    let d = dst[1..].as_mut_ptr();
    // SAFETY: active ranges have storage. Invalid lengths and overlap must
    // be rejected by the ABI before creating any conflicting borrows.
    unsafe {
        let call = |op, m, out| cp_v1_logic_u8(op, a.as_ptr(), n, b.as_ptr(), m, out, n);
        for code in [-1, 4, 256] {
            assert_eq!(call(code, n, d), INVALID);
        }
        assert_eq!(call(0, n - 1, d), INVALID);
        assert_eq!(cp_v1_not_u8(a.as_ptr(), n, d, n - 1), INVALID);
        assert_eq!(cp_v1_not_u8(d, n, d.add(1), n), OVERLAP);
        assert_eq!(cp_v1_logic_u8(0, a.as_ptr(), n, d, n, d, n), OVERLAP);
        assert_eq!(cp_v1_not_u8(d, 0, d, 0), INVALID);
        assert!(dst.iter().all(|&x| x == 73));
        for code in 0..=4 {
            let status = if code == 4 {
                cp_v1_not_u8(a.as_ptr(), n, d, n)
            } else {
                call(code, n, d)
            };
            assert_eq!(status, OK);
            for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
                let expected = match code {
                    0 => x & y,
                    1 => x | y,
                    2 => x ^ y,
                    3 => u8::from(x != 0 && y == 0),
                    _ => u8::from(x == 0),
                };
                assert_eq!(dst[i + 1], expected);
            }
            assert_eq!((dst[0], dst[a.len() + 1]), (73, 73));
        }
    }
}

#[test]
fn planar_outputs_validate_all_ranges_before_writing() {
    let x = [3., 1.];
    let y = [4., 1.];
    let z = [0., 1.];
    let mut rows = [1., 2., 3., 4., 5., 6., 7., 8., 9.];
    let mut out = [77.; 8];
    let a = out[1..].as_mut_ptr();
    // SAFETY: each pointer has adequate backing storage. No aliased writes
    // are allowed even when the last output overlaps another range.
    unsafe {
        let b = a.add(2);
        let c = b.add(2);
        let r = rows.as_mut_ptr();
        let project = |nr, dst, len| {
            cp_v1_project3_f32(
                x.as_ptr(),
                2,
                y.as_ptr(),
                2,
                z.as_ptr(),
                2,
                r,
                nr,
                a,
                2,
                b,
                2,
                dst,
                len,
            )
        };
        assert_eq!(project(8, c, 2), INVALID);
        assert_eq!(project(9, c, 1), INVALID);
        assert_eq!(project(9, b.add(1), 2), OVERLAP);
        assert_eq!(project(9, r.add(7), 2), OVERLAP);
        assert_eq!(project(9, std::ptr::null_mut(), 2), INVALID);
        assert_eq!(project(9, c.cast::<u8>().add(1).cast(), 2), INVALID);
        let norm = |p, m| cp_v1_squared_magnitude_f32(x.as_ptr(), 2, y.as_ptr(), 2, p, m, a, 2);
        assert_eq!(norm(a, 2), OVERLAP);
        assert_eq!(norm(z.as_ptr(), 1), INVALID);
        assert_eq!(out, [77.; 8]);
        assert_eq!(norm(z.as_ptr(), 2), OK);
        assert_eq!(out, [77., 25., 3., 77., 77., 77., 77., 77.]);
        assert_eq!(project(9, c, 2), OK);
        assert_eq!(out, [77., 11., 6., 32., 15., 53., 24., 77.]);
    }
}

#[test]
fn pointwise_rejects_bad_codes_and_cross_type_overlap() {
    let mut src = [1f32, 3.];
    let ptr = src.as_mut_ptr();
    let mut dst = [77f32; 2];
    unsafe {
        assert_eq!(cp_v1_compare_f32(0, ptr, 2, ptr, 2, ptr.cast(), 2), OVERLAP);
        assert_eq!(cp_v1_cast_f32_u16(ptr, 2, ptr.cast(), 2), OVERLAP);
        assert_eq!(
            cp_v1_unary_f32(6, ptr, 2, 0., 0., dst.as_mut_ptr(), 2),
            INVALID
        );
        assert_eq!(
            cp_v1_arithmetic_f32(-1, ptr, 2, ptr, 2, dst.as_mut_ptr(), 2),
            INVALID
        );
        assert_eq!(
            cp_v1_scalar_f32(0, 2, 1., ptr, 2, dst.as_mut_ptr(), 2),
            INVALID
        );
        assert_eq!(
            cp_v1_threshold_array_u8(std::ptr::null(), 0, 1, 1, std::ptr::null_mut(), 0),
            OK
        );
    }
    assert_eq!(src, [1., 3.]);
    assert_eq!(dst, [77.; 2]);
}

#[test]
fn typed_span_boundaries() {
    let mut dst = [99_u64; 6];
    let p = dst.as_mut_ptr();
    let x = [-1_i32, 0, 1];
    let edges = [0., 1.];
    let e = edges.as_ptr();
    // SAFETY: all pointers are backed by live arrays. Invalid spans must be
    // rejected numerically before dereferencing or making mutable borrows.
    unsafe {
        assert_eq!(
            cp_v1_accumulate_binned_i32(x.as_ptr(), 3, e, 2, p.add(1), 2),
            OK
        );
        assert_eq!(dst, [99, 101, 100, 99, 99, 99]);
        assert_eq!(
            cp_v1_accumulate_binned_i32(std::ptr::null(), 0, e, 2, p, 2),
            OK
        );
        assert_eq!(
            cp_v1_accumulate_binned_i32(p.cast(), 3, e, 2, p, 2),
            OVERLAP
        );
        assert_eq!(
            cp_v1_accumulate_binned_i32(x.as_ptr(), 3, p.cast(), 2, p, 2),
            OVERLAP
        );
        assert_eq!(
            cp_v1_accumulate_binned_i32(x.as_ptr(), 3, e, u64::MAX, p, 2),
            INVALID
        );
        assert_eq!(
            cp_v1_accumulate_binned_i32(x.as_ptr(), 3, e, 2, p.byte_add(1), 2),
            INVALID
        );
        assert_eq!(cp_v1_cast_i32_u8(p.cast(), 2, p.cast(), 2), OVERLAP);
        assert_eq!(cp_v1_stats_u32(p.cast(), 1, p.cast()), OVERLAP);
        assert_eq!(
            cp_v1_projection_i32(x.as_ptr(), 3, 99, p.cast(), 3),
            INVALID
        );
        assert_eq!(cp_v1_projection_i32(p.cast(), 2, 0, p.cast(), 2), OVERLAP);
        assert_eq!(
            cp_v1_stretch_i32(p.cast(), 2, 0., 1., 0., 1., p.cast(), 2),
            OVERLAP
        );
        assert_eq!(dst, [99, 101, 100, 99, 99, 99]);
        dst[0] = u64::MAX;
        let p = dst.as_mut_ptr();
        assert_eq!(
            cp_v1_accumulate_binned_i32(x.as_ptr(), 3, e, 2, p, 2),
            OVERFLOW
        );
    }
}

#[test]
fn outer_product3_checks_all_nine_ranges_before_borrowing() {
    let mut storage = [17f32; 36];
    let base = storage.as_mut_ptr();
    let pointers: [*mut f32; 9] = std::array::from_fn(|i| base.wrapping_add(i * 4));
    let call = |p: [*mut f32; 9], n: [u64; 9]| unsafe {
        cp_v1_outer_product3_f32(
            p[0], n[0], p[1], n[1], p[2], n[2], p[3], n[3], p[4], n[4], p[5], n[5], p[6], n[6],
            p[7], n[7], p[8], n[8],
        )
    };
    assert_eq!(call(pointers, [0; 9]), INVALID);
    assert_eq!(call(pointers, [u64::MAX; 9]), INVALID);
    for i in 0..9 {
        let mut counts = [3; 9];
        counts[i] = 2;
        assert_eq!(call(pointers, counts), INVALID);
        for bad in [std::ptr::null_mut(), base.wrapping_byte_add(1)] {
            let mut p = pointers;
            p[i] = bad;
            assert_eq!(call(p, [3; 9]), INVALID);
        }
        for j in i.max(2) + 1..9 {
            let mut p = pointers;
            p[j] = p[i].wrapping_add(2);
            assert_eq!(call(p, [3; 9]), OVERLAP);
        }
    }
    assert_eq!(storage, [17.; 36]);
    let mut p = pointers;
    p[1] = base;
    p[2] = base.wrapping_add(1);
    assert_eq!(call(p, [3; 9]), OK);
    assert_eq!(storage[..12], [17.; 12]);
    for &component in storage[12..].as_chunks::<4>().0 {
        assert_eq!(component, [289., 289., 289., 17.]);
    }
}

#[test]
fn extended_clamp_validates_before_constant_fills() {
    let mut src = [1., 2., 3., 4.];
    let mut dst = [77.; 4];
    let p = src.as_mut_ptr();
    let q = dst.as_mut_ptr();
    // SAFETY: active ranges have live storage. Invalid layouts must fail
    // before dereferencing empty, overlapping or misaligned spans.
    unsafe {
        assert_eq!(
            cp_v1_clamp_extended_f32(std::ptr::null(), 0, 1., 0., std::ptr::null_mut(), 0),
            OK
        );
        for (lo, hi) in [(0., 1.), (1., 0.), (f32::NAN, 0.), (0., f32::INFINITY)] {
            let run = |x, n, y, m| cp_v1_clamp_extended_f32(x, n, lo, hi, y, m);
            assert_eq!(run(p, 4, p, 4), OVERLAP);
            assert_eq!(run(p, 3, p.add(1), 3), OVERLAP);
            assert_eq!(run(p.add(1), 3, p, 3), OVERLAP);
            assert_eq!(run(p, 3, q, 4), INVALID);
            assert_eq!(run(p, 0, q, 1), INVALID);
            assert_eq!(run(p, 1, q, 0), INVALID);
            assert_eq!(run(p.byte_add(1), 1, q, 1), INVALID);
            assert_eq!(run(p, 1, q.byte_add(1), 1), INVALID);
            assert_eq!(src, [1., 2., 3., 4.]);
            assert_eq!(dst, [77.; 4]);
        }
        assert_eq!(cp_v1_clamp_extended_f32(p, 2, 2., -0., q.add(1), 2), OK);
        assert_eq!(
            dst.map(f32::to_bits),
            [77f32, -0., -0., 77.].map(f32::to_bits)
        );
    }
}

#[test]
fn packed_rejects_bad_borrows_before_writes() {
    let a = [1u64, 2];
    let mut dst = [77u64; 2];
    let d = dst.as_mut_ptr();
    let mut owners = [
        Plane {
            data: a.as_ptr(),
            len: 1,
            z: 0,
        },
        Plane {
            data: a[1..].as_ptr(),
            len: 1,
            z: 1,
        },
    ];
    unsafe {
        let line = |p, n, out| cp_v1_binary_line_packed(1, 2, 0, 2, 1, 2, 0, p, n, out, 1);
        assert_eq!(line(owners.as_ptr(), 1, d), INVALID);
        assert_eq!(
            line(owners.as_ptr(), 2, owners.as_ptr().cast_mut().cast()),
            OVERLAP
        );
        owners[1].z = 2;
        assert_eq!(line(owners.as_ptr(), 2, d), INVALID);
        owners[1].z = 1;
        owners[1].data = d;
        assert_eq!(line(owners.as_ptr(), 2, d), OVERLAP);
        owners[1].data = a.as_ptr().cast::<u8>().add(1).cast();
        assert_eq!(line(owners.as_ptr(), 2, d), INVALID);
        assert_eq!(cp_v1_pack_mask(d.cast(), 1, 1, 0, d, 1), OVERLAP);
        assert_eq!(cp_v1_packed_count(d, 1, 64, d), OVERLAP);
        assert_eq!(cp_v1_packed_not(a.as_ptr(), 2, 1, d, 2), INVALID);
        assert_eq!(
            cp_v1_packed_logic(4, a.as_ptr(), 2, a.as_ptr(), 2, 2, d, 2),
            INVALID
        );
        assert_eq!(cp_v1_pack_mask([1u8, 2].as_ptr(), 2, 2, 1, d, 1), INVALID);
        assert_eq!(dst, [77; 2]);
        owners[1].data = a[1..].as_ptr();
        assert_eq!(line(owners.as_ptr(), 2, d), OK);
        assert_eq!(dst, [3, 77]);
    }
}

#[test]
fn xy_indices_and_guards() {
    let mut plan = [77; 14];
    let mut out = [99; 4];
    let src = [0u8, 1, 0];
    let plane = Plane {
        data: src.as_ptr(),
        len: 3,
        z: 4,
    };
    // SAFETY: all buffers are disjoint and live for each synchronous call.
    unsafe {
        assert_eq!(cp_v1_binary_plan_xy(33, plan.as_mut_ptr(), 13), INVALID);
        assert_eq!(cp_v1_binary_plan_xy(1, plan.as_mut_ptr(), 12), INVALID);
        assert_eq!(plan, [77; 14]);
        assert_eq!(cp_v1_binary_plan_xy(1, plan.as_mut_ptr(), 13), OK);
        assert_eq!(plan[0], 2);
        assert_eq!(plan[13], 77);
        let apply = |i, p| cp_v1_binary_line(1, i, 0, 9, 1, 3, 4, &plane, 1, p, 3);
        assert_eq!(apply(u32::from(plan[2]) + 1, out.as_mut_ptr()), INVALID);
        assert_eq!(out, [99; 4]);
        assert_eq!(apply(u32::from(plan[1]), out.as_mut_ptr()), OK);
        assert_eq!(out, [1, 1, 0, 99]);
    }
}

#[test]
fn mixed_stretch_and_cross_check_all_ranges_before_borrowing() {
    let mut a = [1f32; 10];
    let mut dst = [77f32; 12];
    let p = a.as_ptr();
    let q = dst.as_mut_ptr();
    unsafe {
        assert_eq!(
            cp_v1_stretch_f32_u8(p, 4, 0., 1., 0., 1., a.as_mut_ptr().cast::<u8>().add(15), 4),
            OVERLAP
        );
        assert_eq!(a, [1.; 10]);
        let run =
            |az, n, y, z| cp_v1_cross3_f32(p, 4, p, 4, az, n, p, 4, p, 4, p, 4, q, 4, y, 4, z, 4);
        assert_eq!(run(p, 3, q.add(4), q.add(8)), INVALID);
        assert_eq!(run(p, 4, q.add(3), q.add(8)), OVERLAP);
        assert_eq!(run(p, 4, q.add(4), q.add(7)), OVERLAP);
        assert_eq!(run(q.add(6), 4, q.add(4), q.add(8)), OVERLAP);
        assert_eq!(run(p, 4, q.add(4), a.as_mut_ptr()), OVERLAP);
        assert_eq!(
            run(p.cast::<u8>().add(1).cast(), 4, q.add(4), q.add(8)),
            INVALID
        );
        assert_eq!(dst, [77.; 12]);
        assert_eq!(a, [1.; 10]);
    }
}

#[test]
fn packed_producers_require_exact_active_sample_counts() {
    let a = [1u16, 2, 3, 4];
    let b = [0u16, 2, 4, 4];
    let mut out = [77u64];
    // SAFETY: all declared spans fit their buffers and the destination is exclusive.
    unsafe {
        let dst = out.as_mut_ptr();
        for n in [2, 4] {
            assert_eq!(
                cp_v1_threshold_packed_u16(a.as_ptr(), n, 2, 1, 3, dst, 1),
                INVALID
            );
            for (m, k) in [(3, n), (n, 3), (n, n)] {
                assert_eq!(
                    cp_v1_compare_packed_u16(4, a.as_ptr(), m, b.as_ptr(), k, 3, dst, 1),
                    INVALID
                );
            }
        }
        assert_eq!(out, [77]);
        assert_eq!(
            cp_v1_threshold_packed_u16(a.as_ptr(), 3, 2, 1, 3, dst, 1),
            0
        );
        assert_eq!(out, [6]);
        assert_eq!(
            cp_v1_compare_packed_u16(4, a.as_ptr(), 3, b.as_ptr(), 3, 3, dst, 1),
            0
        );
        assert_eq!(out, [1]);
    }
}

#[test]
fn comparison_codes_and_inclusive_flags_are_independent() {
    let a = [1u16, 2, 3];
    let b = [2u16; 3];
    let mut bytes = [0; 3];
    let mut packed = [0u64; 1];
    // SAFETY: the inputs and both outputs are live, disjoint and correctly sized.
    unsafe {
        for (code, bits) in [2u64, 5, 1, 3, 4, 6].into_iter().enumerate() {
            assert_eq!(
                cp_v1_compare_u16(
                    code as i32,
                    a.as_ptr(),
                    3,
                    b.as_ptr(),
                    3,
                    bytes.as_mut_ptr(),
                    3
                ),
                OK
            );
            assert_eq!(bytes, std::array::from_fn(|i| ((bits >> i) & 1) as u8));
            assert_eq!(
                cp_v1_compare_packed_u16(
                    code as i32,
                    a.as_ptr(),
                    3,
                    b.as_ptr(),
                    3,
                    3,
                    packed.as_mut_ptr(),
                    1
                ),
                OK
            );
            assert_eq!(packed, [bits]);
        }
        for (flag, bits) in [(0, 4), (1, 6)] {
            assert_eq!(
                cp_v1_threshold_packed_u16(a.as_ptr(), 3, 2, flag, 3, packed.as_mut_ptr(), 1),
                OK
            );
            assert_eq!(packed, [bits]);
        }
        for code in [-1, 6] {
            assert_eq!(
                cp_v1_compare_packed_u16(
                    code,
                    a.as_ptr(),
                    3,
                    b.as_ptr(),
                    3,
                    3,
                    packed.as_mut_ptr(),
                    1
                ),
                INVALID
            );
        }
        assert_eq!(
            cp_v1_threshold_packed_u16(a.as_ptr(), 3, 2, 2, 3, packed.as_mut_ptr(), 1),
            INVALID
        );
        assert_eq!(packed, [6]);
    }
}

#[test]
fn strict_clamp_checks_bounds_before_calling_the_same_kernel() {
    let values = [f32::NEG_INFINITY, -1., -0., 0., 1., f32::INFINITY, f32::NAN];
    let input: [f32; 131] = std::array::from_fn(|i| values[i % values.len()]);
    for lo in values {
        for hi in values {
            let valid = lo.is_finite() && hi.is_finite() && lo <= hi;
            for n in [1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 131] {
                let mut strict = [77.; 131];
                let mut extended = [77.; 131];
                // SAFETY: disjoint active prefixes of three live arrays.
                unsafe {
                    assert_eq!(
                        cp_v1_unary_f32(5, input.as_ptr(), n, lo, hi, strict.as_mut_ptr(), n),
                        if valid { OK } else { INVALID }
                    );
                    assert_eq!(
                        cp_v1_clamp_extended_f32(
                            input.as_ptr(),
                            n,
                            lo,
                            hi,
                            extended.as_mut_ptr(),
                            n
                        ),
                        OK
                    );
                }
                if valid {
                    for (a, b) in strict.into_iter().zip(extended) {
                        assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
                    }
                } else {
                    assert_eq!(strict, [77.; 131]);
                }
            }
        }
    }
}
