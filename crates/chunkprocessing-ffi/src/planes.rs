//! Checked scatter destinations for a clipped Z interval.
use super::*;
use chunkprocessing::Vector3;
use chunkprocessing::{derivatives, morphology};

/// Caller-owned packed Float32 output plane with active element count and global Z.
#[repr(C)]
pub struct Output {
    pub(super) data: *mut f32,
    pub(super) len: u64,
    pub(super) z: u64,
}

// Construct only after validate has proved alignment, lengths and disjointness.
struct Borrowed<'a> {
    masks: &'a [Plane<u8>],
    outputs: &'a [Output],
    area: usize,
}
impl morphology::DistancePlanes for Borrowed<'_> {
    fn counts(&self) -> (usize, usize) {
        (self.masks.len(), self.outputs.len())
    }
    fn mask(&self, i: usize) -> &[u8] {
        // SAFETY: immutable through return, range checked in validate.
        unsafe { slice::from_raw_parts(self.masks[i].data, self.area) }
    }
    fn output(&mut self, i: usize) -> &mut [f32] {
        // SAFETY: exclusive plane, no borrow survives the mutable reference.
        unsafe { slice::from_raw_parts_mut(self.outputs[i].data, self.area) }
    }
}

// SAFETY: descriptors remain readable and fixed. All planes are live,
// initialized and correctly owned. Scratch ranges have been validated.
fn validate<T>(
    input: &[Plane<T>],
    output: &[Output],
    area: usize,
    first: u64,
    scratch: &[Range<usize>],
) -> Result<(), i32> {
    let a = range(input.as_ptr(), input.len())?;
    let b = range(output.as_ptr(), output.len())?;
    disjoint(scratch)?;
    for s in scratch {
        separate(s, &a)?;
        separate(s, &b)?;
    }
    for (i, p) in input.iter().enumerate() {
        if p.len != area as u64 || first.checked_add(i as u64) != Some(p.z) {
            return Err(INVALID);
        }
        let src = range(p.data, area)?;
        for s in scratch {
            separate(s, &src)?
        }
    }
    for (j, p) in output.iter().enumerate() {
        if p.len != area as u64 {
            return Err(INVALID);
        }
        let dst = range(p.data, area)?;
        separate(&dst, &a)?;
        separate(&dst, &b)?;
        for s in scratch {
            separate(s, &dst)?
        }
        for q in input {
            separate(&dst, &range(q.data, area)?)?
        }
        for q in &output[..j] {
            separate(&dst, &range(q.data, area)?)?
        }
    }
    Ok(())
}

/// # Safety
/// Keep descriptor tables and sources live and immutable, with exclusive
/// initialized storage for every output until return.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_stencil_f32(
    d: u64,
    h: u64,
    w: u64,
    z: u64,
    op: i32,
    src: *const Plane<f32>,
    n: u64,
    dst: *const Output,
    m: u64,
) -> i32 {
    status(|| {
        let components = match op {
            0 | 3 | 6 => 1,
            1 | 4 => 3,
            2 | 5 => 6,
            _ => return Err(INVALID),
        };
        let domain = Shape::new([d, h, w]).map_err(|_| INVALID)?;
        let area = size(h.checked_mul(w).ok_or(INVALID)?)?;
        let first = z.saturating_sub(1);
        if z >= d || m != components || n != z.saturating_add(2).min(d) - first {
            return Err(INVALID);
        }
        range(src, size(n)?)?;
        range(dst, size(m)?)?;
        // SAFETY: descriptor counts and ranges checked, caller owns tables.
        let input = unsafe { slice::from_raw_parts(src, size(n)?) };
        let output = unsafe { slice::from_raw_parts(dst, size(m)?) };
        if output.iter().any(|p| p.z != z) {
            return Err(INVALID);
        }
        let index = size(z)?;
        validate(input, output, area, first, &[])?;
        // SAFETY: validate checked all immutable sample ranges, lengths,
        // table order and disjointness with every output.
        let planes = unsafe { validated_table(input) };
        let mut targets: [&mut [f32]; 6] = std::array::from_fn(|_| &mut [][..]);
        let out = &mut targets[..output.len()];
        for (p, s) in output.iter().zip(out.iter_mut()) {
            // SAFETY: validate checked exclusive output ranges.
            *s = unsafe { slice::from_raw_parts_mut(p.data, area) };
        }
        let boundary = if op >= 4 {
            chunkprocessing::Boundary::Nearest
        } else {
            chunkprocessing::Boundary::default()
        };
        let window =
            || PlaneWindow::from_owners(domain, first as usize, planes).map_err(|_| INVALID);
        let result = match (op, out) {
            (0, [dst]) => {
                let plane = Shape::new([1, h, w]).map_err(|_| INVALID)?;
                let view = |i: usize| {
                    View::new(planes[i].as_ref(), plane)
                        .and_then(|v| v.at([first + i as u64, 0, 0]))
                        .map_err(|_| INVALID)
                };
                let mut views = [view(0)?; 3];
                for (i, v) in views[..planes.len()].iter_mut().enumerate().skip(1) {
                    *v = view(i)?;
                }
                let win = Window::slabs(domain, 0, &views[..planes.len()]).map_err(|_| INVALID)?;
                let target = ViewMut::new(dst, plane)
                    .and_then(|v| v.at([z, 0, 0]))
                    .map_err(|_| INVALID)?;
                derivatives::sobel_windowed_into(win, target)
            }
            (1 | 4, [x, y, z]) => derivatives::gradient_plane_with_boundary_into(
                window()?,
                index,
                boundary,
                Vector3([x, y, z]),
            ),
            (2 | 5, [xx, xy, xz, yy, yz, zz]) => derivatives::hessian_plane_with_boundary_into(
                window()?,
                index,
                boundary,
                SymmetricMatrix3 {
                    xx,
                    xy,
                    xz,
                    yy,
                    yz,
                    zz,
                },
            ),
            (3 | 6, [dst]) => {
                derivatives::laplacian_plane_with_boundary_into(window()?, index, boundary, [dst])
            }
            _ => return Err(INVALID),
        };
        result.map_err(|_| INVALID)
    })
}

/// # Safety
/// Provide a writable aligned triple of u64 values.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_distance_scratch(
    d: u64,
    h: u64,
    w: u64,
    batch: u32,
    radius: u32,
    triple: *mut u64,
) -> i32 {
    status(|| {
        range(triple, 3)?;
        let shape = Shape::new([d, h, w]).map_err(|_| INVALID)?;
        let (field, line) =
            morphology::distance_scratch_for(shape, batch as usize, radius as usize)
                .map_err(|_| INVALID)?;
        // SAFETY: caller provides three live aligned elements.
        unsafe {
            triple
                .cast::<[u64; 3]>()
                .write([field as u64, line as u64 * 8, 8])
        }
        Ok(())
    })
}

/// # Safety
/// Caller retains the immutable descriptors, mask spans and all initialized
/// output and workspace storage with exclusive access through return.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_signed_distance_slab(
    d: u64,
    h: u64,
    w: u64,
    radius: u32,
    src: *const Plane<u8>,
    n: u64,
    dst: *const Output,
    m: u64,
    field: *mut f64,
    len: u64,
    line: *mut u8,
    bytes: u64,
) -> i32 {
    status(|| {
        let domain = Shape::new([d, h, w]).map_err(|_| INVALID)?;
        let area = size(h.checked_mul(w).ok_or(INVALID)?)?;
        if m > d || n > d || m > i32::MAX as u64 || n > i32::MAX as u64 {
            return Err(INVALID);
        }
        range(dst, size(m)?)?;
        // SAFETY: nonempty live descriptor array.
        let output = unsafe { slice::from_raw_parts(dst, size(m)?) };
        let first = output[0].z;
        let support = morphology::distance_input_range(domain, first, size(m)?, radius as usize)
            .map_err(|_| INVALID)?;
        if n != support.end - support.start
            || output
                .iter()
                .enumerate()
                .any(|(i, p)| p.z != first + i as u64)
        {
            return Err(INVALID);
        }
        range(src, size(n)?)?;
        // SAFETY: exact checked mask count.
        let input = unsafe { slice::from_raw_parts(src, size(n)?) };
        let scratch = [range(field, size(len)?)?, range(line, size(bytes)?)?];
        let line = line.cast::<f64>();
        if !line.is_aligned() {
            return Err(INVALID);
        }
        validate(input, output, area, support.start, &scratch)?;
        let mut planes = Borrowed {
            masks: input,
            outputs: output,
            area,
        };
        // SAFETY: validate checked scratch against both tables and every plane.
        let f = unsafe { slice::from_raw_parts_mut(field, size(len)?) };
        let l = unsafe { slice::from_raw_parts_mut(line, size(bytes / 8)?) };
        morphology::signed_distance_planes_into(&mut planes, domain, radius as usize, first, f, l)
            .map_err(|_| INVALID)
    })
}
