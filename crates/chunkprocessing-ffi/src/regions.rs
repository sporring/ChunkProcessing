//! Whole views and Z slab lists. This boundary translates memory descriptors
//! once per call. Coverage and all numerical choices belong to the kernels.
use super::*;
use chunkprocessing::Vector3;
use chunkprocessing::{
    derivatives, median, morphology,
    resampling::{self, Interpolation},
    Boundary, ConvolutionSample, Gaussian, GaussianNumerics, ImageError, OrderedSample, Region,
    StructureTensor,
};
use std::mem::{align_of, MaybeUninit};

// Values shared with cp_region_op in the private C header.
mod op {
    pub(super) const RESIZE: u64 = 1;
    pub(super) const MINIMUM: u64 = 2;
    pub(super) const MAXIMUM: u64 = 3;
    pub(super) const MEDIAN: u64 = 4;
    pub(super) const GAUSSIAN: u64 = 5;
    pub(super) const THRESHOLD: u64 = 6;
    pub(super) const LABEL: u64 = 7;
    pub(super) const CROP: u64 = 8;
    pub(super) const AFFINE: u64 = 9;
    pub(super) const CONVOLVE: u64 = 10;
    pub(super) const CORRELATE: u64 = 11;
    pub(super) const DERIVATIVE: u64 = 12;
    pub(super) const SOBEL: u64 = 13;
    pub(super) const GRADIENT: u64 = 14;
    pub(super) const HESSIAN: u64 = 15;
    pub(super) const LAPLACIAN: u64 = 16;
    pub(super) const TENSOR: u64 = 17;
    pub(super) const DISTANCE: u64 = 18;
    pub(super) const EDIT: u64 = 19;
    pub(super) const TENSOR_LENGTH: u64 = 20;
    pub(super) const CONVOLVE_AXIS: u64 = 21;
    pub(super) const ANALYSIS: u64 = 22;
    pub(super) const GAUSSIAN_PARTIAL: u64 = 23;
    pub(super) const MEDIAN_PROPAGATE: u64 = 24;
    pub(super) const SOBEL2: u64 = 25;
    pub(super) const GRADIENT2: u64 = 26;
    pub(super) const HESSIAN2: u64 = 27;
    pub(super) const LAPLACIAN2: u64 = 28;
    pub(super) const TENSOR2: u64 = 29;
    pub(super) const TENSOR_LENGTH2: u64 = 30;
    pub(super) const DISTANCE2: u64 = 31;
    pub(super) const EDIT2: u64 = 32;
    pub(super) const STATIONARY2: u64 = 33;
    pub(super) const HESSIAN_AT2: u64 = 34;
    pub(super) const FAST2: u64 = 35;
    pub(super) const SCALE2: u64 = 36;
    pub(super) const FAST3: u64 = 37;
    pub(super) const SCALE3: u64 = 38;
    pub(super) const MAGNITUDE2: u64 = 39;
    pub(super) const SQUARED2: u64 = 40;
    pub(super) const DOT2: u64 = 41;
    pub(super) const PROJECT2: u64 = 42;
    pub(super) const HARRIS2: u64 = 43;
    pub(super) const FORSTNER2: u64 = 44;
    pub(super) const BOX: u64 = 45;
    pub(super) const EDT2: u64 = 46;
    pub(super) const EDT3: u64 = 47;
    pub(super) const BOX2: u64 = 48;
    pub(super) const AFFINE2: u64 = 49;
    pub(super) const DISK: u64 = 50;
    pub(super) const RECTANGLE2: u64 = 51;
    pub(super) const NEIGHBORHOOD2: u64 = 52;
    pub(super) const PARTIAL2: u64 = 53;
    pub(super) const BOXES2: u64 = 54;
}

#[path = "planar.rs"]
mod planar;

const INLINE: usize = 16;

#[derive(Clone, Copy)]
#[repr(C)]
struct Buffer {
    data: *mut u8,
    bytes: u64,
}

/// Private 64-bit request. See cp_region in chunkprocessing.h.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct RegionCall {
    shape: [u64; 3],
    kind: u64,
    op: u64,
    src: Buffer,
    owners: *const Plane<u8>,
    count: u64,
    metadata: Buffer,
    output: [u64; 3],
    z: u64,
    dst: [Buffer; 6],
    work: [Buffer; 3],
    weights: Buffer,
    arg: [u64; 3],
    real: [f64; 12],
}

/// Bytes needed for checked Rust views beyond inline storage. Zero on overflow.
#[no_mangle]
pub extern "C" fn cp_v1_region_bytes(count: u64) -> u64 {
    if count <= INLINE as u64 {
        0
    } else {
        count
            .checked_mul(size_of::<View<u8, 3>>() as u64)
            .unwrap_or(0)
    }
}

type R<T> = Result<T, i32>;
fn checked<T>(v: Result<T, ImageError>) -> R<T> {
    v.map_err(|_| INVALID)
}

impl Buffer {
    fn span(self) -> R<Range<usize>> {
        if self.bytes == 0 {
            Ok(0..0)
        } else {
            range(self.data, size(self.bytes)?)
        }
    }
    fn len<T>(self) -> R<usize> {
        let bytes = size(self.bytes)?;
        if !bytes.is_multiple_of(size_of::<T>())
            || (bytes != 0 && !self.data.cast::<T>().is_aligned())
        {
            return Err(INVALID);
        }
        Ok(bytes / size_of::<T>())
    }
    // SAFETY: validated exclusive span, live for 'a. T is a primitive with
    // all bit patterns valid. Each slot is borrowed at most once.
    unsafe fn write<'a, T>(self) -> R<&'a mut [T]> {
        let n = self.len::<T>()?;
        if n == 0 {
            return Ok(&mut []);
        }
        Ok(unsafe { slice::from_raw_parts_mut(self.data.cast(), n) })
    }
}

// Ensure a caller's metadata loan never retains pointers after return or unwind.
struct Clear(*mut u8, usize);
impl Drop for Clear {
    fn drop(&mut self) {
        // SAFETY: constructed only for the validated, exclusive view prefix.
        unsafe { self.0.write_bytes(0, self.1) }
    }
}

#[derive(Clone, Copy)]
enum Source<'a, T, const D: usize = 3> {
    Dense(View<'a, T, D>),
    Slabs(Window<'a, T, D>),
}

impl RegionCall {
    // All ranges are verified before constructing writable borrows.
    unsafe fn borrow<T: Copy>(&self, apply: impl FnOnce(Source<T>) -> R<u64>) -> R<u64> {
        unsafe { self.borrow_rank::<T, 3>(apply) }
    }

    // A row strip uses the same descriptor as a Z slab, with one row per
    // slice. Remove that middle slot before invoking any XY kernel.
    fn dimensions<const D: usize>([a, b, c]: [u64; 3]) -> R<Shape<D>> {
        let mut dims = [0; D];
        match dims.as_mut_slice() {
            [y, x] if b == 1 => {
                *y = a;
                *x = c;
            }
            [z, y, x] => {
                *z = a;
                *y = b;
                *x = c;
            }
            _ => return Err(INVALID),
        }
        checked(Shape::new(dims))
    }

    unsafe fn borrow_rank<T: Copy, const D: usize>(
        &self,
        apply: impl FnOnce(Source<T, D>) -> R<u64>,
    ) -> R<u64> {
        let shape = Self::dimensions::<D>(self.shape)?;
        let mut writes = [const { 0..0 }; 10];
        for (r, b) in writes
            .iter_mut()
            .zip(self.dst.iter().chain(&self.work).chain([&self.metadata]))
        {
            *r = b.span()?;
        }
        disjoint(&writes)?;
        let immutable = |r: Range<usize>| -> R<()> {
            for w in &writes {
                separate(&r, w)?;
            }
            Ok(())
        };
        immutable(range(self, 1)?)?;
        immutable(self.weights.span()?)?;
        let n = size(self.count)?;
        if n == 0 {
            immutable(self.src.span()?)?;
            let len = self.src.len::<T>()?;
            if self.z != 0 || len != checked(shape.elements())? {
                return Err(INVALID);
            }
            // SAFETY: live, immutable and disjoint, aligned and nonempty.
            let data = unsafe { slice::from_raw_parts(self.src.data.cast::<T>(), len) };
            return apply(Source::Dense(checked(View::new(data, shape))?));
        }
        let [depth, h, w] = self.shape;
        if self.count > depth || self.src.bytes != 0 {
            return Err(INVALID);
        }
        let area = h.checked_mul(w).ok_or(INVALID)?;
        immutable(range(self.owners, n)?)?;
        // SAFETY: table range checked above. Descriptors are supplied by the host.
        let table = unsafe { slice::from_raw_parts(self.owners, n) };
        for p in table {
            if !p.len.is_multiple_of(area) {
                return Err(INVALID);
            }
            immutable(range(p.data.cast::<T>(), size(p.len)?)?)?;
        }
        let mut local = [MaybeUninit::uninit(); INLINE];
        let _clear;
        let views = if n <= INLINE {
            &mut local[..n]
        } else {
            let bytes = n.checked_mul(size_of::<View<T, D>>()).ok_or(INVALID)?;
            if size(self.metadata.bytes)? < bytes
                || !(self.metadata.data as usize).is_multiple_of(align_of::<View<T, D>>())
            {
                return Err(INVALID);
            }
            _clear = Clear(self.metadata.data, bytes);
            // SAFETY: aligned, exclusive raw storage. Clear runs after the
            // closure on both success and failure, while all owners are live.
            unsafe { slice::from_raw_parts_mut(self.metadata.data.cast(), n) }
        };
        for (slot, p) in views.iter_mut().zip(table) {
            // SAFETY: all sample ranges checked in the preflight above.
            let data = unsafe { slice::from_raw_parts(p.data.cast::<T>(), size(p.len)?) };
            slot.write(checked(
                View::new(data, Self::dimensions([p.len / area, h, w])?).and_then(|v| {
                    let mut start = [0; D];
                    start[0] = p.z;
                    v.at(start)
                }),
            )?);
        }
        // SAFETY: every entry was initialized above, and none escapes apply.
        let views = unsafe { views.assume_init_ref() };
        apply(Source::Slabs(checked(Window::slabs(shape, 0, views))?))
    }

    fn extent<T>(&self) -> R<[u64; 3]> {
        let [depth, h, w] = self.output;
        let area = h.checked_mul(w).filter(|&x| x > 0).ok_or(INVALID)?;
        let n = self.dst[0].len::<T>()? as u64;
        if !n.is_multiple_of(area) {
            return Err(INVALID);
        }
        let d = n / area;
        if d == 0
            || self.z.checked_add(d).is_none_or(|end| end > depth)
            || (self.count == 0 && d != depth)
        {
            return Err(INVALID);
        }
        Ok([d, h, w])
    }

    // SAFETY: called only within borrow. First N disjoint outputs are
    // borrowed once. Owner storage remains pinned until return.
    unsafe fn outputs<'a, T, const N: usize>(&self) -> R<[ViewMut<'a, T, 3>; N]> {
        unsafe { self.targets::<T, N, 3>() }
    }
    unsafe fn targets<'a, T, const N: usize, const D: usize>(&self) -> R<[ViewMut<'a, T, D>; N]> {
        let dims = Self::dimensions::<D>(self.extent::<T>()?)?;
        let mut start = [0; D];
        start[0] = self.z;
        let mut targets = [const { MaybeUninit::uninit() }; N];
        for (slot, b) in targets.iter_mut().zip(self.dst) {
            if b.bytes != self.dst[0].bytes {
                return Err(INVALID);
            }
            slot.write(checked(
                ViewMut::new(unsafe { b.write()? }, dims).and_then(|v| v.at(start)),
            )?);
        }
        // SAFETY: N is at most 6. All slots are initialized.
        Ok(targets.map(|v| unsafe { v.assume_init() }))
    }

    fn global(&self) -> R<()> {
        if self.z != 0 || self.output != self.shape {
            return Err(INVALID);
        }
        Ok(())
    }

    // SAFETY: typed dispatch fixes the element type of every borrowed buffer.
    unsafe fn ranks<T: OrderedSample + median::MedianSample>(&self) -> R<u64> {
        let [a, b, _] = self.arg;
        let op = self.op;
        // SAFETY: each branch below consumes disjoint output and work slots
        // once. Weights are a separate validated, immutable buffer.
        unsafe {
            self.borrow::<T>(|src| {
                if self.output != self.shape {
                    return Err(INVALID);
                }
                if op == op::LABEL {
                    self.global()?;
                    let k = u8::try_from(a).map_err(|_| INVALID)?;
                    let shape = checked(Shape::new(self.shape))?;
                    let n = checked(shape.elements())?;
                    macro_rules! label {
                        ($l:ty) => {{
                            let parents = self.work[0].write::<$l>()?;
                            let labels = self.dst[0].write::<$l>()?;
                            if labels.len() != n {
                                return Err(INVALID);
                            }
                            let dst = checked(ViewMut::new(labels, shape))?;
                            Ok(checked(match src {
                                Source::Dense(v) => {
                                    morphology::label_with_workspace_into(v, k, parents, dst)
                                }
                                Source::Slabs(w) => {
                                    morphology::label_windowed_into(w, k, parents, dst)
                                }
                            })? as u64)
                        }};
                    }
                    return match b {
                        32 => label!(u32),
                        64 => label!(u64),
                        _ => Err(INVALID),
                    };
                }
                let [dst] = self.outputs::<T, 1>()?;
                let result = match op {
                    op::MINIMUM => match src {
                        Source::Dense(v) => chunkprocessing::minimum_into(v, [true; 3], dst),
                        Source::Slabs(w) => {
                            chunkprocessing::minimum_windowed_into(w, [true; 3], dst)
                        }
                    },
                    op::MAXIMUM => match src {
                        Source::Dense(v) => chunkprocessing::maximum_into(v, [true; 3], dst),
                        Source::Slabs(w) => {
                            chunkprocessing::maximum_windowed_into(w, [true; 3], dst)
                        }
                    },
                    _ => return Err(INVALID),
                };
                checked(result)?;
                Ok(0)
            })
        }
    }

    // SAFETY: dispatch selects a sample type with a valid representation for
    // every bit pattern. The optional fill is a single native sample in arg C.
    unsafe fn median<T: median::MedianSample>(&self) -> R<u64> {
        if self.output != self.shape || size_of::<T>() > 8 {
            return Err(INVALID);
        }
        let [a, b, _] = self.arg;
        // SAFETY: input and exclusive output and scratch loans checked by borrow.
        unsafe {
            let fill = self.arg.as_ptr().add(2).cast::<T>().read_unaligned();
            let boundary = crate::volume::median_boundary(b, fill)?;
            self.borrow::<T>(|src| {
                let [dst] = self.outputs::<T, 1>()?;
                let work = self.work[0].write::<T>()?;
                checked(match src {
                    Source::Dense(v) => median::median_with_boundary_with_workspace_into(
                        v,
                        size(a)?,
                        boundary,
                        work,
                        dst,
                    ),
                    Source::Slabs(w) => {
                        median::median_with_boundary_windowed_into(w, size(a)?, boundary, work, dst)
                    }
                })?;
                Ok(0)
            })
        }
    }

    // SAFETY: dispatch restricts this dense call to Float32/64 images.
    unsafe fn analysis<T: derivatives::OperatorSample>(&self) -> R<u64> {
        self.global()?;
        if self.count != 0 {
            return Err(INVALID);
        }
        let [method, kind, mode] = self.arg;
        let edge = crate::volume::median_boundary(mode, self.real[1])?;
        // SAFETY: borrow checks all buffers before lending disjoint spans.
        unsafe {
            self.borrow::<T>(|src| {
                let Source::Dense(v) = src else {
                    return Err(INVALID);
                };
                let work = self.work[0].write::<T>()?;
                if self.op == op::GAUSSIAN_PARTIAL {
                    let [dst] = self.outputs::<T, 1>()?;
                    let sigma = [self.real[2], self.real[3], self.real[4]];
                    let axis = size(method)?;
                    let radius = match kind {
                        0 => None,
                        1 => {
                            let radii = [self.real[5], self.real[6], self.real[7]];
                            if radii
                                .iter()
                                .any(|&v| v < 0. || v >= usize::MAX as f64 || v.fract() != 0.)
                            {
                                return Err(INVALID);
                            }
                            Some(radii.map(|v| v as usize))
                        }
                        _ => return Err(INVALID),
                    };
                    let filter = checked(crate::volume::first_partial(sigma, radius, axis, edge))?;
                    checked(filter.convolve_with_workspace(v, work, dst))?;
                } else {
                    use derivatives::{Kind, Method};
                    let (kind, n) = match kind {
                        0 => (Kind::Gradient, 3),
                        1 => (Kind::Hessian, 6),
                        _ => return Err(INVALID),
                    };
                    let method = match method {
                        0 => Method::Centered,
                        1 => Method::Gaussian,
                        2 => Method::Centered4,
                        _ => return Err(INVALID),
                    };
                    let plan = checked(derivatives::Operator::new(kind, method, self.real[0], 0.))?
                        .boundary(edge);
                    let mut out: [&mut [T]; 6] = std::array::from_fn(|_| &mut [][..]);
                    for (buf, target) in self.dst.iter().zip(&mut out[..n]) {
                        *target = buf.write::<T>()?;
                    }
                    checked(plan.apply_with_workspace(v, work, &mut out[..n]))?;
                }
                Ok(0)
            })
        }
    }

    unsafe fn threshold<T: Copy + PartialOrd>(&self) -> R<u64> {
        if self.output != self.shape {
            return Err(INVALID);
        }
        let comparison = pointwise::threshold_comparison(self.arg[1])?;
        // SAFETY: this operation only borrows a byte destination.
        unsafe {
            self.borrow::<T>(|src| {
                // Raw threshold bytes preserve the precision of integer levels.
                let level = self.arg.as_ptr().cast::<T>().read_unaligned();
                let [dst] = self.outputs::<u8, 1>()?;
                checked(match src {
                    Source::Dense(v) => v.compare_into(level, comparison, dst),
                    Source::Slabs(w) => w.compare_into(level, comparison, dst),
                })?;
                Ok(0)
            })
        }
    }

    unsafe fn resize<T: chunkprocessing::Scalar>(&self) -> R<u64> {
        let a = self.arg[0];
        // SAFETY: the single destination has the same type as the input.
        unsafe {
            self.borrow::<T>(|src| {
                let [dst] = self.outputs::<T, 1>()?;
                checked({
                    let mode = match a {
                        0 => Interpolation::Nearest,
                        1 => Interpolation::Linear,
                        _ => return Err(INVALID),
                    };
                    match src {
                        Source::Dense(v) => resampling::resize_into(v, mode, dst),
                        Source::Slabs(w) => resampling::resize_windowed_into(
                            w,
                            checked(Shape::new(self.output))?,
                            mode,
                            dst,
                        ),
                    }
                })?;
                Ok(0)
            })
        }
    }

    fn edge(&self) -> R<Boundary> {
        let code = self.real[0];
        if code != f64::from(code as u8) {
            return Err(INVALID);
        }
        crate::volume::median_boundary(code as u64, self.real[1])
    }

    unsafe fn apply<T: ConvolutionSample>(&self) -> R<u64> {
        let [a, b, c] = self.arg;
        let op = self.op;
        // SAFETY: each branch below consumes disjoint output and work slots
        // once. Weights are a separate validated, immutable buffer.
        unsafe {
            self.borrow::<T>(|src| {
                if op != op::CROP && self.output != self.shape {
                    return Err(INVALID);
                }
                let [dst] = self.outputs::<T, 1>()?;
                let work = self.work[0].write::<T>()?;
                let result = match op {
                    op::GAUSSIAN => {
                        let radii = if self.arg == [u64::MAX; 3] {
                            None
                        } else {
                            Some([size(a)?, size(b)?, size(c)?])
                        };
                        // Zero in the reserved slot retains reflection for existing callers.
                        let code = self.real[3];
                        if code != f64::from(code as u8) {
                            return Err(INVALID);
                        }
                        let boundary = crate::volume::array_mode(code as u8, self.real[4])?;
                        let g = checked(Gaussian::with_options(
                            [self.real[0], self.real[1], self.real[2]],
                            radii,
                            GaussianNumerics::FOUR_SIGMA_F64,
                        ))?
                        .boundary(boundary);
                        match src {
                            Source::Dense(v) => g.convolve_with_workspace(v, work, dst),
                            Source::Slabs(w) => g.convolve_windowed(w, work, dst),
                        }
                    }
                    op::CROP => match src {
                        Source::Dense(v) => resampling::crop_into(v, self.arg, dst),
                        Source::Slabs(w) => resampling::crop_windowed_into(w, self.arg, dst),
                    },
                    op::CONVOLVE_AXIS => {
                        let axis = match a {
                            0 => chunkprocessing::Axis::X,
                            1 => chunkprocessing::Axis::Y,
                            2 => chunkprocessing::Axis::Z,
                            _ => return Err(INVALID),
                        };
                        let n = self.weights.len::<T::Weight>()?;
                        if n == 0 {
                            return Err(INVALID);
                        }
                        let taps = slice::from_raw_parts(self.weights.data.cast::<T::Weight>(), n);
                        let kernel = checked(chunkprocessing::Kernel::axis(axis, taps))?
                            .boundary(self.edge()?);
                        match src {
                            Source::Dense(v) => kernel.convolve_with_workspace(v, &mut [], dst),
                            Source::Slabs(w) => kernel.convolve_windowed(w, &mut [], dst),
                        }
                    }
                    op::CONVOLVE | op::CORRELATE => {
                        let n = self.weights.len::<T::Weight>()?;
                        let kernel_shape = checked(Shape::new(self.arg))?;
                        if n != checked(kernel_shape.elements())? {
                            return Err(INVALID);
                        }
                        let kernel = checked(View::new(
                            slice::from_raw_parts(self.weights.data.cast::<T::Weight>(), n),
                            kernel_shape,
                        ))?;
                        let k =
                            checked(chunkprocessing::Kernel::new(kernel))?.boundary(self.edge()?);
                        match (src, op == op::CORRELATE) {
                            (Source::Dense(v), false) => k.convolve_with_workspace(v, &mut [], dst),
                            (Source::Slabs(w), false) => k.convolve_windowed(w, &mut [], dst),
                            (Source::Dense(v), true) => k.correlate_with_workspace(v, &mut [], dst),
                            (Source::Slabs(w), true) => k.correlate_windowed(w, &mut [], dst),
                        }
                    }
                    _ => return Err(INVALID),
                };
                checked(result)?;
                Ok(0)
            })
        }
    }
    fn derivative_boundary(&self) -> R<Boundary> {
        Ok(match self.arg[0] {
            0 => Boundary::default(),
            1 => Boundary::Nearest,
            2 => Boundary::Reflect,
            3 => Boundary::Mirror,
            4 => Boundary::Periodic,
            5 => Boundary::Constant(self.real[0]),
            _ => return Err(INVALID),
        })
    }
    unsafe fn spatial(&self) -> R<u64> {
        let [a, b, _] = self.arg;
        if self.op != op::AFFINE && self.output != self.shape {
            return Err(INVALID);
        }
        let boundary = if matches!(self.op, op::GRADIENT | op::HESSIAN | op::LAPLACIAN) {
            self.derivative_boundary()?
        } else {
            Boundary::default()
        };
        // SAFETY: Float32 sources. Outputs and scratch use distinct validated slots.
        unsafe {
            self.borrow::<f32>(|src| {
                checked(match self.op {
                    op::AFFINE => {
                        let rows = *self.real.as_chunks::<4>().0.first_chunk::<3>().unwrap();
                        let bg = f32::from_bits(a as u32);
                        let [dst] = self.outputs::<f32, 1>()?;
                        match src {
                            Source::Dense(v) => resampling::affine_into(v, rows, bg, dst),
                            Source::Slabs(w) => resampling::affine_windowed_into(w, rows, bg, dst),
                        }
                    }
                    op::DERIVATIVE => {
                        let a = 2u64.checked_sub(a).ok_or(INVALID)?;
                        let [dst] = self.outputs::<f32, 1>()?;
                        match src {
                            Source::Dense(v) => {
                                derivatives::partial_into(v, size(a)?, size(b)?, dst)
                            }
                            Source::Slabs(w) => {
                                derivatives::partial_windowed_into(w, size(a)?, size(b)?, dst)
                            }
                        }
                    }
                    op::SOBEL => {
                        let [dst] = self.outputs::<f32, 1>()?;
                        match src {
                            Source::Dense(v) => derivatives::sobel_into(v, dst),
                            Source::Slabs(w) => derivatives::sobel_windowed_into(w, dst),
                        }
                    }
                    op::GRADIENT => {
                        let dst = self.outputs::<f32, 3>()?;
                        match src {
                            Source::Dense(v) => {
                                derivatives::gradient_into(v, boundary, Vector3(dst))
                            }
                            Source::Slabs(w) => {
                                derivatives::gradient_windowed_into(w, boundary, Vector3(dst))
                            }
                        }
                    }
                    op::HESSIAN => {
                        let dst = SymmetricMatrix3::from_array(self.outputs::<f32, 6>()?);
                        match src {
                            Source::Dense(v) => derivatives::hessian_into(v, boundary, dst),
                            Source::Slabs(w) => {
                                derivatives::hessian_windowed_into(w, boundary, dst)
                            }
                        }
                    }
                    op::LAPLACIAN => {
                        let [dst] = self.outputs::<f32, 1>()?;
                        match src {
                            Source::Dense(v) => derivatives::laplacian_into(v, boundary, dst),
                            Source::Slabs(w) => {
                                derivatives::laplacian_windowed_into(w, boundary, dst)
                            }
                        }
                    }
                    op::TENSOR => {
                        let plan = self.tensor()?;
                        let dst = SymmetricMatrix3::from_array(self.outputs::<f32, 6>()?);
                        let work = self.work[0].write::<f32>()?;
                        match src {
                            Source::Dense(v) => plan.apply_with_workspace(v, work, dst),
                            Source::Slabs(w) => plan.apply_windowed(w, work, dst),
                        }
                    }
                    _ => return Err(INVALID),
                })?;
                Ok(0)
            })
        }
    }
    fn tensor(&self) -> R<StructureTensor> {
        checked(StructureTensor::new(
            Some((self.real[0], size(self.arg[0])?)),
            Some((self.real[1], size(self.arg[1])?)),
        ))
    }
    unsafe fn objects<const D: usize>(&self) -> R<u64> {
        let [a, b, _] = self.arg;
        if self.output != self.shape {
            return Err(INVALID);
        }
        // SAFETY: Byte masks. Only the selected branch constructs mutable borrows.
        unsafe {
            self.borrow_rank::<u8, D>(|src| {
                checked(if matches!(self.op, op::DISTANCE | op::DISTANCE2) {
                    let [dst] = self.targets::<f32, 1, D>()?;
                    let field = self.work[0].write::<f64>()?;
                    let line = self.work[1].write::<f64>()?;
                    match src {
                        Source::Dense(v) => morphology::signed_distance_with_workspace_into(
                            v,
                            size(a)?,
                            field,
                            line,
                            dst,
                        ),
                        Source::Slabs(w) => {
                            morphology::signed_distance_windowed_into(w, size(a)?, field, line, dst)
                        }
                    }
                } else {
                    self.global()?;
                    let limit = u32::try_from(a).map_err(|_| INVALID)?;
                    let fill = u8::try_from(b).map_err(|_| INVALID)?;
                    let labels = self.work[0].write::<u32>()?;
                    let parents = self.work[1].write::<u32>()?;
                    let sizes = self.work[2].write::<u64>()?;
                    let dst = self.dst[0].write::<u8>()?;
                    let shape = Self::dimensions::<D>(self.shape)?;
                    if dst.len() != checked(shape.elements())? {
                        return Err(INVALID);
                    }
                    match (src, fill) {
                        (Source::Dense(v), 0) => {
                            morphology::remove_small_objects_with_workspace_into(
                                v,
                                limit,
                                labels,
                                parents,
                                sizes,
                                checked(ViewMut::new(dst, shape))?,
                            )
                        }
                        (Source::Dense(v), value) => morphology::fill_holes_with_workspace_into(
                            v,
                            limit,
                            value,
                            labels,
                            parents,
                            sizes,
                            checked(ViewMut::new(dst, shape))?,
                        ),
                        (Source::Slabs(w), 0) => morphology::remove_small_objects_windowed_into(
                            w, limit, labels, parents, sizes, dst,
                        ),
                        (Source::Slabs(w), value) => morphology::fill_holes_windowed_into(
                            w, limit, value, labels, parents, sizes, dst,
                        ),
                    }
                })?;
                Ok(0)
            })
        }
    }
    unsafe fn dispatch(&self) -> R<u64> {
        // SAFETY: only these scalar types cross the ABI. Every bit pattern
        // is valid. Sizes and alignment are checked before typed access.
        macro_rules! scalar {
            ($t:ty) => {
                match self.op {
                    op::RESIZE => self.resize::<$t>(),
                    op::STATIONARY2 | op::HESSIAN_AT2 => self.stationary2::<$t>(),
                    op::DISK..=op::NEIGHBORHOOD2 => self.morphology2::<$t>(),
                    op::BOX => self.box_filter::<$t, 3>(),
                    op::BOX2 => self.box_filter::<$t, 2>(),
                    op::MEDIAN => self.median::<$t>(),
                    op::MINIMUM..=op::MAXIMUM | op::LABEL => self.ranks::<$t>(),
                    op::THRESHOLD => self.threshold::<$t>(),
                    _ => self.apply::<$t>(),
                }
            };
        }
        unsafe {
            match (self.kind, self.op) {
                (7, op::ANALYSIS | op::GAUSSIAN_PARTIAL) => self.analysis::<f32>(),
                (8, op::ANALYSIS | op::GAUSSIAN_PARTIAL) => self.analysis::<f64>(),
                (7, op::MEDIAN_PROPAGATE) => self.median::<morphology::Propagate<f32>>(),
                (8, op::MEDIAN_PROPAGATE) => self.median::<morphology::Propagate<f64>>(),
                (9, op::MEDIAN) => self.median::<u64>(),
                (10, op::MEDIAN) => self.median::<i64>(),
                (11, op::MEDIAN) => self.median::<Mask>(),
                (9, op::MINIMUM..=op::MAXIMUM | op::LABEL) => self.ranks::<u64>(),
                (10, op::MINIMUM..=op::MAXIMUM | op::LABEL) => self.ranks::<i64>(),
                (9, op::THRESHOLD) => self.threshold::<u64>(),
                (10, op::THRESHOLD) => self.threshold::<i64>(),
                (11, op::MINIMUM..=op::MAXIMUM) => self.ranks::<Mask>(),
                (11, op::RESIZE) if self.arg[0] == 0 => self.resize::<Mask>(),
                (7, op::PARTIAL2) => self.partial2::<f32>(),
                (8, op::PARTIAL2) => self.partial2::<f64>(),
                (5, op::BOXES2) => self.boxes2(),
                (7, op::AFFINE2) => self.affine2(),
                (7, op::SOBEL2..=op::TENSOR_LENGTH2) => self.spatial2(),
                (1, op::DISTANCE2 | op::EDIT2) => self.objects::<2>(),
                (7, op::FAST2..=op::FORSTNER2) => self.fields(),
                (1, op::EDT2) => self.edt::<2>(),
                (1, op::EDT3) => self.edt::<3>(),
                (7, op::AFFINE | op::DERIVATIVE..=op::TENSOR) => self.spatial(),
                (1, op::DISTANCE | op::EDIT) => self.objects::<3>(),
                (7, op::TENSOR_LENGTH) => {
                    let domain = checked(Shape::new(self.shape))?;
                    let out = checked(Region::new(
                        [self.z, 0, 0],
                        checked(Shape::new(self.output))?,
                    ))?;
                    if self.output[1..] != self.shape[1..] || out.end()[0] > self.shape[0] {
                        return Err(INVALID);
                    }
                    Ok(checked(self.tensor()?.required_workspace(domain, out))? as u64)
                }
                (1, _) => scalar!(u8),
                (2, _) => scalar!(i8),
                (3, _) => scalar!(u16),
                (4, _) => scalar!(i16),
                (5, _) => scalar!(u32),
                (6, _) => scalar!(i32),
                (7, _) => scalar!(f32),
                (8, _) => scalar!(f64),
                _ => Err(INVALID),
            }
        }
    }
}

/// Apply a checked region operation. Negative values are negated status codes.
///
/// # Safety
/// Keep the request and all descriptors and inputs live and immutable, with
/// exclusive writable destinations and scratch, until this function returns.
#[no_mangle]
pub unsafe extern "C" fn cp_v1_region(request: *const RegionCall) -> i64 {
    let mut result = 0;
    let rc = status(std::panic::AssertUnwindSafe(|| {
        range(request, 1)?;
        // SAFETY: the header remains immutable until return.
        let call = unsafe { &*request };
        result = i64::try_from(unsafe { call.dispatch() }?).map_err(|_| OVERFLOW)?;
        Ok(())
    }));
    if rc == OK {
        result
    } else {
        -i64::from(rc)
    }
}

#[cfg(test)]
#[path = "../tests/unit/regions.rs"]
mod tests;
