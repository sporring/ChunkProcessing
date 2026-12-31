//! Dense gradient, Hessian and structure tensor operators.
use super::{centered4, OperatorSample};
use crate::{
    convolution::{
        reflect_forward,
        smoothing::{columns, odd_columns, odd_x, smooth_x},
    },
    Boundary,
};
use crate::{region::Result, ImageError, Scalar, Shape, View};
use crate::{Gaussian, GaussianNumerics};

/// Choose the quantity that [`Operator::apply`] computes at each voxel.
///
/// Each component occupies one output slice in the order given below.
/// Derivatives follow array order (ZYX). Eigenvectors use Cartesian order (XYZ).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Three first derivatives in Z, Y, X order.
    Gradient,
    /// Six second derivatives in ZZ, ZY, ZX, YY, YX, XX order.
    /// Requires [`Method::Centered`].
    Hessian,
    /// Three descending tensor eigenvalues and the XYZ direction of greatest variation.
    Largest,
    /// Three descending tensor eigenvalues and the XYZ direction of intermediate variation.
    Middle,
    /// Three descending tensor eigenvalues and the XYZ direction of least variation.
    Smallest,
    /// Three descending tensor eigenvalues, then three XYZ triples in the same order.
    Full,
}
/// Choose how [`Operator`] differentiates the image at scale `sigma`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Smooth once, then take centered differences. Apply the boundary rule to the
    /// **smoothed** samples. The first derivative is half the difference
    /// between the next and previous samples. For a Hessian, use three-point
    /// second differences on the diagonal and successive first differences
    /// for the mixed terms.
    Centered,
    /// Differentiate with a sampled first derivative of the Gaussian along
    /// one axis and smooth along the other two. Requires positive `sigma`.
    /// If the sampled radius rounds to zero, the derivative is zero.
    Gaussian,
    /// Use a fourth-order centered first difference over five positions.
    /// Extend the **input** using the selected boundary rule before
    /// smoothing, so the stencil can use smoothed values beyond the image.
    Centered4,
}

/// Compute the gradient, Hessian or structure tensor eigenpairs of a dense 3D image.
///
/// Use [`Kind::Gradient`] to measure how fast intensity changes along each
/// axis or [`Kind::Hessian`] to measure local curvature. Derivatives are in
/// voxel units, with one sample step along each axis. Gradients and Hessians default to zero exterior.
/// Choose the extension with [`Self::boundary`]. [`Method`] determines when it applies.
///
/// For local orientation, the operator averages gradient outer products
/// at scale `rho` and diagonalizes the resulting structure tensor.
/// [`Kind::Largest`] gives the direction of greatest variation, often the
/// normal to a surface. [`Kind::Smallest`] can trace a fiber along which
/// intensity varies little. Choose [`Kind::Middle`] for the intermediate
/// direction or [`Kind::Full`] for all three. A direction is unique up to
/// sign only when its eigenvalue is distinct. In a constant region no
/// direction is preferred.
/// For the six matrix entries themselves, see [`StructureTensor`](crate::StructureTensor),
/// which has its own derivative and boundary rules.
///
/// Prepare coefficients once with [`Operator::new`] and call [`Operator::apply`].
/// To reuse scratch, obtain its length from [`Operator::required_workspace`]
/// and call [`Operator::apply_with_workspace`]. For a given operator,
/// scratch size depends only on the height and width of an XY plane.
///
/// # Example
///
/// A ramp rises by 100 per Z step, 10 per Y step and 1 per X step.
/// At the first X column the centered difference repeats the edge value,
/// halving the X derivative.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{derivatives::{Kind, Method, Operator}, Shape, View};
///
/// let shape = Shape::new([3, 3, 3])?;
/// let ramp: [f32; 27] = std::array::from_fn(|i| {
///     let (z, y, x) = (i / 9, i / 3 % 3, i % 3);
///     (100 * z + 10 * y + x) as f32
/// });
/// let src = View::new(&ramp, shape)?;
/// let operator = Operator::new(Kind::Gradient, Method::Centered, 0.0, 0.0)?.boundary(chunkprocessing::Boundary::Nearest);
/// let [mut dz, mut dy, mut dx] = [[0.0; 27]; 3];
/// operator.apply(src, &mut [&mut dz, &mut dy, &mut dx])?;
/// assert_eq!([dz[13], dy[13], dx[13]], [100.0, 10.0, 1.0]); // true
/// assert_eq!(dx[12], 0.5); // true
/// # Ok(())
/// # }
/// ```
pub struct Operator {
    kind: Kind,
    boundary: Boundary,
    method: Method,
    kernel: Vec<f64>,
    derivative: Vec<f64>,
    integration: Vec<f64>,
}

fn taps(s: f64) -> Result<Vec<f64>> {
    if s == 0. {
        return Ok(vec![1.]);
    }
    let [k, _, _] =
        Gaussian::with_options([s, 0., 0.], None, GaussianNumerics::FOUR_SIGMA_F64)?.weights;
    Ok(k)
}

impl Operator {
    /// Prepare the coefficients for a reusable differential operator.
    ///
    /// Both scales are isotropic standard deviations in samples. Each Gaussian
    /// has radius `floor(4 * scale + 0.5)`. The operator borrows no image data.
    ///
    /// # Arguments
    ///
    /// * `kind` — Selects the result and the output slice order listed in [`Kind`].
    /// * `method` — Differentiation rule. Only [`Method::Centered`] supports a Hessian.
    /// * `sigma` — Scale for smoothing the image before differentiation or for
    ///   the sampled Gaussian derivative. Zero skips smoothing for centered methods.
    /// * `rho` — Scale for averaging gradient products. Zero keeps each voxel's own
    ///   product. Pass zero for gradients and Hessians, which do not use this scale.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Kernel`] for negative or nonfinite scales, a Hessian
    /// with an unsupported method, or [`Method::Gaussian`] with zero `sigma`.
    pub fn new(kind: Kind, method: Method, sigma: f64, rho: f64) -> Result<Self> {
        if (kind == Kind::Hessian && method != Method::Centered)
            || (method == Method::Gaussian && sigma == 0.)
        {
            return Err(ImageError::Kernel);
        }
        let kernel = taps(sigma)?;
        let mut derivative = Vec::new();
        if method == Method::Gaussian {
            let r = kernel.len() / 2;
            derivative = crate::types::filled(r, 0.)?;
            for (i, v) in derivative.iter_mut().enumerate() {
                *v = super::gaussian_derivative::first_weight(kernel[i], r - i, sigma);
            }
        }
        Ok(Self {
            kind,
            boundary: if matches!(kind, Kind::Gradient | Kind::Hessian) {
                Boundary::default()
            } else {
                Boundary::Nearest
            },
            method,
            kernel,
            derivative,
            integration: taps(rho)?,
        })
    }

    /// Select the physical exterior for smoothing and differentiating the input.
    /// Gradients and Hessians default to zero. Tensor integration keeps its own
    /// nearest-edge convention for the product fields.
    ///
    /// * `boundary` — Sampling rule for all three axes. Constants must be finite.
    #[must_use]
    pub fn boundary(mut self, boundary: Boundary) -> Self {
        self.boundary = boundary;
        self
    }

    fn tensor(&self) -> bool {
        matches!(
            self.kind,
            Kind::Largest | Kind::Middle | Kind::Smallest | Kind::Full
        )
    }

    fn slots(&self) -> usize {
        match self.method {
            Method::Gaussian => 0,
            Method::Centered => 3,
            Method::Centered4 => 5,
        }
    }

    /// Return the scratch length for this differential operator in elements of the input type.
    /// The count excludes the input, outputs and the operator's coefficients.
    ///
    /// For an XY plane of height `H` and width `W`, a gradient needs
    /// `2 * H * W` elements for Gaussian derivatives, `5 * H * W` for centered
    /// differences or `7 * H * W + 12 * (H + W)` for fourth-order differences.
    /// A Hessian uses the centered count. Each tensor mode adds `3 * H * W`
    /// elements to the corresponding gradient count.
    ///
    /// # Arguments
    ///
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn required_workspace(&self, shape: Shape<3>) -> Result<usize> {
        let shape = shape.local_extents()?;
        let [depth, h, w] = shape;
        let planes = 2 + self.slots() + 3 * usize::from(self.tensor());
        let base = (h * w).checked_mul(planes).ok_or(ImageError::Overflow)?;
        if self.method != Method::Centered4 {
            return Ok(base);
        }
        depth.checked_add(4).ok_or(ImageError::Overflow)?;
        h.checked_add(w)
            .and_then(|v| v.checked_mul(12))
            .and_then(|v| base.checked_add(v))
            .ok_or(ImageError::Overflow)
    }

    fn validate_output<T>(&self, n: usize, out: &[&mut [T]]) -> Result<()> {
        let count = match self.kind {
            Kind::Gradient => 3,
            Kind::Full => 12,
            _ => 6,
        };
        if out.len() != count || out.iter().any(|s| s.len() != n) {
            return Err(ImageError::Buffer);
        }
        Ok(())
    }

    /// Compute the requested derivative or tensor fields, reserving the operator’s temporary planes.
    ///
    /// # Arguments
    ///
    /// * `src` — A contiguous Float32 or Float64 volume. Supply finite samples
    ///   with representable intermediate results.
    /// * `out` — One independent writable slice per component in [`Kind`] order,
    ///   each with exactly `src.shape().elements()?` entries of the input type.
    ///
    /// # Errors
    ///
    /// Before writing, returns [`ImageError::Layout`] for noncontiguous input,
    /// [`ImageError::Buffer`] for the wrong number or length of output slices,
    /// or [`ImageError::Workspace`] for insufficient scratch.
    #[inline]
    pub fn apply<T: OperatorSample>(&self, src: View<T, 3>, out: &mut [&mut [T]]) -> Result<()> {
        self.validate_output(
            src.packed(src.region()).ok_or(ImageError::Layout)?.len(),
            out,
        )?;
        let mut work = crate::types::filled(self.required_workspace(src.shape())?, T::default())?;
        self.apply_with_workspace(src, &mut work, out)
    }

    /// Compute the selected gradient, Hessian or structure tensor eigensystem at every voxel
    /// using the supplied workspace.
    ///
    /// Each output slice follows the input's flattened ZYX order, with X
    /// varying fastest. For tensor modes the first three slices hold descending
    /// eigenvalues. Slices 3–5 hold the selected XYZ direction. In [`Kind::Full`],
    /// slices 3–5, 6–8 and 9–11 hold the largest, middle and smallest directions.
    /// The solver flips a vector if its component product is negative.
    ///
    /// # Arguments
    ///
    /// * `src` — A contiguous Float32 or Float64 volume. Supply finite samples
    ///   with representable intermediate results.
    /// * `work` — At least `self.required_workspace(src.shape())?` elements.
    ///   The unused tail is left untouched.
    /// * `out` — One independent writable slice per component in [`Kind`] order,
    ///   each with exactly `src.shape().elements()?` entries of the input type.
    ///
    /// # Errors
    ///
    /// Before writing, returns [`ImageError::Layout`] for noncontiguous input,
    /// [`ImageError::Buffer`] for the wrong number or length of output slices,
    /// or [`ImageError::Workspace`] for insufficient scratch.
    pub fn apply_with_workspace<T: OperatorSample>(
        &self,
        src: View<T, 3>,
        work: &mut [T],
        out: &mut [&mut [T]],
    ) -> Result<()> {
        let domain = src.shape();
        let shape = domain.local_extents()?;
        let src = src.packed(src.region()).ok_or(ImageError::Layout)?;
        self.boundary.validate()?;
        self.validate_output(src.len(), out)?;
        let work = work
            .get_mut(..self.required_workspace(domain)?)
            .ok_or(ImageError::Workspace)?;
        let [depth, h, w] = shape;
        let area = h * w;
        let (tmp, rest) = work.split_at_mut(2 * area);
        let (ring, rest) = rest.split_at_mut(self.slots() * area);
        let (grad, faces) = rest.split_at_mut(if self.tensor() { 3 * area } else { 0 });
        // Only three XY perimeters are live. After consuming center z, its
        // slot is free for z+3, while the Z stencil still needs five planes.
        let face_len = faces.len() / 3;
        let mut next = 0;
        let mut pending = 0;
        for z in 0..depth {
            let start = z * area;
            if self.method == Method::Centered4 {
                while next <= z + 4 {
                    let slot = next.saturating_sub(2) % 3 * face_len;
                    centered4::plane(
                        shape,
                        (&self.kernel, self.boundary),
                        src,
                        next,
                        tmp,
                        ring,
                        &mut faces[slot..slot + face_len],
                    );
                    next += 1;
                }
            } else if self.method == Method::Centered {
                // Virtual coordinates -1..depth put opposite faces in distinct slots,
                // including when the physical depth is a multiple of three.
                while next <= z + 2 {
                    let slot = next % 3 * area;
                    let dest = &mut ring[slot..slot + area];
                    if let Some(q) = self.boundary.offset(next, -1, depth) {
                        self.plane(src, q, w, None, tmp, dest);
                    } else {
                        dest.fill(T::truncate(self.boundary.fill()));
                    }
                    next += 1;
                }
                if self.kind == Kind::Hessian {
                    hessian(shape, z, ring, self.boundary, out);
                    continue;
                }
            }
            for axis in 0..3 {
                let dst = if self.tensor() {
                    &mut grad[axis * area..(axis + 1) * area]
                } else {
                    &mut out[axis][start..start + area]
                };
                match self.method {
                    Method::Centered => centered(shape, z, axis, ring, self.boundary, dst),
                    Method::Gaussian => self.plane(src, z, w, Some(axis), tmp, dst),
                    Method::Centered4 => centered4::partial(
                        shape,
                        z,
                        axis,
                        ring,
                        &faces[z % 3 * face_len..][..face_len],
                        dst,
                    ),
                }
            }
            if self.tensor() {
                self.accumulate(shape, z, grad, tmp, out);
                let r = self.integration.len() / 2;
                while pending < depth && (z == depth - 1 || pending + r <= z) {
                    self.finish(shape, pending, tmp, out)?;
                    pending += 1;
                }
            }
        }
        Ok(())
    }

    fn plane<T: Scalar>(
        &self,
        src: &[T],
        z: usize,
        w: usize,
        axis: Option<usize>,
        tmp: &mut [T],
        dst: &mut [T],
    ) {
        let (a, b) = tmp.split_at_mut(dst.len());
        let k = &self.kernel;
        if axis == Some(0) {
            odd_columns(&self.derivative, self.boundary, src, z, a);
        } else {
            columns(k, self.boundary, self.boundary.fill(), src, z, a);
        }
        for (y, row) in b.chunks_exact_mut(w).enumerate() {
            if axis == Some(1) {
                odd_columns(&self.derivative, self.boundary, a, y, row);
            } else {
                columns(k, self.boundary, self.boundary.fill(), a, y, row);
            }
        }
        for (line, row) in b.chunks_exact(w).zip(dst.chunks_exact_mut(w)) {
            if axis == Some(2) {
                odd_x(&self.derivative, self.boundary, line, row);
            } else {
                smooth_x(k, self.boundary, self.boundary.fill(), line, row);
            }
        }
    }

    // Use the six final destinations as pending Z accumulators. Never retain
    // gradient images or materialize a separate tensor volume.
    fn accumulate<T: Scalar>(
        &self,
        [depth, h, w]: [usize; 3],
        z: usize,
        g: &[T],
        tmp: &mut [T],
        out: &mut [&mut [T]],
    ) {
        let area = h * w;
        let k = &self.integration;
        let r = k.len() / 2;
        let products = &mut tmp[..area];
        for (c, (a, b)) in [(2, 2), (2, 1), (2, 0), (1, 1), (1, 0), (0, 0)]
            .into_iter()
            .enumerate()
        {
            let left = &g[a * area..(a + 1) * area];
            let right = &g[b * area..(b + 1) * area];
            for ((p, &u), &v) in products.iter_mut().zip(left).zip(right) {
                *p = T::truncate(u.into() * v.into());
            }
            // CPU tuning: retain one hot product plane and stream contiguous
            // destination spans. Collapse repeated weights at nearest edges.
            for p in z.saturating_sub(r)..=(z + r).min(depth - 1) {
                let j = z + r - p;
                let first = if z == 0 { 0 } else { j };
                let last = if z == depth - 1 { k.len() - 1 } else { j };
                let wt = if first == last {
                    k[j]
                } else {
                    k[first..=last].iter().sum::<f64>()
                };
                let dst = &mut out[c][p * area..(p + 1) * area];
                if z == p.saturating_sub(r) {
                    for (v, &product) in dst.iter_mut().zip(products.iter()) {
                        *v = T::truncate(wt * product.into());
                    }
                } else {
                    for (v, &product) in dst.iter_mut().zip(products.iter()) {
                        *v = T::truncate(wt.mul_add(product.into(), (*v).into()));
                    }
                }
            }
        }
    }

    fn finish<T: Scalar>(
        &self,
        [_, h, w]: [usize; 3],
        z: usize,
        tmp: &mut [T],
        out: &mut [&mut [T]],
    ) -> Result<()> {
        let area = h * w;
        let base = z * area;
        let k = &self.integration;
        if k.len() > 1 {
            for component in &mut out[..6] {
                let plane = &mut component[base..base + area];
                for (y, row) in tmp[..area].chunks_exact_mut(w).enumerate() {
                    columns(k, Boundary::Nearest, 0., plane, y, row);
                }
                let (smoothed, scratch) = tmp.split_at_mut(area);
                let r = k.len() / 2;
                for (line, row) in smoothed.chunks_exact(w).zip(plane.chunks_exact_mut(w)) {
                    if scratch.len() >= w + 2 * r {
                        // CPU tuning: reuse idle pass storage for one extended
                        // line so wide kernels also run in contiguous blocks.
                        scratch[..r].fill(line[0]);
                        scratch[r..r + w].copy_from_slice(line);
                        scratch[r + w..w + 2 * r].fill(line[w - 1]);
                        reflect_forward(
                            k,
                            row,
                            |x| &scratch[r + x..],
                            |d, x| (&scratch[r + x - d..], &scratch[r + x + d..]),
                        );
                    } else {
                        smooth_x(k, Boundary::Nearest, 0., line, row);
                    }
                }
            }
        }
        let selected: &[usize] = match self.kind {
            Kind::Largest => &[0],
            Kind::Middle => &[1],
            Kind::Smallest => &[2],
            Kind::Full => &[0, 1, 2],
            Kind::Gradient | Kind::Hessian => unreachable!(),
        };
        for i in base..base + area {
            let (values, basis) =
                crate::linear_algebra::dense_eigen3(std::array::from_fn(|j| out[j][i].into()))?;
            for j in 0..3 {
                out[j][i] = T::truncate(values[j]);
            }
            for (slot, &j) in selected.iter().enumerate() {
                let v = basis[j];
                let sign = if v[0] * v[1] * v[2] < 0. { -1. } else { 1. };
                for a in 0..3 {
                    out[3 + 3 * slot + a][i] = T::truncate(sign * v[a]);
                }
            }
        }
        Ok(())
    }
}

fn centered<T: Scalar>(
    [_, h, w]: [usize; 3],
    z: usize,
    axis: usize,
    ring: &[T],
    edge: Boundary,
    dst: &mut [T],
) {
    let area = h * w;
    let base = (z + 1) % 3 * area;
    let diff = |a: T, b: T| T::truncate((b.into() - a.into()) * 0.5);
    if axis == 0 {
        let a = &ring[z % 3 * area..];
        let b = &ring[(z + 2) % 3 * area..];
        for (i, v) in dst.iter_mut().enumerate() {
            *v = diff(a[i], b[i]);
        }
        return;
    }
    let fill = T::truncate(edge.fill());
    for (y, out) in dst.chunks_exact_mut(w).enumerate() {
        if axis == 1 {
            let at = |d| edge.offset(y, d, h).map(|p| &ring[base + p * w..]);
            let (lo, hi) = (at(-1), at(1));
            for (x, v) in out.iter_mut().enumerate() {
                *v = diff(lo.map_or(fill, |a| a[x]), hi.map_or(fill, |a| a[x]));
            }
        } else {
            let row = &ring[base + y * w..][..w];
            let at = |x, d| edge.offset(x, d, w).map_or(fill, |p| row[p]);
            out[0] = diff(at(0, -1), at(0, 1));
            for (v, taps) in out[1..].iter_mut().zip(row.windows(3)) {
                *v = diff(taps[0], taps[2]);
            }
            if w > 1 {
                out[w - 1] = diff(at(w - 1, -1), at(w - 1, 1));
            }
        }
    }
}

fn hessian<T: Scalar>(
    [_, h, w]: [usize; 3],
    z: usize,
    ring: &[T],
    edge: Boundary,
    out: &mut [&mut [T]],
) {
    let area = h * w;
    let adjacent = |p: usize, n| [-1, 0, 1].map(|d| edge.offset(p, d, n));
    let planes = [z, z + 1, z + 2].map(|p| p % 3 * area);
    let fill = T::truncate(edge.fill()).into();
    for y in 0..h {
        let rows = adjacent(y, h);
        for x in 0..w {
            let cols = adjacent(x, w);
            let at = |[i, j, k]: [usize; 3]| {
                rows[j]
                    .zip(cols[k])
                    .map_or(fill, |(a, b)| ring[planes[i] + a * w + b].into())
            };
            let index = z * area + y * w + x;
            // CPU tuning: name all six stencils so the compiler can share
            // the center and resolve each of the 19 locations directly.
            let center = at([1, 1, 1]);
            let second = |lo, hi| T::truncate(at(lo) - 2. * center + at(hi));
            let mixed = |a, b, c, d| {
                let lo = T::truncate((at(b) - at(a)) * 0.5);
                let hi = T::truncate((at(d) - at(c)) * 0.5);
                T::truncate((hi.into() - lo.into()) * 0.5)
            };
            out[0][index] = second([0, 1, 1], [2, 1, 1]);
            out[1][index] = mixed([0, 0, 1], [0, 2, 1], [2, 0, 1], [2, 2, 1]);
            out[2][index] = mixed([0, 1, 0], [0, 1, 2], [2, 1, 0], [2, 1, 2]);
            out[3][index] = second([1, 0, 1], [1, 2, 1]);
            out[4][index] = mixed([1, 0, 0], [1, 0, 2], [1, 2, 0], [1, 2, 2]);
            out[5][index] = second([1, 1, 0], [1, 1, 2]);
        }
    }
}
