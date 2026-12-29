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
use crate::{Gaussian, GaussianOptions};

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
    /// Smooth once, then take centered differences. At an edge, repeat the
    /// nearest **smoothed** sample. The first derivative is half the difference
    /// between the next and previous samples. For a Hessian, use three-point
    /// second differences on the diagonal and successive first differences
    /// for the mixed terms.
    Centered,
    /// Differentiate with a sampled first derivative of the Gaussian along
    /// one axis and smooth along the other two. Requires positive `sigma`.
    /// If the sampled radius rounds to zero, the derivative is zero.
    Gaussian,
    /// Use a fourth-order centered first difference over five positions.
    /// Extend the **input** by repeating its nearest edge samples before
    /// smoothing, so the stencil can use smoothed values beyond the image.
    Centered4,
}

/// Compute the gradient, Hessian or structure tensor eigenpairs of a dense 3D image.
///
/// Use [`Kind::Gradient`] to measure how fast intensity changes along each
/// axis or [`Kind::Hessian`] to measure local curvature. Derivatives are in
/// voxel units, with one sample step along each axis. The image edges use
/// nearest-neighbor extension as described by [`Method`].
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
/// Prepare coefficients once with [`Operator::new`]. For each image shape,
/// size the scratch buffer with [`Operator::required_workspace`]. Reuse the
/// operator and buffer across calls to [`Operator::apply`]. For a given operator,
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
/// let operator = Operator::new(Kind::Gradient, Method::Centered, 0.0, 0.0)?;
/// let mut work = vec![0.0; operator.required_workspace(shape)?];
/// let [mut dz, mut dy, mut dx] = [[0.0; 27]; 3];
/// operator.apply(src, &mut work, &mut [&mut dz, &mut dy, &mut dx])?;
/// assert_eq!([dz[13], dy[13], dx[13]], [100.0, 10.0, 1.0]);
/// assert_eq!(dx[12], 0.5);
/// # Ok(())
/// # }
/// ```
pub struct Operator {
    kind: Kind,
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
        Gaussian::with_options([s, 0., 0.], None, GaussianOptions::ZYX_REFLECT)?.weights;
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
                *v = kernel[i] * (r - i) as f64 / (sigma * sigma);
            }
        }
        Ok(Self {
            kind,
            method,
            kernel,
            derivative,
            integration: taps(rho)?,
        })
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
    pub fn apply<T: OperatorSample>(
        &self,
        src: View<T, 3>,
        work: &mut [T],
        out: &mut [&mut [T]],
    ) -> Result<()> {
        let domain = src.shape();
        let shape = domain.local_extents()?;
        let src = src.packed(src.region()).ok_or(ImageError::Layout)?;
        let n = src.len();
        let count = match self.kind {
            Kind::Gradient => 3,
            Kind::Full => 12,
            _ => 6,
        };
        if out.len() != count || out.iter().any(|s| s.len() != n) {
            return Err(ImageError::Buffer);
        }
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
                        &self.kernel,
                        src,
                        next,
                        tmp,
                        ring,
                        &mut faces[slot..slot + face_len],
                    );
                    next += 1;
                }
            } else if self.method == Method::Centered {
                while next < depth && next <= z + 1 {
                    let slot = next % 3 * area;
                    self.plane(src, next, w, None, tmp, &mut ring[slot..slot + area]);
                    next += 1;
                }
                if self.kind == Kind::Hessian {
                    hessian(shape, z, ring, out);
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
                    Method::Centered => centered(shape, z, axis, ring, dst),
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
            odd_columns(&self.derivative, Boundary::Nearest, src, z, a);
        } else {
            columns(k, Boundary::Nearest, 0., src, z, a);
        }
        for (y, row) in b.chunks_exact_mut(w).enumerate() {
            if axis == Some(1) {
                odd_columns(&self.derivative, Boundary::Nearest, a, y, row);
            } else {
                columns(k, Boundary::Nearest, 0., a, y, row);
            }
        }
        for (line, row) in b.chunks_exact(w).zip(dst.chunks_exact_mut(w)) {
            if axis == Some(2) {
                odd_x(&self.derivative, Boundary::Nearest, line, row);
            } else {
                smooth_x(k, Boundary::Nearest, 0., line, row);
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

fn centered<T: Scalar>([d, h, w]: [usize; 3], z: usize, axis: usize, ring: &[T], dst: &mut [T]) {
    let area = h * w;
    let base = z % 3 * area;
    for (i, v) in dst.iter_mut().enumerate() {
        let (lo, hi) = match axis {
            0 => (
                z.saturating_sub(1) % 3 * area + i,
                (z + 1).min(d - 1) % 3 * area + i,
            ),
            1 => (
                base + if i >= w { i - w } else { i },
                base + if i + w < area { i + w } else { i },
            ),
            _ => (
                base + i - usize::from(i % w != 0),
                base + i + usize::from(i % w != w - 1),
            ),
        };
        *v = T::truncate((ring[hi].into() - ring[lo].into()) * 0.5);
    }
}

fn hessian<T: Scalar>([d, h, w]: [usize; 3], z: usize, ring: &[T], out: &mut [&mut [T]]) {
    let area = h * w;
    let adjacent = |p: usize, n: usize| [p.saturating_sub(1), p, (p + 1).min(n - 1)];
    let planes = adjacent(z, d).map(|p| p % 3 * area);
    for y in 0..h {
        let rows = adjacent(y, h).map(|p| p * w);
        for x in 0..w {
            let cols = adjacent(x, w);
            let at = |[i, j, k]: [usize; 3]| ring[planes[i] + rows[j] + cols[k]].into();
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
