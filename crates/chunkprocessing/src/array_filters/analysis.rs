mod fourth;

use super::{
    elements,
    smoothing::{columns, smooth_x},
    Mode,
};
use crate::{region::Result, ImageError, Scalar};
use crate::{Gaussian, GaussianMode};

/// Floating component storage for derivatives and eigenpairs.
pub trait AnalysisSample: Scalar {}
impl AnalysisSample for f32 {}
impl AnalysisSample for f64 {}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Gradient,
    Hessian,
    Smallest,
    Full,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Centered,
    Gaussian,
    Centered4,
}

/// Nearest-edge floating derivative analysis of a dense ZYX volume.
pub struct Analysis {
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
    let [k, _, _] = Gaussian::new([s, 0., 0.], None, GaussianMode::ZyxReflect)?.weights;
    Ok(k)
}

impl Analysis {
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
            derivative = crate::filled(r, 0.)?;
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
        matches!(self.kind, Kind::Smallest | Kind::Full)
    }

    fn slots(&self) -> usize {
        match self.method {
            Method::Gaussian => 0,
            Method::Centered => 3,
            Method::Centered4 => 5,
        }
    }

    pub fn workspace(&self, shape: [usize; 3]) -> Result<usize> {
        elements(shape)?;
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

    pub fn apply_into<T: AnalysisSample>(
        &self,
        shape: [usize; 3],
        src: &[T],
        out: &mut [&mut [T]],
        work: &mut [T],
    ) -> Result<()> {
        let n = elements(shape)?;
        let count = match self.kind {
            Kind::Gradient => 3,
            Kind::Full => 12,
            _ => 6,
        };
        if src.len() != n || out.len() != count || out.iter().any(|s| s.len() != n) {
            return Err(ImageError::Buffer);
        }
        let work = work
            .get_mut(..self.workspace(shape)?)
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
                    fourth::plane(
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
                    Method::Centered4 => fourth::derivative(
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
            self.odd(src, z, a);
        } else {
            columns(k, Mode::Nearest, 0., src, z, a);
        }
        for (y, row) in b.chunks_exact_mut(w).enumerate() {
            if axis == Some(1) {
                self.odd(a, y, row);
            } else {
                columns(k, Mode::Nearest, 0., a, y, row);
            }
        }
        for (line, row) in b.chunks_exact(w).zip(dst.chunks_exact_mut(w)) {
            if axis == Some(2) {
                for (x, v) in row.iter_mut().enumerate() {
                    let mut sum = 0.;
                    for (i, &wt) in self.derivative.iter().enumerate() {
                        let d = self.derivative.len() - i;
                        sum = wt.mul_add(
                            line[(x + d).min(w - 1)].into() - line[x.saturating_sub(d)].into(),
                            sum,
                        );
                    }
                    *v = T::truncate(sum);
                }
            } else {
                smooth_x(k, Mode::Nearest, 0., line, row);
            }
        }
    }

    // CPU numerics: odd sampled derivative, farthest pair first.
    fn odd<T: Scalar>(&self, src: &[T], pos: usize, out: &mut [T]) {
        let stride = out.len();
        let limit = src.len() / stride - 1;
        for (block, chunk) in out.chunks_mut(64).enumerate() {
            let mut sums = [0.; 64];
            for (i, &wt) in self.derivative.iter().enumerate() {
                let d = self.derivative.len() - i;
                let lo = pos.saturating_sub(d) * stride + 64 * block;
                let hi = (pos + d).min(limit) * stride + 64 * block;
                for (j, sum) in sums[..chunk.len()].iter_mut().enumerate() {
                    *sum = wt.mul_add(src[hi + j].into() - src[lo + j].into(), *sum);
                }
            }
            for (v, sum) in chunk.iter_mut().zip(sums) {
                *v = T::truncate(sum);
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
                    columns(k, Mode::Nearest, 0., plane, y, row);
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
                        crate::gaussian::reflect_forward(
                            k,
                            row,
                            |x| &scratch[r + x..],
                            |d, x| (&scratch[r + x - d..], &scratch[r + x + d..]),
                        );
                    } else {
                        smooth_x(k, Mode::Nearest, 0., line, row);
                    }
                }
            }
        }
        for i in base..base + area {
            let (values, basis) =
                crate::tensor::dense_eigen3(std::array::from_fn(|j| out[j][i].into()))?;
            for j in 0..3 {
                out[j][i] = T::truncate(values[2 - j]);
                if j == 0 || self.kind == Kind::Full {
                    let v = basis[2 - j];
                    let sign = if v[0] * v[1] * v[2] < 0. { -1. } else { 1. };
                    for a in 0..3 {
                        out[3 + 3 * j + a][i] = T::truncate(sign * v[a]);
                    }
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
