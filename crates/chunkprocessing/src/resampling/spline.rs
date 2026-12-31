//! Centered cardinal splines. Invert the sampled basis on complete lines,
//! then evaluate one tensor product per output point.
use super::coordinates::{check_strides, dense_strides, map_into, validate, Exterior, Mapping};
use crate::{region::Result, ImageError, Scalar, Shape, View, ViewMut};

/// Prefilter and evaluate a centered cardinal spline with a single coefficient field.
pub struct Spline {
    /// Number of spatial axes. Use two for a YX view. A ZYX view also accepts two at depth one.
    pub rank: usize,
    /// Polynomial degree from two through five.
    pub order: u8,
    /// Physical boundary rule.
    pub exterior: Exterior,
    /// Finite exterior sample for constant modes.
    pub fill: f64,
}

// Stable roots of the symmetric integer-sample polynomials of B2..B5.
// Omitting normalization, the first halves through the center are
// [1,6], [1,4], [1,76,230], and [1,26,66].
fn poles(order: u8) -> &'static [f64] {
    match order {
        2 => &[-0.1715728752538099],
        3 => &[-0.2679491924311227],
        4 => &[-0.3613412259002202, -0.013725429297339121],
        5 => &[-0.4305753470999738, -0.04309628820326465],
        _ => unreachable!(),
    }
}

fn prefilter(data: &mut [f64], dims: [usize; 3], axis: usize, roots: &[f64], reflect: bool) {
    let n = dims[axis];
    if n == 1 {
        return;
    }
    let stride = dims[axis + 1..].iter().product::<usize>();
    let gain: f64 = roots.iter().map(|z| (1. - z) * (1. - 1. / z)).product();
    let period = if reflect { 2 * n } else { 2 * (n - 1) };
    for block in data.chunks_exact_mut(n * stride) {
        for v in &mut *block {
            *v *= gain;
        }
        for &z in roots {
            let norm = 1. - z.powi(period.min(2048) as i32);
            for j in 0..stride {
                let x = &mut block[j..];
                // Sum one period of the reflected causal history. Beyond
                // 2048 terms even the largest pole times f64::MAX is negligible.
                let mut initial = 0.;
                for i in (0..period.min(2048)).rev() {
                    let k = if reflect {
                        i.saturating_sub(1).min(period - i)
                    } else {
                        i.min(period - i)
                    };
                    initial = x[k * stride] + z * initial;
                }
                x[0] = initial / norm;
                for i in 1..n {
                    x[i * stride] += z * x[(i - 1) * stride];
                }
                let last = (n - 1) * stride;
                x[last] = if reflect {
                    x[last] * z / (z - 1.)
                } else {
                    (x[last] + z * x[last - stride]) * z / (z * z - 1.)
                };
                for i in (0..n - 1).rev() {
                    x[i * stride] = z * (x[(i + 1) * stride] - x[i * stride]);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Taps {
    weights: [f64; 6],
    indices: [usize; 6],
}

impl Taps {
    fn new(pos: f64, n: usize, degree: usize, mode: Exterior) -> Self {
        let mut taps = Self {
            weights: [0.; 6],
            indices: [0; 6],
        };
        taps.weights[0] = 1.;
        let u = if degree.is_multiple_of(2) {
            pos + 0.5
        } else {
            pos
        };
        let t = u - u.floor();
        // Uniform Cox-de Boor recurrence, updating from right to left.
        for k in 1..=degree {
            for j in (1..=k).rev() {
                taps.weights[j] = ((t + (k - j) as f64) * taps.weights[j - 1]
                    + (j as f64 + 1. - t) * taps.weights[j])
                    / k as f64;
            }
            taps.weights[0] *= (1. - t) / k as f64;
        }
        let start = u.floor().clamp(-8., n as f64 + 8.) as isize - (degree / 2) as isize;
        for (j, index) in taps.indices[..=degree].iter_mut().enumerate() {
            let i = start + j as isize;
            *index = if (i as usize) < n {
                i as usize
            } else {
                match mode {
                    Exterior::GridConstant => n,
                    Exterior::Nearest => i.clamp(0, n as isize - 1) as usize,
                    Exterior::Constant if n == 1 => 0,
                    Exterior::Constant => {
                        let period = 2 * (n as isize - 1);
                        let q = i.rem_euclid(period);
                        q.min(period - q) as usize
                    }
                }
            };
        }
        taps
    }
}

impl Spline {
    fn padding(&self) -> [usize; 3] {
        std::array::from_fn(|i| {
            if i + self.rank >= 3 && self.exterior != Exterior::Constant {
                12
            } else {
                0
            }
        })
    }

    /// Return the scratch length in Float64 coefficients needed for spline interpolation,
    /// including the border extension on real axes.
    ///
    /// # Arguments
    ///
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn required_workspace<const D: usize>(&self, shape: Shape<D>) -> Result<usize> {
        if D == 2 && self.rank != 2 {
            return Err(ImageError::Rank);
        }
        let shape = shape.spatial()?;
        if !(2..=3).contains(&self.rank) || (self.rank == 2 && shape.extents()[0] != 1) {
            return Err(ImageError::Rank);
        }
        if !(2..=5).contains(&self.order) || !self.fill.is_finite() {
            return Err(ImageError::Kernel);
        }
        shape.elements()?;
        let mut len = 1usize;
        for (n, p) in shape.extents().into_iter().zip(self.padding()) {
            len = len
                .checked_mul(
                    (n as usize)
                        .checked_add(2 * p)
                        .ok_or(ImageError::Overflow)?,
                )
                .ok_or(ImageError::Overflow)?;
        }
        if len > isize::MAX as usize / 8 {
            return Err(ImageError::Overflow);
        }
        Ok(len)
    }

    /// Interpolate a complete image with a temporary Float64 spline coefficient field.
    /// The boundary rule may require padding. Use `required_workspace` to check the field size.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `mapping` — Output-to-input coordinate rule in array order.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    #[inline]
    pub fn resample_into<T: Scalar, const D: usize>(
        &self,
        src: View<T, D>,
        mapping: Mapping<'_>,
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        let shape = src.shape();
        let data = src.into_packed()?;
        self.resample_strided_into(data, shape, dense_strides(shape, data.len())?, mapping, dst)
    }

    /// Populate the coefficient field from source samples and interpolate directly into the output.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `mapping` — Output-to-input coordinate rule in array order.
    /// * `work` — Float64 coefficient storage sized by required_workspace for the input shape.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn resample_with_workspace_into<T: Scalar, const D: usize>(
        &self,
        src: View<T, D>,
        mapping: Mapping<'_>,
        work: &mut [f64],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        let shape = src.shape();
        let data = src.into_packed()?;
        self.resample_strided_with_workspace_into(
            data,
            shape,
            dense_strides(shape, data.len())?,
            mapping,
            work,
            dst,
        )
    }

    /// Interpolate a strided image using a temporary Float64 spline coefficient field.
    ///
    /// # Arguments
    ///
    /// * `src` — Borrowed storage beginning at the first logical sample, including gaps between
    ///   rows.
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    /// * `strides` — Distance in elements between adjacent samples along each logical axis.
    /// * `mapping` — Output-to-input coordinate rule in array order.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    #[inline]
    pub fn resample_strided_into<T: Scalar, const D: usize>(
        &self,
        src: &[T],
        shape: Shape<D>,
        strides: [usize; D],
        mapping: Mapping<'_>,
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        check_strides(shape, src.len(), strides)?;
        dst.check_packed(dst.shape())?;
        let mut work = crate::types::filled(self.required_workspace(shape)?, 0.)?;
        self.resample_strided_with_workspace_into(src, shape, strides, mapping, &mut work, dst)
    }

    /// Sample borrowed positive-stride source storage. Supply element strides in YX or ZYX order.
    ///
    /// # Arguments
    ///
    /// * `src` — Borrowed storage beginning at the first logical sample, including gaps between
    ///   rows.
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    /// * `strides` — Distance in elements between adjacent samples along each logical axis.
    /// * `mapping` — Output-to-input coordinate rule in array order.
    /// * `work` — Float64 coefficient storage sized by required_workspace for the input shape.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    #[allow(clippy::too_many_arguments)]
    pub fn resample_strided_with_workspace_into<T: Scalar, const D: usize>(
        &self,
        src: &[T],
        shape: Shape<D>,
        strides: [usize; D],
        mapping: Mapping<'_>,
        work: &mut [f64],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        mapping.check_axes::<D>()?;
        let len = self.required_workspace(shape)?;
        let shape = shape.spatial()?;
        let strides = crate::region::spatial(strides, 1)?;
        let dst = dst.spatial()?;
        check_strides(shape, src.len(), strides)?;
        let output = dst.shape();
        let dst = dst.into_packed()?;
        let coeff = work.get_mut(..len).ok_or(ImageError::Workspace)?;
        let dims = shape.extents().map(|n| n as usize);
        let target = output.extents().map(|n| n as usize);
        if matches!(mapping,Mapping::Points(z,_,_) if z.is_some()!=(self.rank==3)) {
            return Err(ImageError::Kernel);
        }
        validate(mapping, dims, target, dst.len())?;
        let pad = self.padding();
        let size: [usize; 3] = std::array::from_fn(|i| dims[i] + 2 * pad[i]);
        let [_, h, w] = size;
        let edge = |i: usize, a: usize| i.saturating_sub(pad[a]).min(dims[a] - 1);
        for (r, row) in coeff.chunks_exact_mut(w).enumerate() {
            let (z, y) = (r / h, r % h);
            let start = edge(z, 0) * strides[0] + edge(y, 1) * strides[1];
            if self.exterior == Exterior::GridConstant
                && (!(pad[0]..size[0] - pad[0]).contains(&z) || !(pad[1]..h - pad[1]).contains(&y))
            {
                row.fill(self.fill);
                continue;
            }
            for (v, &s) in row[pad[2]..w - pad[2]]
                .iter_mut()
                .zip(src[start..].iter().step_by(strides[2]))
            {
                *v = s.into();
            }
            if pad[2] > 0 {
                let (l, r) = if self.exterior == Exterior::Nearest {
                    (row[pad[2]], row[w - pad[2] - 1])
                } else {
                    (self.fill, self.fill)
                };
                row[..pad[2]].fill(l);
                row[w - pad[2]..].fill(r);
            }
        }
        for axis in 3 - self.rank..3 {
            prefilter(
                coeff,
                size,
                axis,
                poles(self.order),
                self.exterior == Exterior::Nearest,
            );
        }
        let degree = self.order as usize;
        let depth = if self.rank == 2 { 0 } else { degree };
        map_into(dims, target, dst, mapping, |p| {
            if self.exterior == Exterior::Constant
                && (3 - self.rank..3).any(|a| p[a] < 0. || p[a] > (dims[a] - 1) as f64)
            {
                return T::interpolated(self.fill);
            }
            // CPU numerics: reflection exchanges the two endpoints. At
            // the midpoint their exact weights are 1/2 for every degree.
            // Avoid perturbing an integer half tie in the recursive solve.
            if self.exterior == Exterior::Constant && dims.contains(&2) {
                for a in 3 - self.rank..3 {
                    if dims[a] == 2 && p[a] == 0.5 && (0..3).all(|b| b == a || p[b].fract() == 0.0)
                    {
                        let [i, j, k] = p.map(|x| x as usize);
                        let i = if self.rank == 2 { 0 } else { i };
                        let lo = i * strides[0] + j * strides[1] + k * strides[2];
                        let hi = lo + strides[a];
                        return T::interpolated(0.5 * src[lo].into() + 0.5 * src[hi].into());
                    }
                }
            }
            let [z, y, x]: [Taps; 3] = std::array::from_fn(|a| {
                Taps::new(
                    p[a] + pad[a] as f64,
                    size[a],
                    if a == 0 { depth } else { degree },
                    self.exterior,
                )
            });
            let mut sum = 0.;
            for i in 0..=depth {
                for j in 0..=degree {
                    let mut line = 0.;
                    for k in 0..=degree {
                        let v = if z.indices[i] >= size[0] || y.indices[j] >= h || x.indices[k] >= w
                        {
                            self.fill
                        } else {
                            coeff[(z.indices[i] * h + y.indices[j]) * w + x.indices[k]]
                        };
                        line = v.mul_add(x.weights[k], line);
                    }
                    sum = line.mul_add(z.weights[i] * y.weights[j], sum);
                }
            }
            T::interpolated(sum)
        });
        Ok(())
    }
}
