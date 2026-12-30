//! Float64 intermediates for integer destinations. The caller owns all variable storage.
use super::{gaussian_derivative, GaussianPartial};
use crate::{convolution::normalized_into, Boundary};
use crate::{region::Result, ImageError, Scalar, Shape, View, ViewMut};

struct Layout {
    axes: [(usize, Boundary); 3],
    active: usize,
    taps: [usize; 3],
    tile: [usize; 2],
    slots: usize,
    line: usize,
    len: usize,
}

fn layout(shape: [usize; 3], p: &GaussianPartial) -> Result<Layout> {
    gaussian_derivative::validate(p)?;
    let passes = p.passes();
    let mut axes = passes;
    let mut active = 0;
    let mut taps = [0; 3];
    let mut len = 0usize;
    for (axis, boundary) in passes {
        let s = p.sigma[axis];
        if s == 0. {
            continue;
        }
        let r = p.radius.map_or((4. * s + 0.5) as usize, |r| r[axis]);
        let n = r
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or(ImageError::Overflow)?;
        taps[axis] = n;
        len = len.checked_add(n).ok_or(ImageError::Overflow)?;
        axes[active] = (axis, boundary);
        active += 1;
    }
    for (pass, slot) in passes
        .into_iter()
        .filter(|&(a, _)| taps[a] == 0)
        .zip(active..)
    {
        axes[slot] = pass;
    }
    let [a, b, c] = axes.map(|(i, _)| shape[i]);
    let line = if active >= 2 { b } else { 0 };
    let slots = taps[axes[2].0].min(c);
    // Limit a wide final support to half an AB plane per slot, unless
    // both earlier axes are singletons and the image is itself one line.
    let tile = if slots == c && a > 1 {
        [a.div_ceil(2), b]
    } else if slots == c {
        [a, b.div_ceil(2)]
    } else {
        [a, b]
    };
    let cache = slots * tile[0] * tile[1]; // bounded by checked shape product
    len = len
        .checked_add(line)
        .and_then(|v| v.checked_add(cache))
        .filter(|&v| v <= isize::MAX as usize / 8)
        .ok_or(ImageError::Overflow)?;
    Ok(Layout {
        axes,
        active,
        taps,
        tile,
        slots,
        line,
        len,
    })
}

impl GaussianPartial {
    /// Return the number of Float64 workspace elements for a Gaussian partial with integer output.
    /// This includes coefficients, a line and a tiled rolling cache.
    ///
    /// * `shape` — Logical YX or ZYX image dimensions.
    pub fn required_integer_workspace<const D: usize>(&self, shape: Shape<D>) -> Result<usize> {
        if D == 2 && (self.sigma[0] != 0. || self.orders[0] != 0) {
            return Err(ImageError::Axis);
        }
        let shape = shape.spatial()?;
        Ok(layout(shape.local_extents()?, self)?.len)
    }
}

#[derive(Clone, Copy)]
struct Pass<'a> {
    n: usize,
    stride: usize,
    boundary: Boundary,
    k: &'a [f64],
    odd: bool,
    fill: f64,
}

impl Pass<'_> {
    // CPU numerics: match the sampled floating kernel's farthest-first pairs.
    fn apply(self, i: usize, get: impl Fn(usize) -> f64) -> f64 {
        // CPU tuning: resolve the physical edge once for the whole support.
        let r = self.k.len() / 2;
        if i >= r && r < self.n - i {
            return self.sum(get(i), |d| (get(i - d as usize), get(i + d as usize)));
        }
        let at = |delta| {
            self.boundary
                .offset(i, delta, self.n)
                .map_or(self.fill, &get)
        };
        self.sum(get(i), |d| (at(-d), at(d)))
    }
    fn sum(self, center: f64, pair: impl Fn(i64) -> (f64, f64)) -> f64 {
        let r = self.k.len() / 2;
        let mut v = self.k[r] * center;
        for (t, &w) in self.k[..r].iter().enumerate() {
            let (lo, hi) = pair((r - t) as i64);
            v = w.mul_add(if self.odd { hi - lo } else { lo + hi }, v);
        }
        v
    }
}

impl GaussianPartial {
    /// Compute a Gaussian partial with one final rounded, saturating integer store.
    /// Each pass preserves signed, fractional results in Float64 until that store.
    /// Use [Self::required_integer_workspace] to check the cache size in advance.
    ///
    /// * `src` — Packed YX or ZYX integer image.
    /// * `dst` — Output image of the same type and shape.
    pub fn convolve_integer<T: Scalar, const D: usize>(
        &self,
        src: View<T, D>,
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        dst.check_packed(src.shape())?;
        src.into_packed()?;
        let n = self.required_integer_workspace(src.shape())?;
        let mut work = crate::types::filled(n, 0.)?;
        self.convolve_integer_with_workspace(src, &mut work, dst)
    }

    /// Compute a Gaussian partial with caller-owned coefficient and cache storage.
    /// Each pass uses Float64. Only the final integer store rounds to nearest
    /// with ties to even and saturates to the destination range.
    ///
    /// * `src` — Packed YX or ZYX integer image.
    /// * `work` — At least [Self::required_integer_workspace] Float64 elements.
    /// * `dst` — Output image of the same type and shape.
    pub fn convolve_integer_with_workspace<T: Scalar, const D: usize>(
        &self,
        src: View<T, D>,
        work: &mut [f64],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        if D == 2 && (self.sigma[0] != 0. || self.orders[0] != 0) {
            return Err(ImageError::Axis);
        }
        let (src, dst) = (src.spatial()?, dst.spatial()?);
        let shape = src.shape().local_extents()?;
        let dst = dst.packed_for(src.shape())?;
        let src = src.into_packed()?;

        let l = layout(shape, self)?;
        let mut remaining = work.get_mut(..l.len).ok_or(ImageError::Workspace)?;
        if l.active == 0 {
            dst.copy_from_slice(src);
            return Ok(());
        }
        let mut weights = [&[][..]; 3];
        for (axis, k) in weights.iter_mut().enumerate() {
            let (buf, rest) = remaining.split_at_mut(l.taps[axis]);
            remaining = rest;
            if !buf.is_empty() {
                normalized_into(self.sigma[axis], buf);
                gaussian_derivative::differentiate(buf, self.orders[axis], self.sigma[axis])?;
            }
            *k = buf;
        }
        let [a, b, c] = l.axes.map(|(axis, boundary)| Pass {
            n: shape[axis],
            stride: shape[axis + 1..].iter().product(),
            boundary,
            k: weights[axis],
            odd: !self.orders[axis].is_multiple_of(2),
            fill: boundary.fill(),
        });
        let (line, cache) = remaining.split_at_mut(l.line);
        let first = |i: usize, j: usize, z: usize| {
            a.apply(i, |x| {
                src[x * a.stride + j * b.stride + z * c.stride].into()
            })
        };
        if l.active < 3 {
            for z in 0..c.n {
                for i in 0..a.n {
                    for (j, v) in line.iter_mut().enumerate() {
                        *v = first(i, j, z);
                    }
                    for j in 0..b.n {
                        let v = if l.active == 1 {
                            first(i, j, z)
                        } else {
                            b.apply(j, |y| line[y])
                        };
                        dst[i * a.stride + j * b.stride + z * c.stride] = T::nearest(v);
                    }
                }
            }
            return Ok(());
        }
        let [ta, tb] = l.tile;
        let plane = ta * tb;
        let r = c.k.len() / 2;
        for i0 in (0..a.n).step_by(ta) {
            for j0 in (0..b.n).step_by(tb) {
                let rows = ta.min(a.n - i0);
                let cols = tb.min(b.n - j0);
                let mut populate = |slot: usize, z: Option<usize>, cache: &mut [f64]| {
                    let buf = &mut cache[slot * plane..(slot + 1) * plane];
                    let Some(z) = z else {
                        buf.fill(c.fill);
                        return;
                    };
                    for i in 0..rows {
                        for (j, v) in line.iter_mut().enumerate() {
                            *v = first(i0 + i, j, z);
                        }
                        for j in 0..cols {
                            buf[i * tb + j] = b.apply(j0 + j, |y| line[y]);
                        }
                    }
                };
                // Wide supports reuse physical planes. Narrow supports rotate
                // virtual positions, including repeated borders, without a key table.
                let wide = l.slots == c.n;
                for slot in 0..l.slots {
                    populate(
                        slot,
                        if wide {
                            Some(slot)
                        } else {
                            c.boundary.offset(0, slot as i64 - r as i64, c.n)
                        },
                        cache,
                    );
                }
                for z in 0..c.n {
                    if !wide && z > 0 {
                        populate(
                            (z - 1) % l.slots,
                            c.boundary.offset(z, r as i64, c.n),
                            cache,
                        );
                    }
                    for i in 0..rows {
                        for j in 0..cols {
                            let at = |slot: usize| cache[slot * plane + i * tb + j];
                            let v = if wide {
                                c.apply(z, at)
                            } else {
                                let center = z + r;
                                c.sum(at(center % l.slots), |d| {
                                    (
                                        at((center - d as usize) % l.slots),
                                        at((center + d as usize) % l.slots),
                                    )
                                })
                            };
                            dst[(i0 + i) * a.stride + (j0 + j) * b.stride + z * c.stride] =
                                T::nearest(v);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
