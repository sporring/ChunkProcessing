//! Reusable CPU FFT plans. Full or Hermitian X, disjoint depth batches.
use crate::{region::Result, types::filled, ImageError, View, ViewMut};
use std::f64::consts::TAU;

use super::Complex;
type Pair = [f64; 2];
fn mul([a, b]: Pair, [c, d]: Pair) -> Pair {
    [a * c - b * d, a * d + b * c]
}
fn cis(angle: f64) -> Pair {
    let (s, c) = angle.sin_cos();
    [c, s]
}
fn conj([x, y]: Pair) -> Pair {
    [x, -y]
}

struct Radix {
    len: usize,
    roots: Vec<Pair>,
}
impl Radix {
    fn new(n: usize) -> Result<Self> {
        let mut roots = filled(n / 2, [0.; 2])?;
        for (i, p) in roots.iter_mut().enumerate() {
            *p = cis(-TAU * i as f64 / n as f64)
        }
        Ok(Self { len: n, roots })
    }
    fn transform(&self, x: &mut [Pair], inverse: bool) {
        let n = self.len;
        if n == 1 {
            return;
        }
        let shift = usize::BITS - n.trailing_zeros();
        for i in 0..n {
            let j = i.reverse_bits() >> shift;
            if i < j {
                x.swap(i, j);
            }
        }
        let mut half = 1;
        while half < n {
            let stride = n / (half * 2);
            for group in x.chunks_exact_mut(half * 2) {
                let (left, right) = group.split_at_mut(half);
                for (i, (a, b)) in left.iter_mut().zip(right).enumerate() {
                    let root = self.roots[i * stride];
                    let [u, v] = mul(*b, if inverse { conj(root) } else { root });
                    *b = [a[0] - u, a[1] - v];
                    *a = [a[0] + u, a[1] + v];
                }
            }
            half *= 2;
        }
        if inverse {
            let scale = 1. / n as f64;
            for x in x.iter_mut().flatten() {
                *x *= scale;
            }
        }
    }
}

struct Axis {
    n: usize,
    fft: Radix,
    chirp: Vec<Pair>,
    kernel: Vec<Pair>,
}
impl Axis {
    fn new(n: usize) -> Result<Self> {
        if n.is_power_of_two() {
            return Ok(Self {
                n,
                fft: Radix::new(n)?,
                chirp: vec![],
                kernel: vec![],
            });
        }
        let m = n
            .checked_mul(2)
            .and_then(|v| (v - 1).checked_next_power_of_two())
            .ok_or(ImageError::Overflow)?;
        let fft = Radix::new(m)?;
        let mut chirp = filled(n, [0.; 2])?;
        let mut kernel = filled(m, [0.; 2])?;
        // Bluestein: exp(-2πijk/n) factors into chirps at i, j and i-j.
        for (i, c) in chirp.iter_mut().enumerate() {
            let square = (i as u128 * i as u128) % (2 * n as u128);
            *c = cis(-std::f64::consts::PI * square as f64 / n as f64);
            kernel[i] = conj(*c);
            if i != 0 {
                kernel[m - i] = conj(*c);
            }
        }
        fft.transform(&mut kernel, false);
        Ok(Self {
            n,
            fft,
            chirp,
            kernel,
        })
    }
    fn run(&self, line: &mut [Pair], inverse: bool) {
        if self.n == 1 {
            return;
        }
        let x = &mut line[..self.fft.len];
        if self.chirp.is_empty() {
            self.fft.transform(x, inverse);
            return;
        }
        for (a, &c) in x.iter_mut().zip(&self.chirp) {
            *a = mul(if inverse { conj(*a) } else { *a }, c);
        }
        x[self.n..].fill([0.; 2]);
        self.fft.transform(x, false);
        for (a, &b) in x.iter_mut().zip(&self.kernel) {
            *a = mul(*a, b)
        }
        self.fft.transform(x, true);
        for (a, &c) in x.iter_mut().zip(&self.chirp) {
            *a = mul(*a, c);
            if inverse {
                *a = conj(*a).map(|v| v / self.n as f64)
            }
        }
    }
    fn strided(&self, src: &mut [Complex], stride: usize, inverse: bool, work: &mut [Pair]) {
        if self.n == 1 {
            return;
        }
        for i in 0..self.n {
            work[i] = src[i * stride].map(f64::from);
        }
        self.run(work, inverse);
        for i in 0..self.n {
            src[i * stride] = work[i].map(|v| v as f32);
        }
    }
}

fn elements(shape: [usize; 3]) -> Result<usize> {
    if shape.contains(&0) {
        return Err(ImageError::Extent);
    }
    shape
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .ok_or(ImageError::Overflow)
}

/// Reusable transform tables and working storage for a dense volume.
pub struct FftPlan {
    n: usize,
    x: Axis,
    y: Axis,
    z: Axis,
    tail: Option<Axis>,
    work: Vec<Pair>,
}
impl FftPlan {
    /// Prepare transform tables and storage for the given ZYX domain and batch depth.
    ///
    /// # Arguments
    ///
    /// * `[d, h, w]` — Spatial depth, height and width before any spectrum packing.
    /// * `batch_depth` — Positive number of planes per independent transform. Use the full
    ///   depth for one XYZ transform. The last batch can be shorter.
    pub fn new([d, h, w]: [usize; 3], batch_depth: usize) -> Result<Self> {
        let n = elements([d, h, w])?;
        if batch_depth == 0 {
            return Err(ImageError::Extent);
        }
        let batch = batch_depth.min(d);
        let x = Axis::new(w)?;
        let y = Axis::new(h)?;
        let z = Axis::new(batch)?;
        let tail = (!d.is_multiple_of(batch))
            .then(|| Axis::new(d % batch))
            .transpose()?;
        let len = x
            .fft
            .len
            .max(y.fft.len)
            .max(z.fft.len)
            .max(tail.as_ref().map_or(0, |t| t.fft.len));
        Ok(Self {
            n,
            x,
            y,
            z,
            tail,
            work: filled(len, [0.; 2])?,
        })
    }
    fn yz(&mut self, src: &mut [Complex], width: usize, inverse: bool) {
        let area = self.y.n * width;
        for data in src.chunks_mut(area * self.z.n) {
            let axis = if data.len() == area * self.z.n {
                &self.z
            } else {
                self.tail.as_ref().unwrap()
            };
            if inverse {
                for i in 0..area {
                    axis.strided(&mut data[i..], area, true, &mut self.work);
                }
            }
            for plane in data.chunks_exact_mut(area) {
                for x in 0..width {
                    self.y
                        .strided(&mut plane[x..], width, inverse, &mut self.work);
                }
            }
            if !inverse {
                for i in 0..area {
                    axis.strided(&mut data[i..], area, false, &mut self.work);
                }
            }
        }
    }
    /// Transform complex samples in place, optionally using the inverse transform.
    ///
    /// # Arguments
    ///
    /// * `data` — Exclusive complex samples in the planned layout. The result replaces the
    ///   input.
    /// * `inverse` — Select the normalized inverse when true. The forward transform is
    ///   unscaled.
    pub fn transform_in_place(&mut self, data: &mut [Complex], inverse: bool) -> Result<()> {
        if data.len() != self.n {
            return Err(ImageError::Buffer);
        }
        if inverse {
            self.yz(data, self.x.n, true);
        }
        for row in data.chunks_exact_mut(self.x.n) {
            self.x.strided(row, 1, inverse, &mut self.work);
        }
        if !inverse {
            self.yz(data, self.x.n, false);
        }
        Ok(())
    }
    /// Write the full complex spectrum of a real volume.
    ///
    /// # Arguments
    ///
    /// * `src` — Borrowed samples in contiguous row-major order.
    /// * `dst` — Separate storage of the matching logical size.
    pub fn forward_into(&mut self, src: &[f32], dst: &mut [Complex]) -> Result<()> {
        self.forward(src, dst, self.x.n)
    }
    /// Write the Hermitian half spectrum with X length floor(width/2) + 1.
    ///
    /// # Arguments
    ///
    /// * `src` — Borrowed samples in contiguous row-major order.
    /// * `dst` — Complex bins in ZYX order with X length floor(W/2) + 1.
    pub fn forward_real_into(&mut self, src: &[f32], dst: &mut [Complex]) -> Result<()> {
        self.forward(src, dst, self.x.n / 2 + 1)
    }
    fn forward(&mut self, src: &[f32], dst: &mut [Complex], width: usize) -> Result<()> {
        if src.len() != self.n || dst.len() != self.n / self.x.n * width {
            return Err(ImageError::Buffer);
        }
        for (row, out) in src.chunks_exact(self.x.n).zip(dst.chunks_exact_mut(width)) {
            for (p, &x) in self.work.iter_mut().zip(row) {
                *p = [x.into(), 0.]
            }
            self.x.run(&mut self.work, false);
            for (d, x) in out.iter_mut().zip(&self.work) {
                *d = x.map(|v| v as f32);
            }
        }
        self.yz(dst, width, false);
        Ok(())
    }
    /// Invert a full spectrum into a real volume. The input spectrum is mutable workspace.
    ///
    /// # Arguments
    ///
    /// * `src` — Mutable spectrum in unshifted frequency order.
    /// * `dst` — Spatial samples at the original width, including odd widths.
    pub fn inverse_into(&mut self, src: &mut [Complex], dst: &mut [f32]) -> Result<()> {
        self.inverse(src, dst, self.x.n)
    }
    /// Invert a Hermitian half spectrum into a real volume using mutable input storage.
    ///
    /// # Arguments
    ///
    /// * `src` — Mutable spectrum in unshifted frequency order.
    /// * `dst` — Spatial samples at the original width, including odd widths.
    pub fn inverse_real_into(&mut self, src: &mut [Complex], dst: &mut [f32]) -> Result<()> {
        self.inverse(src, dst, self.x.n / 2 + 1)
    }
    fn inverse(&mut self, src: &mut [Complex], dst: &mut [f32], width: usize) -> Result<()> {
        if dst.len() != self.n || src.len() != self.n / self.x.n * width {
            return Err(ImageError::Buffer);
        }
        self.yz(src, width, true);
        for (row, out) in src.chunks_exact(width).zip(dst.chunks_exact_mut(self.x.n)) {
            for (p, x) in self.work.iter_mut().zip(row) {
                *p = x.map(f64::from)
            }
            for i in width..self.x.n {
                self.work[i] = conj(self.work[self.x.n - i]);
            }
            self.x.run(&mut self.work, true);
            for (d, x) in out.iter_mut().zip(&self.work) {
                *d = x[0] as f32;
            }
        }
        Ok(())
    }
}
/// Shift each frequency axis into a separate destination. Both views must
/// be contiguous, start at the origin and have matching extents.
///
/// # Arguments
///
/// * `src` — Borrowed samples in contiguous row-major order.
/// * `dst` — Separate storage of the matching logical size.
pub fn shift_into(src: View<Complex, 3>, dst: ViewMut<Complex, 3>) -> Result<()> {
    let [d, h, w] = src.shape().extents().map(|n| n as usize);
    let dst = dst.packed_for(src.shape())?;
    let src = src.into_packed()?;
    for (i, row) in src.chunks_exact(w).enumerate() {
        let y = (i % h + h / 2) % h;
        let z = (i / h + d / 2) % d;
        let base = (z * h + y) * w;
        let (left, right) = dst[base..base + w].split_at_mut(w / 2);
        let (first, last) = row.split_at(right.len());
        left.copy_from_slice(last);
        right.copy_from_slice(first);
    }
    Ok(())
}

/// Real-valued representation to extract from complex samples.
#[derive(Debug, Clone, Copy)]
pub enum Component {
    /// Real component.
    Real,
    /// Imaginary component.
    Imaginary,
    /// Euclidean modulus.
    Magnitude,
    /// Phase angle in radians.
    Phase,
}

/// Write complex samples from real and imaginary channels (`polar = false`)
/// or magnitudes and angles in radians (`polar = true`).
/// Both input lengths must match the destination. No FFT is performed.
///
/// # Arguments
///
/// * `a` — Magnitudes or real components.
/// * `b` — Phases in radians or imaginary components.
/// * `polar` — Interpret the inputs as magnitude and phase in radians when true, real and
///   imaginary parts otherwise.
/// * `dst` — Separate storage of the matching logical size.
///
/// ```
/// use chunkprocessing::fft;
/// let mut samples = [[0.; 2]; 2];
/// fft::compose_into(&[3., 1.], &[4., -2.], false, &mut samples).unwrap();
/// assert_eq!(samples, [[3., 4.], [1., -2.]]);
/// ```
pub fn compose_into(a: &[f64], b: &[f64], polar: bool, dst: &mut [Complex]) -> Result<()> {
    if a.len() != dst.len() || b.len() != dst.len() {
        return Err(ImageError::Buffer);
    }
    for ((&x, &y), d) in a.iter().zip(b).zip(dst) {
        let pair = if polar { cis(y).map(|v| v * x) } else { [x, y] };
        *d = pair.map(|v| v as f32);
    }
    Ok(())
}
/// Extract the requested scalar component of each complex sample.
///
/// # Arguments
///
/// * `src` — Borrowed samples in contiguous row-major order.
/// * `component` — Scalar quantity to extract from each complex sample.
/// * `dst` — Separate storage of the matching logical size.
pub fn component_into(src: &[Complex], component: Component, dst: &mut [f32]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(ImageError::Buffer);
    }
    for (&[x, y], d) in src.iter().zip(dst) {
        *d = match component {
            Component::Real => x,
            Component::Imaginary => y,
            Component::Magnitude => x.hypot(y),
            // CPU numerics: atan2f(-0,-1) on the M1 gave one ulp below
            // the nearest f32 magnitude of pi. Make both lips explicit.
            Component::Phase if y == 0. && x.is_sign_negative() => std::f32::consts::PI.copysign(y),
            Component::Phase => y.atan2(x),
        }
    }
    Ok(())
}
/// Negate each imaginary component and preserve the real part.
///
/// # Arguments
///
/// * `src` — Borrowed samples in contiguous row-major order.
/// * `dst` — Separate storage of the matching logical size.
pub fn conjugate_into(src: &[Complex], dst: &mut [Complex]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(ImageError::Buffer);
    }
    for (&[x, y], d) in src.iter().zip(dst) {
        *d = [x, -y]
    }
    Ok(())
}
