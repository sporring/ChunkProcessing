//! Independent radix-2/Bluestein oracle shared by tests and benchmark drivers.
//! Preserve the reference arithmetic and array layout independently of RustFFT.
#![allow(dead_code)]
use chunkprocessing::{ImageError, Shape};
use std::f64::consts::TAU;
type Result<T> = std::result::Result<T, ImageError>;
type Sample = [f32; 2];

fn filled<T: Clone>(n: usize, value: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| ImageError::Workspace)?;
    v.resize(n, value);
    Ok(v)
}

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
    fn strided(&self, src: &mut [Sample], stride: usize, inverse: bool, work: &mut [Pair]) {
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
    /// * `shape` — Spatial depth, height and width before any spectrum packing.
    /// * `batch_depth` — Positive number of planes per independent transform. Use the full
    ///   depth for one XYZ transform. The last batch can be shorter.
    pub fn new(shape: Shape<3>, batch_depth: usize) -> Result<Self> {
        let n = shape.elements()?;
        let [d, h, w] = shape.extents().map(|v| v as usize);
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
    fn yz(&mut self, src: &mut [Sample], width: usize, inverse: bool) {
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
    pub fn transform_in_place(&mut self, data: &mut [Sample], inverse: bool) -> Result<()> {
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
    pub fn forward_into(&mut self, src: &[f32], dst: &mut [Sample]) -> Result<()> {
        self.forward(src, dst, self.x.n)
    }
    /// Write the Hermitian half spectrum with X length floor(width/2) + 1.
    ///
    /// # Arguments
    ///
    /// * `src` — Borrowed samples in contiguous row-major order.
    /// * `dst` — Complex bins in ZYX order with X length floor(W/2) + 1.
    pub fn forward_real_into(&mut self, src: &[f32], dst: &mut [Sample]) -> Result<()> {
        self.forward(src, dst, self.x.n / 2 + 1)
    }
    fn forward(&mut self, src: &[f32], dst: &mut [Sample], width: usize) -> Result<()> {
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
    pub fn inverse_into(&mut self, src: &mut [Sample], dst: &mut [f32]) -> Result<()> {
        self.inverse(src, dst, self.x.n)
    }
    /// Invert a Hermitian half spectrum into a real volume using mutable input storage.
    ///
    /// # Arguments
    ///
    /// * `src` — Mutable spectrum in unshifted frequency order.
    /// * `dst` — Spatial samples at the original width, including odd widths.
    pub fn inverse_real_into(&mut self, src: &mut [Sample], dst: &mut [f32]) -> Result<()> {
        self.inverse(src, dst, self.x.n / 2 + 1)
    }
    fn inverse(&mut self, src: &mut [Sample], dst: &mut [f32], width: usize) -> Result<()> {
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
