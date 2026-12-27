//! Dense whole-array numerical variants for the Python adapter.
//! Gaussian and Sobel calls take matching contiguous zero-origin ZYX views.
//! Use depth one for YX and pass spatial rank two to the Sobel functions.
use crate::{filters::MedianSample, region::Result, ImageError, Scalar, Shape, View, ViewMut};

mod integer_derivative;
pub use integer_derivative::{
    gaussian_derivative_workspace_bytes, gaussian_integer_derivative_into,
};
mod exceptional;
pub use exceptional::{gaussian_propagate_into, Propagate};
mod extended;
pub use extended::{gaussian_derivative_into, Derivative};
mod smoothing;
pub use smoothing::{
    gaussian_into, gaussian_lines_into, gaussian_partial_into, sobel_magnitude_into,
    sobel_saturating_into, sobel_wide_into, SobelSample, WideSobel,
};

/// How to read samples outside the physical array.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Reflect and repeat the edge sample.
    Reflect,
    /// Reflect about the edge sample without repeating it.
    Mirror,
    /// Clamp each coordinate to the nearest valid index.
    Nearest,
    /// Repeat periodically along this axis.
    Wrap,
    /// Supply the configured constant for exterior samples.
    Constant,
}

impl Mode {
    #[inline]
    fn shift(self, p: usize, delta: i64, len: usize) -> Option<usize> {
        if let Some(q) = isize::try_from(delta)
            .ok()
            .and_then(|d| p.checked_add_signed(d))
            .filter(|&q| q < len)
        {
            return Some(q);
        }
        let q = p as i128 + delta as i128;
        let n = len as i128;
        Some(match self {
            Self::Constant => return None,
            Self::Nearest => q.clamp(0, n - 1),
            Self::Wrap => q.rem_euclid(n),
            Self::Mirror if len == 1 => 0,
            Self::Reflect | Self::Mirror => {
                let period = 2 * (n - i128::from(self == Self::Mirror));
                let i = q.rem_euclid(period);
                i.min(period - i - i128::from(self == Self::Reflect))
            }
        } as usize)
    }
}

fn elements(shape: [usize; 3]) -> Result<usize> {
    if shape.contains(&0) {
        return Err(ImageError::Extent);
    }
    shape
        .into_iter()
        .try_fold(1usize, |n, v| n.checked_mul(v).ok_or(ImageError::Overflow))
}

/// Rank or morphological operation on a dense array.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    /// Select the middle vote, using the upper middle for even counts.
    Median,
    /// Select the least sample in the footprint.
    Minimum,
    /// Select the greatest sample in the footprint.
    Maximum,
    /// Take the maximum using reflected footprint offsets.
    Dilation,
    /// Erode then dilate.
    Opening,
    /// Dilate then erode.
    Closing,
    /// Subtract the opening from the input.
    WhiteTophat,
    /// Subtract the input from the closing.
    BlackTophat,
}

/// Scalar ordering, differences and height conversion for grayscale morphology.
pub trait GreySample: Scalar + MedianSample {
    /// Subtract under this type's morphology arithmetic.
    fn difference(self, other: Self) -> Self;
    /// Whether the type supports top-hat differences.
    const TOPHAT: bool = true;
    /// Check whether a structural height is supported.
    fn valid_height(value: f64) -> bool {
        value.is_finite()
    }
    /// Convert the result of a non-flat pass to the sample type.
    fn structured_store(value: f64) -> Self {
        Self::truncate(value)
    }

    /// Checked border conversion. Integer and mask constants must be exact.
    fn constant(value: f64) -> Option<Self> {
        let v = Self::truncate(value);
        (value.is_finite() && v.into() == value).then_some(v)
    }
}

macro_rules! samples {
    ($($t:ty),*) => {$(
        impl GreySample for $t {
            fn valid_height(value:f64)->bool{value.fract()==0. && value.abs()<=4294967296.}
            fn structured_store(value:f64)->Self {value as i64 as Self}
            fn difference(self, other:Self) -> Self { self.wrapping_sub(other) }
        }
    )*};
}
samples!(u8, i8, u16, i16, u32, i32);
impl GreySample for f32 {
    fn constant(value: f64) -> Option<Self> {
        let v = value as f32;
        v.is_finite().then_some(v)
    }
    fn difference(self, b: Self) -> Self {
        self - b
    }
}
impl GreySample for f64 {
    fn difference(self, b: Self) -> Self {
        self - b
    }
}

/// A borrowed list of active footprint offsets and a border policy.
pub struct Neighborhood<'a, T> {
    /// Active displacements from the anchor in ZYX order.
    pub offsets: &'a [[i32; 3]],
    /// Border rule at the physical domain.
    pub mode: Mode,
    /// Exterior sample used by constant mode.
    pub cval: T,
}

use Operation::*;

// A footprint is independent of the operation. Both representations
// expose the same shortcuts and route through their own numerical kernel.
macro_rules! footprint_methods {
    ($generic:tt $($name:ident => $op:ident),+ $(,)?) => {$(
    footprint_methods!(@one $generic $name => $op);
    )+};
    (@one [$($generic:tt)*] $name:ident => $op:ident) => {
        #[doc = concat!("Apply [Operation::", stringify!($op), "] to the complete dense image.")]
        #[inline]
        pub fn $name $($generic)* (&self, src: View<T,3>, work: &mut [T], dst: ViewMut<T,3>) -> Result<()> {
            self.apply(src, Operation::$op, work, dst)
        }
    };
}

macro_rules! flat_methods {
    ($($generic:tt)*) => {
        footprint_methods! { [$($generic)*]
            minimum => Minimum, maximum => Maximum, erode => Minimum, dilate => Dilation,
            open => Opening, close => Closing, white_tophat => WhiteTophat, black_tophat => BlackTophat,
        }
    };
}

fn dimensions(shape: Shape<3>) -> Result<[usize; 3]> {
    shape.elements()?;
    Ok(shape.extents().map(|n| n as usize))
}

fn dense_pair<'a, 'b, T, U>(
    src: View<'a, T, 3>,
    dst: &'b mut ViewMut<U, 3>,
) -> Result<(&'a [T], &'b mut [U])> {
    if src.shape() != dst.shape() {
        return Err(ImageError::Layout);
    }
    Ok((
        src.packed(src.region()).ok_or(ImageError::Layout)?,
        dst.packed_mut(dst.region()).ok_or(ImageError::Layout)?,
    ))
}

impl<T: GreySample> Neighborhood<'_, T> {
    flat_methods!();
    footprint_methods!([] median => Median);

    /// Return the number of typed scratch elements for this ZYX shape.
    pub fn workspace_len(&self, op: Operation, shape: Shape<3>) -> Result<usize> {
        let shape = dimensions(shape)?;
        if self.offsets.is_empty() || (!T::TOPHAT && matches!(op, WhiteTophat | BlackTophat)) {
            return Err(ImageError::Kernel);
        }
        Ok(match op {
            Median => self.offsets.len(),
            Minimum | Maximum | Dilation => 0,
            _ => {
                let (slots, rows) = self.cache_layout(shape);
                slots * rows * shape[2]
            }
        })
    }

    fn cache_layout(&self, [d, h, _]: [usize; 3]) -> (usize, usize) {
        let (lo, hi) = self
            .offsets
            .iter()
            .fold((i32::MAX, i32::MIN), |(lo, hi), p| {
                (lo.min(p[0]), hi.max(p[0]))
            });
        let span = usize::try_from(hi as i64 - lo as i64 + 1).unwrap_or(usize::MAX);
        let planes = span.min(self.offsets.len());
        if planes < d {
            (planes, h)
        } else {
            // Avoid turning a rolling intermediate into a full second image.
            (self.offsets.len().min((d * h - 1).max(1)), 1)
        }
    }

    /// Apply the prepared neighborhood into a separate dense destination with caller scratch.
    pub fn apply(
        &self,
        src: View<T, 3>,
        op: Operation,
        work: &mut [T],
        mut dst: ViewMut<T, 3>,
    ) -> Result<()> {
        let domain = src.shape();
        let (src, dst) = dense_pair(src, &mut dst)?;
        let work = work
            .get_mut(..self.workspace_len(op, domain)?)
            .ok_or(ImageError::Workspace)?;
        let shape = dimensions(domain)?;
        let [depth, h, w] = shape;
        let area = h * w;
        if op == Median {
            return self.select_median(shape, src, dst, work);
        }
        if work.is_empty() {
            for (z, out) in dst.chunks_exact_mut(area).enumerate() {
                self.extrema(shape, src, [z, 0], out, op != Minimum, op == Dilation);
            }
            return Ok(());
        }
        let (slots, rows) = self.cache_layout(shape);
        let block = rows * w;
        // Every logical row index is below the checked row count.
        let mut keys = crate::filled(slots, usize::MAX)?;
        let opening = matches!(op, Opening | WhiteTophat);
        let sign = if opening { -1 } else { 1 };
        for (i, out) in dst.chunks_exact_mut(block).enumerate() {
            let z = i * rows / h;
            let y = i * rows % h;
            // Resolve the second pass at its own physical edge. Consume a block
            // immediately so slot collisions on wrap or sparse supports are safe.
            out.fill(if opening { T::LOW } else { T::HIGH });
            for &[dz, dy, dx] in self.offsets {
                let (sy, shift) = if rows == h {
                    (Some(0), sign * dy as i64)
                } else {
                    (self.mode.shift(y, sign * dy as i64, h), 0)
                };
                let sz = self.mode.shift(z, sign * dz as i64, depth);
                let plane = sz.zip(sy).map(|(pz, py)| {
                    let key = py * depth + pz;
                    let slot = key % slots;
                    let buf = &mut work[slot * block..(slot + 1) * block];
                    if keys[slot] != key {
                        self.extrema(shape, src, [pz, py], buf, !opening, !opening);
                        keys[slot] = key;
                    }
                    &*buf
                });
                combine(
                    (self.mode, self.cval),
                    plane,
                    out,
                    w,
                    shift,
                    sign * dx as i64,
                    opening,
                );
            }
            if matches!(op, WhiteTophat | BlackTophat) {
                for (v, &s) in out.iter_mut().zip(&src[i * block..]) {
                    *v = if opening {
                        s.difference(*v)
                    } else {
                        v.difference(s)
                    };
                }
            }
        }
        Ok(())
    }

    fn extrema(
        &self,
        shape: [usize; 3],
        src: &[T],
        [z, y]: [usize; 2],
        out: &mut [T],
        max: bool,
        reverse: bool,
    ) {
        let [d, h, w] = shape;
        let sign = if reverse { -1 } else { 1 };
        out.fill(if max { T::LOW } else { T::HIGH });
        for &[dz, dy, dx] in self.offsets {
            let plane = self
                .mode
                .shift(z, sign * dz as i64, d)
                .map(|p| &src[p * h * w..(p + 1) * h * w]);
            combine(
                (self.mode, self.cval),
                plane,
                out,
                w,
                y as i64 + sign * dy as i64,
                sign * dx as i64,
                max,
            );
        }
    }

    /// One direct order statistic per output. Never round input votes.
    pub fn rank<U: RankStorage<T>>(
        &self,
        src: View<T, 3>,
        op: Operation,
        work: &mut [T],
        mut dst: ViewMut<U, 3>,
    ) -> Result<()> {
        if !matches!(op, Median | Minimum | Maximum) {
            return Err(ImageError::Buffer);
        }
        let domain = src.shape();
        let (src, dst) = dense_pair(src, &mut dst)?;
        let work = work
            .get_mut(..self.workspace_len(op, domain)?)
            .ok_or(ImageError::Workspace)?;
        let shape = dimensions(domain)?;
        if op == Median {
            return self.select_median(shape, src, dst, work);
        }
        let [d, h, w] = shape;
        // CPU tuning: reduce a small X block in source precision. Only the
        // final winners cross the type boundary, even for UInt32 to Float32.
        const BLOCK: usize = 128;
        let max = op == Maximum;
        let initial = if max { T::LOW } else { T::HIGH };
        let mut block = [initial; BLOCK];
        for (i, row) in dst.chunks_exact_mut(w).enumerate() {
            for (k, out) in row.chunks_mut(BLOCK).enumerate() {
                let best = &mut block[..out.len()];
                best.fill(initial);
                for &[dz, dy, dx] in self.offsets {
                    let z = self.mode.shift(i / h, dz.into(), d);
                    let y = self.mode.shift(i % h, dy.into(), h);
                    let source = z.zip(y).map(|(z, y)| &src[(z * h + y) * w..][..w]);
                    let merge = |a: T, b: T| {
                        if max {
                            a.max_sample(b)
                        } else {
                            a.min_sample(b)
                        }
                    };
                    let Some(source) = source else {
                        for v in &mut *best {
                            *v = merge(*v, self.cval);
                        }
                        continue;
                    };
                    let x = k * BLOCK;
                    let dx = i64::from(dx);
                    let lo = ((-dx).max(0) as usize).saturating_sub(x).min(best.len());
                    let hi = w
                        .saturating_sub(dx.max(0) as usize)
                        .saturating_sub(x)
                        .min(best.len());
                    let border = |j: usize, v: &mut T| {
                        let value = self
                            .mode
                            .shift(x + j, dx, w)
                            .map_or(self.cval, |q| source[q]);
                        *v = merge(*v, value);
                    };
                    for (j, v) in best[..lo].iter_mut().enumerate() {
                        border(j, v);
                    }
                    if lo < hi {
                        let first = ((x + lo) as i64 + dx) as usize;
                        for (v, &s) in best[lo..hi].iter_mut().zip(&source[first..]) {
                            *v = merge(*v, s);
                        }
                    }
                    for (j, v) in best[hi..].iter_mut().enumerate() {
                        border(hi + j, v);
                    }
                }
                for (v, &winner) in out.iter_mut().zip(best.iter()) {
                    *v = U::finish(winner);
                }
            }
        }
        Ok(())
    }

    fn select_median<U: RankStorage<T>>(
        &self,
        shape: [usize; 3],
        src: &[T],
        dst: &mut [U],
        work: &mut [T],
    ) -> Result<()> {
        let [d, h, w] = shape;
        let mut rows = crate::filled(self.offsets.len(), &[][..])?;
        let mut start = 0;
        let mut end = w;
        for &[_, _, dx] in self.offsets {
            start = start.max((-i64::from(dx)).max(0) as usize);
            end = end.min(w.saturating_sub(dx.max(0) as usize));
        }
        let start = start.min(end);
        for (i, out) in dst.chunks_exact_mut(w).enumerate() {
            // Share only adjacent equal ZY lookups, retaining every vote in
            // input order (including the first NaN for propagation).
            let mut remaining = &mut rows[..];
            for group in self.offsets.chunk_by(|a, b| a[..2] == b[..2]) {
                let [dz, dy, _] = group[0];
                let z = self.mode.shift(i / h, dz.into(), d);
                let y = self.mode.shift(i % h, dy.into(), h);
                let source = z
                    .zip(y)
                    .map_or(&[][..], |(z, y)| &src[(z * h + y) * w..][..w]);
                let (votes, rest) = remaining.split_at_mut(group.len());
                votes.fill(source);
                remaining = rest;
            }
            for x in (0..start).chain(end..w) {
                for ((sample, row), &[_, _, dx]) in work.iter_mut().zip(&rows).zip(self.offsets) {
                    *sample = self
                        .mode
                        .shift(x, dx.into(), w)
                        .and_then(|q| row.get(q))
                        .copied()
                        .unwrap_or(self.cval);
                }
                out[x] = U::finish(T::select_middle(work));
            }
            if start == end {
                continue;
            }
            // CPU tuning: shift each borrowed row once for the entire interior.
            for (row, &[_, _, dx]) in rows.iter_mut().zip(self.offsets) {
                if !row.is_empty() {
                    *row = &row[(start as i64 + i64::from(dx)) as usize..];
                }
            }
            for (x, v) in out[start..end].iter_mut().enumerate() {
                for (sample, row) in work.iter_mut().zip(&rows) {
                    *sample = row.get(x).copied().unwrap_or(self.cval);
                }
                *v = U::finish(T::select_middle(work));
            }
        }
        Ok(())
    }
}

pub(crate) fn combine<T: Scalar>(
    (mode, cval): (Mode, T),
    plane: Option<&[T]>,
    out: &mut [T],
    w: usize,
    dy: i64,
    dx: i64,
    max: bool,
) {
    let merge = |a: T, b: T| {
        if max {
            a.max_sample(b)
        } else {
            a.min_sample(b)
        }
    };
    let start = (-dx).max(0) as usize;
    let end = w.saturating_sub(dx.max(0) as usize);
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        let Some(source) = plane.and_then(|p| {
            mode.shift(y, dy, p.len() / w)
                .map(|q| &p[q * w..(q + 1) * w])
        }) else {
            for v in row {
                *v = merge(*v, cval);
            }
            continue;
        };
        // CPU tuning: contiguous X spans keep the boundary rule outside the interior loop.
        let border = |x: usize, v: &mut T| {
            *v = merge(*v, mode.shift(x, dx, w).map_or(cval, |q| source[q]));
        };
        for (x, v) in row[..start.min(w)].iter_mut().enumerate() {
            border(x, v);
        }
        if start < end {
            let first = (start as i64 + dx) as usize;
            for (v, &s) in row[start..end].iter_mut().zip(&source[first..]) {
                *v = merge(*v, s);
            }
        }
        for (i, v) in row[end..].iter_mut().enumerate() {
            border(end + i, v);
        }
    }
}

mod ball;
pub use crate::Ball;
mod rectangle;
use crate::RankStorage;
pub use rectangle::Rectangle;
mod analysis;
pub use analysis::{Analysis, AnalysisSample, Kind, Method};
