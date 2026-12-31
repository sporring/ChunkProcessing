use super::{integer64, Interpolation};
use crate::{region::Result, ImageError, Scalar, Shape, View, ViewMut};

/// Output-to-input coordinate rule in array order.
/// Convert a Cartesian [crate::Affine2] or [crate::Affine3] with `Mapping::from(map)`.
/// This reverses the coordinate order and preserves Z for a planar map.
/// For YX images, choose zoom, a map from [crate::Affine2] or
/// `Mapping::Points(None, y, x)`. Explicit Z coordinates, Z translation
/// and mixing Z with XY are invalid for these images.
/// Invert a forward object transform first to sample its image.
#[derive(Clone, Copy)]
pub enum Mapping<'a> {
    /// Scale the axes independently between shapes.
    Zoom {
        /// Align pixel extents when true or endpoint centers when false.
        grid: bool,
    },
    /// Rows [Z, Y, X, offset].
    Affine([[f64; 4]; 3]),
    /// An absent leading axis denotes a YX image.
    Points(Option<&'a [f64]>, &'a [f64], &'a [f64]),
}

impl Mapping<'_> {
    pub(super) fn check_axes<const D: usize>(self) -> Result<()> {
        if D == 2 {
            match self {
                Self::Points(Some(_), ..) => return Err(ImageError::Axis),
                Self::Affine([[_, zy, zx, t], [yz, ..], [xz, ..]])
                    if [zy, zx, t, yz, xz].iter().any(|&v| v != 0.) =>
                {
                    return Err(ImageError::Axis)
                }
                _ => {}
            }
        }
        Ok(())
    }
}

impl From<crate::Affine3> for Mapping<'_> {
    fn from(map: crate::Affine3) -> Self {
        let [x, y, z] = map.into_rows();
        Self::Affine([z, y, x].map(|[a, b, c, t]| [c, b, a, t]))
    }
}

impl From<crate::Affine2> for Mapping<'_> {
    fn from(map: crate::Affine2) -> Self {
        let [[a, b, x], [c, d, y]] = map.into_rows();
        Self::Affine([[1., 0., 0., 0.], [0., d, c, y], [0., b, a, x]])
    }
}

/// Rule for sampling beyond the original array.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Exterior {
    /// Return the fill value when a coordinate is outside the closed center domain.
    Constant,
    /// Clamp each coordinate to the nearest valid index.
    Nearest,
    /// Use the fill value for each exterior tap separately.
    GridConstant,
}

/// Spatial interpolation and constant-fill settings.
#[derive(Clone, Copy)]
pub struct Options {
    /// Nearest or linear interpolation of source samples.
    pub interpolation: Interpolation,
    /// Physical boundary rule.
    pub exterior: Exterior,
    /// Finite exterior sample for constant modes.
    pub fill: f64,
}

pub(super) fn dense_strides<const D: usize>(shape: Shape<D>, len: usize) -> Result<[usize; D]> {
    if shape.elements()? != len {
        return Err(ImageError::Buffer);
    }
    let mut strides = [1; D];
    for i in (1..D).rev() {
        strides[i - 1] = strides[i] * shape.extents()[i] as usize;
    }
    Ok(strides)
}

pub(super) fn check_strides<const D: usize>(
    shape: Shape<D>,
    len: usize,
    strides: [usize; D],
) -> Result<()> {
    shape.elements()?;
    let mut span = 1usize;
    for (n, stride) in shape.extents().into_iter().zip(strides) {
        if stride == 0 {
            return Err(ImageError::Layout);
        }
        span = (n as usize - 1)
            .checked_mul(stride)
            .and_then(|v| span.checked_add(v))
            .ok_or(ImageError::Overflow)?;
    }
    if span > len {
        return Err(ImageError::Buffer);
    }
    Ok(())
}

fn sample<T: Scalar, const DENSE: bool>(
    src: &[T],
    dims: [usize; 3],
    strides: [usize; 3],
    mut p: [f64; 3],
    options: Options,
) -> T {
    let fill = options.fill;
    for (a, v) in p.iter_mut().enumerate() {
        let end = (dims[a] - 1) as f64;
        match options.exterior {
            Exterior::Nearest if options.interpolation == Interpolation::Nearest => {
                *v = v.clamp(0., end)
            }

            Exterior::Constant if *v < 0. || *v > end => return T::interpolated(fill),
            Exterior::GridConstant if *v <= -1. || *v >= end + 1. => return T::interpolated(fill),
            _ => {}
        }
    }
    // CPU tuning: retain the dense offset expression for the common path.
    let index = |[z, y, x]: [usize; 3]| {
        if DENSE {
            (z * dims[1] + y) * dims[2] + x
        } else {
            z * strides[0] + y * strides[1] + x * strides[2]
        }
    };
    if options.interpolation == Interpolation::Nearest {
        let q = p.map(|v| (v + 0.5).floor() as isize as usize);
        if (0..3).any(|a| q[a] >= dims[a]) {
            return T::interpolated(fill);
        }
        return src[index(q)].selected();
    }
    let base = p.map(f64::floor);
    let mut weights = [[0.; 2]; 3];
    for a in 0..3 {
        let low = 1. - (p[a] - base[a]);
        weights[a] = [low, 1. - low];
    }
    // CPU numerics: bound the integer base only after computing the original
    // weights. Also keep a finite but huge coordinate from overflowing i+1.
    let start: [isize; 3] = std::array::from_fn(|a| base[a].clamp(-1., dims[a] as f64) as isize);
    let tap = |a: usize, d: usize| {
        let i = start[a] + d as isize;
        if options.exterior == Exterior::Nearest {
            i.clamp(0, dims[a] as isize - 1) as usize
        } else {
            i as usize
        }
    };
    // CPU numerics: tap product in ZYX order, separate multiply/add at half ties.
    let mut sum = 0.;
    for dz in 0..=usize::from(weights[0][1] != 0.) {
        let z = tap(0, dz);
        for dy in 0..=usize::from(weights[1][1] != 0.) {
            let y = tap(1, dy);
            for dx in 0..=usize::from(weights[2][1] != 0.) {
                let x = tap(2, dx);
                let v = if z < dims[0] && y < dims[1] && x < dims[2] {
                    src[index([z, y, x])].into()
                } else {
                    fill
                };
                sum += v * weights[0][dz] * weights[1][dy] * weights[2][dx];
            }
        }
    }
    T::interpolated(sum)
}

/// Sample types supported by [resample_into] and [resample_strided_into].
/// Int64 and UInt64 support only [Mapping::Points], zero fill and constant
/// or nearest exterior. Linear ties round away from zero.
pub trait SamplingPixel: kernel::Resample {}
impl<T: kernel::Resample> SamplingPixel for T {}

// CPU tuning: select the traversal once. Keep the wide integer point loop
// independent so that the compiler can specialize it for YX and ZYX.
mod kernel {
    use super::*;
    pub trait Resample: Copy {
        fn resample<const DENSE: bool>(
            shape: Shape<3>,
            src: &[Self],
            strides: [usize; 3],
            output: Shape<3>,
            mapping: Mapping<'_>,
            options: Options,
            dst: &mut [Self],
        ) -> Result<()>;
    }

    impl<T: Scalar> Resample for T {
        fn resample<const DENSE: bool>(
            shape: Shape<3>,
            src: &[Self],
            strides: [usize; 3],
            output: Shape<3>,
            mapping: Mapping<'_>,
            options: Options,
            dst: &mut [Self],
        ) -> Result<()> {
            if !DENSE {
                check_strides(shape, src.len(), strides)?;
            }
            if output.elements()? != dst.len() {
                return Err(ImageError::Buffer);
            }
            if !options.fill.is_finite() {
                return Err(ImageError::Kernel);
            }
            let dims = shape.extents().map(|n| n as usize);
            let target = output.extents().map(|n| n as usize);
            validate(mapping, dims, target, dst.len())?;

            map_into(dims, target, dst, mapping, |p| {
                sample::<T, DENSE>(src, dims, strides, p, options)
            });
            Ok(())
        }
    }

    macro_rules! wide {
        ($t:ty) => {
            impl Resample for $t {
                fn resample<const DENSE: bool>(
                    shape: Shape<3>,
                    src: &[Self],
                    strides: [usize; 3],
                    output: Shape<3>,
                    mapping: Mapping<'_>,
                    options: Options,
                    dst: &mut [Self],
                ) -> Result<()> {
                    integer64::points(shape, src, strides, output, mapping, options, dst)
                }
            }
        };
    }
    wide!(i64);
    wide!(u64);
}

/// Interpolate the source image at the positions specified by the mapping.
/// Write directly to the destination without allocating a coordinate grid.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `mapping` — Output-to-input coordinate rule in array order.
/// * `options` — Interpolation method, exterior rule and constant fill value.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn resample_into<T: SamplingPixel, const D: usize>(
    src: View<T, D>,
    mapping: Mapping<'_>,
    options: Options,
    dst: ViewMut<T, D>,
) -> Result<()> {
    mapping.check_axes::<D>()?;
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    let shape = src.shape();
    let src = src.into_packed()?;
    let output = dst.shape();
    let dst = dst.into_packed()?;
    T::resample::<true>(
        shape,
        src,
        dense_strides(shape, src.len())?,
        output,
        mapping,
        options,
        dst,
    )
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
/// * `options` — Interpolation method, exterior rule and constant fill value.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn resample_strided_into<T: SamplingPixel, const D: usize>(
    src: &[T],
    shape: Shape<D>,
    strides: [usize; D],
    mapping: Mapping<'_>,
    options: Options,
    dst: ViewMut<T, D>,
) -> Result<()> {
    mapping.check_axes::<D>()?;
    let shape = shape.spatial()?;
    let strides = crate::region::spatial(strides, 1)?;
    let dst = dst.spatial()?;
    let output = dst.shape();
    let dst = dst.into_packed()?;
    T::resample::<false>(shape, src, strides, output, mapping, options, dst)
}

pub(super) fn validate(
    mapping: Mapping<'_>,
    dims: [usize; 3],
    target: [usize; 3],
    len: usize,
) -> Result<()> {
    match mapping {
        Mapping::Points(z, y, x) => {
            if (z.is_none() && dims[0] != 1)
                || [z, Some(y), Some(x)]
                    .into_iter()
                    .flatten()
                    .any(|a| a.len() != len || a.iter().any(|v| !v.is_finite()))
            {
                return Err(ImageError::Buffer);
            }
        }
        Mapping::Affine(matrix) => {
            for [z, y, x, b] in matrix {
                let bound = b.abs()
                    + z.abs() * (target[0] - 1) as f64
                    + y.abs() * (target[1] - 1) as f64
                    + x.abs() * (target[2] - 1) as f64;
                if !bound.is_finite() {
                    return Err(ImageError::Bounds);
                }
            }
        }
        Mapping::Zoom { .. } => {}
    }
    Ok(())
}

pub(super) fn map_into<T: Scalar>(
    dims: [usize; 3],
    target: [usize; 3],
    dst: &mut [T],
    mapping: Mapping<'_>,
    evaluate: impl Fn([f64; 3]) -> T,
) {
    fn run<T: Scalar>(
        evaluate: impl Fn([f64; 3]) -> T,
        target: [usize; 3],
        dst: &mut [T],
        point: impl Fn([f64; 3]) -> [f64; 3],
    ) {
        for (z, plane) in dst.chunks_exact_mut(target[1] * target[2]).enumerate() {
            for (y, row) in plane.chunks_exact_mut(target[2]).enumerate() {
                for (x, v) in row.iter_mut().enumerate() {
                    *v = evaluate(point([z as f64, y as f64, x as f64]));
                }
            }
        }
    }
    match mapping {
        Mapping::Points(z, y, x) => {
            for (i, v) in dst.iter_mut().enumerate() {
                *v = evaluate([z.map_or(0., |a| a[i]), y[i], x[i]]);
            }
        }
        Mapping::Zoom { grid } => {
            let scale: [f64; 3] = std::array::from_fn(|a| {
                if grid {
                    dims[a] as f64 / target[a] as f64
                } else if target[a] == 1 {
                    0.
                } else {
                    (dims[a] - 1) as f64 / (target[a] - 1) as f64
                }
            });
            run(evaluate, target, dst, |p| {
                std::array::from_fn(|a| {
                    if grid {
                        (p[a] + 0.5) * scale[a] - 0.5
                    } else {
                        p[a] * scale[a]
                    }
                })
            });
        }
        Mapping::Affine(matrix) => {
            run(evaluate, target, dst, |p| {
                matrix.map(|[z, y, x, b]| x.mul_add(p[2], y.mul_add(p[1], z.mul_add(p[0], b))))
            });
        }
    }
}

/// Floating samples with a native-width bounds scan.
pub trait FloatSample: Scalar {
    #[doc(hidden)]
    fn bounds(values: &[Self]) -> Result<(f64, f64, bool, bool)>;
}

/// Return finite minimum and maximum, nonfinite flag and negative-zero flag.
/// Reject empty input. Both extrema are NaN if all samples are nonfinite.
///
/// # Arguments
///
/// * `values` — Nonempty slice of floating samples to scan.
pub fn float_bounds<T: FloatSample>(values: &[T]) -> Result<(f64, f64, bool, bool)> {
    T::bounds(values)
}

// CPU tuning: independent lanes let the compiler vectorize the finite
// extrema and both flags without converting every Float32 sample to Float64.
macro_rules! float_bounds {
    ($t:ty,$u:ty) => {
        impl FloatSample for $t {
            fn bounds(values: &[Self]) -> Result<(f64, f64, bool, bool)> {
                if values.is_empty() {
                    return Err(ImageError::Buffer);
                }
                const LANES: usize = 16;
                let mut low = [<$t>::INFINITY; LANES];
                let mut high = [<$t>::NEG_INFINITY; LANES];
                let mut bad = [0 as $u; LANES];
                let mut neg = [0 as $u; LANES];
                let (blocks, tail) = values.as_chunks::<LANES>();
                for block in blocks {
                    for i in 0..LANES {
                        let x = block[i];
                        neg[i] |= (x.to_bits() == (-0. as $t).to_bits()) as $u;
                        bad[i] |= (!x.is_finite()) as $u;
                        low[i] = low[i].min(if x.is_finite() { x } else { <$t>::INFINITY });
                        high[i] = high[i].max(if x.is_finite() { x } else { <$t>::NEG_INFINITY });
                    }
                }
                let mut lo = low.into_iter().reduce(<$t>::min).unwrap();
                let mut hi = high.into_iter().reduce(<$t>::max).unwrap();
                let mut bad = bad.into_iter().any(|v| v != 0);
                let mut neg = neg.into_iter().any(|v| v != 0);
                for &x in tail {
                    neg |= x.to_bits() == (-0. as $t).to_bits();
                    if x.is_finite() {
                        lo = lo.min(x);
                        hi = hi.max(x);
                    } else {
                        bad = true;
                    }
                }
                if lo > hi {
                    return Ok((f64::NAN, f64::NAN, bad, neg));
                }
                Ok((lo.into(), hi.into(), bad, neg))
            }
        }
    };
}
float_bounds!(f32, u32);
float_bounds!(f64, u64);
