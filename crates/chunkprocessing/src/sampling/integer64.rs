use super::{validate, Exterior, Interpolation, Mapping, Options};
use crate::{region::Result, wide::Words, ImageError, Integer64, Shape};

/// Evaluate nearest or linear points on i64 or u64 images. Accepts constant
/// zero or nearest exterior. Linear results round once, half away from zero.
/// Coordinates are finite Float64 values in array order. No image scratch.
pub fn sample_integer64_into<T: Integer64>(
    shape: Shape<3>,
    src: &[T],
    output: Shape<3>,
    points: Mapping<'_>,
    options: Options,
    dst: &mut [T],
) -> Result<()> {
    sample_integer64_strided_into(
        shape,
        src,
        super::dense_strides(shape, src.len())?,
        output,
        points,
        options,
        dst,
    )
}

/// Sample borrowed positive-stride source storage. Strides count ZYX elements.
pub fn sample_integer64_strided_into<T: Integer64>(
    shape: Shape<3>,
    src: &[T],
    strides: [usize; 3],
    output: Shape<3>,
    points: Mapping<'_>,
    options: Options,
    dst: &mut [T],
) -> Result<()> {
    super::check_strides(shape, src.len(), strides)?;
    let Mapping::Points(z, y, x) = points else {
        return Err(ImageError::Kernel);
    };
    if options.fill != 0. || options.exterior == Exterior::GridConstant {
        return Err(ImageError::Kernel);
    }
    if output.elements()? != dst.len() {
        return Err(ImageError::Buffer);
    }
    let dims = shape.extents().map(|n| n as usize);
    validate(
        points,
        dims,
        output.extents().map(|n| n as usize),
        dst.len(),
        options.exterior,
    )?;
    for (i, d) in dst.iter_mut().enumerate() {
        *d = point(
            src,
            dims,
            strides,
            [z.map_or(0., |a| a[i]), y[i], x[i]],
            options,
        );
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Axis {
    stride: usize,
    numerator: u64,
    shift: usize,
}

fn point<T: Integer64>(
    src: &[T],
    dims: [usize; 3],
    strides: [usize; 3],
    p: [f64; 3],
    options: Options,
) -> T {
    let mut origin = 0;
    let mut axes = [Axis::default(); 3];
    let mut count = 0;
    let mut fractions = [0.; 3];
    for a in 0..3 {
        let v = p[a];
        let last = dims[a] - 1;
        // Test the integer part before converting a large extent to Float64.
        let i = v as usize;
        let f = v - i as f64;
        if v < 0. || i > last || (i == last && f > 0.) {
            if options.exterior == Exterior::Constant {
                return T::try_from(0).ok().unwrap();
            }
            if v > 0. {
                origin += last * strides[a];
            }
            continue;
        }
        origin += i * strides[a];
        if f == 0. {
            continue;
        }
        if options.interpolation == Interpolation::Nearest {
            if f >= 0.5 {
                origin += strides[a];
            }
            continue;
        }
        axes[count].stride = strides[a];
        fractions[count] = f;
        count += 1;
    }
    if count == 0 {
        return src[origin];
    }
    let src = &src[origin..];
    if count >= 2 {
        if let Some(result) = nearby(src, &axes[..count], fractions) {
            return result;
        }
    }
    let mut bits = 0;
    for (a, &f) in axes[..count].iter_mut().zip(&fractions) {
        // CPU numerics: decode f = m / 2^s exactly, including subnormals.
        let raw = f.to_bits();
        let exp = (raw >> 52) as usize;
        let m = (raw & ((1 << 52) - 1)) | (u64::from(exp != 0) << 52);
        let zeros = m.trailing_zeros() as usize;
        a.shift = 1075 - exp.max(1) - zeros;
        a.numerator = m >> zeros;
        bits += a.shift;
    }
    // Each convex combination needs at most 64 + sum(s) bits.
    let axes = &axes[..count];
    let value = match bits {
        0..=64 => blend::<2, T>(src, axes, bits),
        65..=192 => blend::<4, T>(src, axes, bits),
        _ => blend::<52, T>(src, axes, bits),
    };
    // A convex combination rounded to an integer stays in the pixel domain.
    T::try_from(value).ok().unwrap()
}

// CPU tuning: most neighboring intensities have a small range, even
// when their common offset would lose precision in Float64. Only convert
// exact differences. Resolve ambiguous half ties in the dyadic path.
fn nearby<T: Integer64>(src: &[T], axes: &[Axis], f: [f64; 3]) -> Option<T> {
    let base: i128 = src[0].into();
    let delta = |i: usize| {
        let v = src[i].into() - base;
        if v.abs() > (1 << 32) {
            return None;
        }
        Some(v as i64 as f64)
    };
    let lerp = |a: f64, b: f64, w: f64| a + (b - a) * w;
    let (a, b) = (axes[0].stride, axes[1].stride);
    let slice = |k| {
        let left = lerp(delta(k)?, delta(k + b)?, f[1]);
        let right = lerp(delta(k + a)?, delta(k + a + b)?, f[1]);
        Some(lerp(left, right, f[0]))
    };
    let mut value = slice(0)?;
    if axes.len() == 3 {
        value = lerp(value, slice(axes[2].stride)?, f[2]);
    }
    // CPU numerics: all intermediate magnitudes are < 2^34. Each of
    // three operations per axis adds <= 2^-19 absolute error. Interpolation
    // is convex, so after three axes the error is < 2^-15. Round the
    // delta only when the entire interval lies in one rounding cell.
    let nearest = value.round();
    if (value - nearest).abs() < 0.5 - 1. / 32768. {
        T::try_from(base + i128::from(nearest as i64)).ok()
    } else {
        None
    }
}

// Keep the large subnormal-coordinate fallback in its own stack frame.
#[inline(never)]
fn blend<const N: usize, T: Integer64>(src: &[T], axes: &[Axis], bits: usize) -> i128 {
    let low: i128 = T::LEAST.into();
    let mut taps = [Words([0; N]); 8];
    taps[0].0[0] = (src[0].into() - low) as u64;
    let mut offsets = [0; 8];
    let mut n = 1;
    for axis in axes {
        for j in 0..n {
            offsets[n + j] = offsets[j] + axis.stride;
            taps[n + j].0[0] = (src[offsets[n + j]].into() - low) as u64;
        }
        n *= 2;
    }
    // Collapse the last axis first. Each pair shares its denominator.
    for a in axes.iter().rev() {
        n /= 2;
        for i in 0..n {
            let (left, right) = (taps[i], taps[i + n]);
            taps[i] = left
                .shift(a.shift)
                .sub(left.mul(a.numerator))
                .add(right.mul(a.numerator));
        }
    }
    let words = taps[0].0;
    let (i, r) = (bits / 64, bits % 64);
    let mut whole = words[i] >> r;
    if r != 0 {
        whole |= words[i + 1] << (64 - r);
    }
    let floor = low + i128::from(whole);
    let (i, half) = ((bits - 1) / 64, 1u64 << ((bits - 1) % 64));
    let up = words[i] & half != 0
        && (floor >= 0 || words[i] & (half - 1) != 0 || words[..i].iter().any(|&v| v != 0));
    floor + i128::from(up)
}
