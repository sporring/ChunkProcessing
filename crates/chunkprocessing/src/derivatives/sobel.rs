//! Zero-exterior and reflected Sobel magnitude.
use super::Spatial;
use crate::{region::Result, view::matching, ImageError, Scalar, Shape, View, ViewMut, Window};

/// Measure edge strength using the magnitude of the 2D or 3D Sobel gradient. Smooth each
/// transverse axis with normalized weights and treat samples outside the volume as zero.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn sobel_into<const D: usize>(src: View<f32, D>, dst: ViewMut<f32, D>) -> Result<()>
where
    Shape<D>: Spatial<D>,
{
    sobel_windowed_into(matching(src, &dst)?, dst)
}

/// Measure Sobel edge strength in the destination region using neighboring samples from the
/// borrowed window. In 2D smooth the transverse axis with `[1,2,1]/4`. In 3D smooth Z then Y/X for the first two differences, X then Y for the last.
/// Reuse the same 3 by 3 neighborhood of row segments for all three.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `dst` — Output view defining the requested global region.
pub fn sobel_windowed_into<const D: usize>(src: Window<f32, D>, dst: ViewMut<f32, D>) -> Result<()>
where
    Shape<D>: Spatial<D>,
{
    Shape::<D>::sobel(src, dst)
}
pub(super) fn volume(src: Window<f32, 3>, dst: ViewMut<f32, 3>) -> Result<()> {
    src.require(dst.region(), [1; 3])?;
    // CPU tuning: select once, including the clipped rows and owner seams.
    crate::convolution::fma_run(
        true,
        #[inline(always)]
        || volume_rows(src, dst),
    );
    Ok(())
}

#[inline(always)]
fn volume_rows(src: Window<f32, 3>, mut dst: ViewMut<f32, 3>) {
    let [depth, height, width] = src.shape().extents();
    for [z, y, x] in dst.region().rows() {
        let mut out = dst.row_mut([z, y, x]);
        let mut center = x;
        while !out.is_empty() {
            // The common case borrows nine rows. Limit the run to the
            // innermost right halo in the current owner. At a seam resolve
            // the individual neighbors directly, without copying pixels.
            let mut rows = [[&[][..]; 3]; 3];
            let mut run = if center > 0 { out.len() } else { 0 };
            for (zi, layer) in rows.iter_mut().enumerate() {
                let Some(sz) = z.checked_add_signed(zi as i64 - 1).filter(|&v| v < depth) else {
                    continue;
                };
                for (yi, row) in layer.iter_mut().enumerate() {
                    let Some(sy) = y.checked_add_signed(yi as i64 - 1).filter(|&v| v < height)
                    else {
                        continue;
                    };
                    *row = src.span([sz, sy, center.saturating_sub(1)]);
                    run = run.min(row.len().saturating_sub(2));
                }
            }
            if run == 0 {
                // A physical edge usually has all its real X neighbors in
                // the row already borrowed above. Only an internal X seam
                // needs additional owner lookups.
                let left = usize::from(center > 0);
                let support = left + 1 + usize::from(center + 1 < width);
                if rows
                    .iter()
                    .flatten()
                    .all(|r| r.is_empty() || r.len() >= support)
                {
                    out[0] = sobel_at(|i, j, k| {
                        rows[i][j]
                            .get((left + k).wrapping_sub(1))
                            .copied()
                            .unwrap_or(0.)
                    });
                } else {
                    out[0] = sobel_at(|i, j, k| {
                        let Some(sz) = z.checked_add_signed(i as i64 - 1).filter(|&v| v < depth)
                        else {
                            return 0.;
                        };
                        let Some(sy) = y.checked_add_signed(j as i64 - 1).filter(|&v| v < height)
                        else {
                            return 0.;
                        };
                        let Some(sx) = center
                            .checked_add_signed(k as i64 - 1)
                            .filter(|&v| v < width)
                        else {
                            return 0.;
                        };
                        src.span([sz, sy, sx])[0]
                    });
                }
                run = 1;
            } else if rows.iter().flatten().all(|row| row.len() >= run + 2) {
                sobel_row(rows, &mut out[..run]);
            } else {
                for (offset, d) in out[..run].iter_mut().enumerate() {
                    *d = sobel_at(|i, j, k| rows[i][j].get(offset + k).copied().unwrap_or(0.));
                }
            }
            center += run as u64;
            out = &mut out[run..];
        }
    }
}

// CPU tuning: expose all nine bounds to the compiler outside the
// interior loop. Clipped rows and owner seams keep the general path.
#[inline(always)]
fn sobel_row(rows: [[&[f32]; 3]; 3], out: &mut [f32]) {
    let n = out.len() + 2;
    let [[a, b, c], [d, e, f], [g, h, i]] = rows;
    assert!(
        a.len() >= n
            && b.len() >= n
            && c.len() >= n
            && d.len() >= n
            && e.len() >= n
            && f.len() >= n
            && g.len() >= n
            && h.len() >= n
            && i.len() >= n
    );
    for (x, v) in out.iter_mut().enumerate() {
        let row = |r: &[f32]| [r[x], r[x + 1], r[x + 2]];
        *v = sobel_samples([
            [row(a), row(b), row(c)],
            [row(d), row(e), row(f)],
            [row(g), row(h), row(i)],
        ]);
    }
}

// CPU tuning: clipped Y/Z planes also use this helper across full rows.
// Keep their fused steps inside the same guarded context as the interior.
#[cfg_attr(
    all(
        target_arch = "x86_64",
        feature = "cpu-dispatch",
        not(target_feature = "fma")
    ),
    inline(always)
)]
fn sobel_at(get: impl Fn(usize, usize, usize) -> f32) -> f32 {
    use std::array::from_fn;
    sobel_samples(from_fn(|i| from_fn(|j| from_fn(|k| get(i, j, k)))))
}

#[inline(always)]
fn sobel_samples([[a, b, c], [d, e, f], [g, h, i]]: [[[f32; 3]; 3]; 3]) -> f32 {
    // CPU numerics: preserve smoothing pass order and accumulate squares in XYZ order.
    let smooth = |a: f32, b: f32, c: f32| c.mul_add(0.25, b.mul_add(0.5, a * 0.25));
    let x = |[l, m, r]: [f32; 3]| smooth(l, m, r);
    let z = |k: usize| {
        [
            smooth(a[k], d[k], g[k]),
            smooth(b[k], e[k], h[k]),
            smooth(c[k], f[k], i[k]),
        ]
    };
    let [l, m, r] = [z(0), z(1), z(2)];
    let dx = x(r) - x(l);
    let dy = smooth(l[2], m[2], r[2]) - smooth(l[0], m[0], r[0]);
    let dz = smooth(x(g), x(h), x(i)) - smooth(x(a), x(b), x(c));
    dz.mul_add(dz, dy.mul_add(dy, dx * dx)).sqrt()
}

/// A sample type accepted by [`sobel_magnitude_into`].
///
/// Floating-point images keep their precision. For integer images, use
/// [`WideSobel`] when the calculation must preserve signed differences.
/// In generic code, `T: SobelSample` is sufficient. The kernel selects
/// the arithmetic for `T` internally.
#[expect(private_bounds, reason = "Sobel arithmetic is internal to the kernel")]
pub trait SobelSample: Scalar + Arithmetic<Self::Output> {
    /// Storage type for each magnitude. For 8-bit integers, `u16` holds
    /// binary16 bits. For 16- and 32-bit integers, use `f32` and `f64` respectively.
    type Output;
}

trait Arithmetic<O>: Scalar {
    /// Take the directional difference in this arithmetic.
    fn diff(hi: Self, lo: Self) -> Self {
        Self::truncate(hi.into() - lo.into())
    }
    /// Apply the unnormalized three-tap smoothing weights 1, 2, 1.
    fn smooth(a: Self, b: Self, c: Self) -> Self {
        Self::truncate(2. * b.into() + (a.into() + c.into()))
    }
    /// Combine directional responses into a magnitude.
    fn magnitude(a: Self, b: Self, c: Self) -> O;
}

macro_rules! float_sobel {
    ($t:ty) => {
        impl SobelSample for $t {
            type Output = Self;
        }
        impl Arithmetic<Self> for $t {
            fn magnitude(a: Self, b: Self, c: Self) -> Self {
                (a * a + b * b + c * c).sqrt()
            }
        }
    };
}
float_sobel!(f32);
float_sobel!(f64);

// The only binary16 outputs are roots of bytes. Nonzero roots are normal.
// Round the Float32 significand to ten fraction bits, ties to even.
fn half_root(x: f32) -> u16 {
    if x < 0. {
        return 0x7e00;
    }
    if x == 0. {
        return 0;
    }
    let bits = x.sqrt().to_bits();
    ((bits + 0xfff + ((bits >> 13) & 1) - (112 << 23)) >> 13) as u16
}

macro_rules! integer_sobel {
    ($t:ty,$out:ty,$root:expr) => {
        impl SobelSample for $t {
            type Output = $out;
        }
        impl Arithmetic<$out> for $t {
            // CPU tuning: rectangular Sobel sums can stay in the
            // original ring of integers modulo 2^bits throughout.
            fn diff(hi: Self, lo: Self) -> Self {
                hi.wrapping_sub(lo)
            }
            fn smooth(a: Self, b: Self, c: Self) -> Self {
                a.wrapping_add(c).wrapping_add(b.wrapping_add(b))
            }
            fn magnitude(a: Self, b: Self, c: Self) -> $out {
                let v = a
                    .wrapping_mul(a)
                    .wrapping_add(b.wrapping_mul(b))
                    .wrapping_add(c.wrapping_mul(c));
                $root(v as _)
            }
        }
    };
}
integer_sobel!(u8, u16, half_root);
integer_sobel!(i8, u16, half_root);
integer_sobel!(u16, f32, f32::sqrt);
integer_sobel!(i16, f32, f32::sqrt);
integer_sobel!(u32, f64, f64::sqrt);
integer_sobel!(i32, f64, f64::sqrt);

/// Measure edge strength in a plane or volume using unnormalized Sobel weights and reflected
/// boundaries. Integer arithmetic wraps.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `rank` — Number of active spatial dimensions, two or three.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn sobel_magnitude_into<T: SobelSample>(
    src: View<T, 3>,
    rank: usize,
    dst: ViewMut<T::Output, 3>,
) -> Result<()> {
    sobel(src, rank, |v| v, (T::diff, T::smooth, T::magnitude), dst)
}

/// An integer sample type accepted by [`sobel_wide_into`].
///
/// Use `T: WideSobel` for signed or unsigned 8-, 16- and 32-bit inputs.
/// The kernel converts the magnitude to [`SobelSample::Output`], the same
/// destination type used by [`sobel_magnitude_into`].
#[expect(
    private_bounds,
    reason = "magnitude conversion is internal to the kernel"
)]
pub trait WideSobel: SobelSample + Into<i64> + MagnitudeConversion {}

trait MagnitudeConversion: SobelSample {
    fn convert_magnitude(value: f64) -> Self::Output;
}

macro_rules! wide {
    ($t:ty,$convert:expr) => {
        impl WideSobel for $t {}
        impl MagnitudeConversion for $t {
            fn convert_magnitude(value: f64) -> Self::Output {
                ($convert)(value)
            }
        }
    };
}
// A nonzero root for byte input is normal binary16 (1..=sqrt(3)*4080).
// CPU numerics: round directly from binary64, avoiding an extra Float32 tie.
fn wide_half(root: f64) -> u16 {
    if root == 0. {
        return 0;
    }
    let bits = root.to_bits();
    ((bits + (1u64 << 41) - 1 + ((bits >> 42) & 1) - ((1023 - 15) << 52)) >> 42) as u16
}
wide!(u8, wide_half);
wide!(i8, wide_half);
wide!(u16, |v| v as f32);
wide!(i16, |v| v as f32);
wide!(u32, |v| v);
wide!(i32, |v| v);

/// Measure edge strength in an integer image while preserving both rising
/// and falling edges, even for unsigned samples.
///
/// The unnormalized Sobel filter reflects the image at its edges. It computes
/// signed 64-bit directional responses, sums their squares exactly in `u128`
/// and takes the square root in `f64`. For example, a 2D `u32` image with
/// one row `[10, 0]` gives `[40.0, 40.0]`, as does the reversed row.
///
/// # Arguments
///
/// * `src` — Contiguous ZYX image of signed or unsigned 8-, 16- or 32-bit integers.
/// * `rank` — Use 2 for a single XY plane of shape `[1, height, width]` or 3 for a volume.
/// * `dst` — Contiguous image with the same shape as `src`. For 8-bit input,
///   each `u16` stores the bits of a binary16 magnitude. For 16- and 32-bit
///   input, the output types are `f32` and `f64`, respectively.
pub fn sobel_wide_into<T: WideSobel>(
    src: View<T, 3>,
    rank: usize,
    dst: ViewMut<T::Output, 3>,
) -> Result<()> {
    sobel(
        src,
        rank,
        |v: T| -> i64 { v.into() },
        (
            |a, b| a - b,
            |a, b, c| a + 2 * b + c,
            |a, b, c| {
                let sq = |v: i64| i128::from(v).unsigned_abs().pow(2);
                T::convert_magnitude(((sq(a) + sq(b) + sq(c)) as f64).sqrt())
            },
        ),
        dst,
    )
}

fn sobel<T: Copy, V: Copy + Default, U>(
    src: View<T, 3>,
    rank: usize,
    load: impl Fn(T) -> V,
    (diff, smooth, magnitude): (
        impl Fn(V, V) -> V,
        impl Fn(V, V, V) -> V,
        impl Fn(V, V, V) -> U,
    ),
    dst: ViewMut<U, 3>,
) -> Result<()> {
    let shape = src.shape().extents().map(|v| v as usize);
    let dst = dst.packed_for(src.shape())?;
    let src = src.into_packed()?;
    if rank != 3 && !(rank == 2 && shape[0] == 1) {
        return Err(ImageError::Rank);
    }
    // CPU numerics: the selected profile determines directional and magnitude precision.
    let [_, h, w] = shape;
    for (row, out) in dst.chunks_exact_mut(w).enumerate() {
        let adjacent = |p: usize, n: usize| [p.saturating_sub(1), p, (p + 1).min(n - 1)];
        let planes = adjacent(row / h, shape[0]).map(|z| z * h * w);
        let rows = adjacent(row % h, h).map(|y| y * w);
        for (x, v) in out.iter_mut().enumerate() {
            let columns = adjacent(x, w);
            let at =
                |z: usize, y: usize, x: usize| -> V { load(src[planes[z] + rows[y] + columns[x]]) };
            let across = |f: &dyn Fn(usize) -> V| smooth(f(0), f(1), f(2));
            let dy = |z, x| diff(at(z, 2, x), at(z, 0, x));
            let dx = |z, y| diff(at(z, y, 2), at(z, y, 0));
            *v = if rank == 2 {
                let b = across(&|x| dy(1, x));
                let c = across(&|y| dx(1, y));
                magnitude(b, c, V::default())
            } else {
                let a = across(&|x| across(&|y| diff(at(2, y, x), at(0, y, x))));
                let b = across(&|x| across(&|z| dy(z, x)));
                let c = across(&|y| across(&|z| dx(z, y)));
                magnitude(a, b, c)
            };
        }
    }
    Ok(())
}
