//! Convolution, cross-correlation and separable smoothing.
//!
//! Use [`Kernel`] to supply fixed or separable weights and select the exterior.
//! Use [`Gaussian`] to prepare normalized smoothing weights and choose a
//! boundary rule, or [`Box`] for uniform weights.
//! For sampled Gaussian derivatives see [`crate::derivatives`].
use crate::{view::matching, Boundary, ImageError, PlaneWindow, Scalar, View, ViewMut, Window};

// CPU tuning: enter a target context once per contiguous run, never per
// sample. Callers inline the same arithmetic on the portable branch.
#[inline(always)]
pub(crate) fn fma_run(enabled: bool, run: impl FnOnce()) {
    #[cfg(all(
        target_arch = "x86_64",
        feature = "cpu-dispatch",
        not(target_feature = "fma")
    ))]
    if enabled {
        return chunkprocessing_cpu::with_fma(
            #[inline(always)]
            |_| run(),
        );
    }
    let _ = enabled;
    run()
}

#[inline]
fn float32<T: Scalar>() -> bool {
    !T::IS_INTEGER && T::EXACT_IN_F32
}

pub(crate) mod axis;
pub use axis::{convolve_axis_plane_into, convolve_xy_plane_into, required_z_planes, Axis};
mod box_filter;
mod configured;
pub(crate) mod gaussian;
mod gaussian_numerics;
mod prepared;
mod propagate;
pub(super) mod rolling;
mod separable;
pub(crate) mod smoothing;

pub use box_filter::Box;
pub use gaussian::{gaussian_into, gaussian_windowed_into, Gaussian, GaussianPass};
pub(crate) use gaussian::{normalized_into, reflect_forward};
pub use gaussian_numerics::{GaussianNumerics, GaussianSupport, PassOrder, Precision, Rounding};
pub use prepared::Kernel;
pub use propagate::{gaussian_propagate_into, gaussian_propagate_with_workspace_into};
pub use smoothing::{gaussian_lines_into, gaussian_lines_with_workspace_into};

/// Convolve an image with a centered 2D or 3D kernel and zero exterior.
///
/// A coefficient at offset `d` multiplies the sample at `p - d`. Use
/// [correlate_into] for `p + d` with the same [ConvolutionSample] precision.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `kernel` — Odd YX or ZYX kernel. Convolution reverses the weights on every axis.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn convolve_into<T: ConvolutionSample, const D: usize>(
    src: View<T, D>,
    kernel: View<T::Weight, D>,
    dst: ViewMut<T, D>,
) -> crate::region::Result<()> {
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    let kernel = kernel.spatial()?;
    convolve_windowed_into(matching(src, &dst)?, kernel, dst)
}
/// Convolve along one axis with zero exterior.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `axis` — Spatial direction of the one-dimensional pass.
/// * `taps` — Odd-length kernel centered at the middle entry and reversed along the axis.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn convolve_axis_into<T: ConvolutionSample, const D: usize>(
    src: View<T, D>,
    axis: Axis,
    taps: &[T::Weight],
    dst: ViewMut<T, D>,
) -> crate::region::Result<()> {
    if D == 2 && matches!(axis, Axis::Z) {
        return Err(ImageError::Axis);
    }
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    convolve_axis_windowed_into(matching(src, &dst)?, axis, taps, dst)
}
/// Cross-correlate a complete image with a centered 2D or 3D kernel and zero exterior.
///
/// Each weight at offset `d` multiplies the sample at `p + d`. The summation
/// precision and output conversion match [convolve_into].
///
/// # Arguments
///
/// * `src` — Complete input image in YX or ZYX order.
/// * `kernel` — Odd finite YX or ZYX weights in sampling order.
/// * `dst` — Output image with the same shape and pixel type as `src`.
#[inline]
pub fn correlate_into<T: ConvolutionSample, const D: usize>(
    src: View<T, D>,
    kernel: View<T::Weight, D>,
    dst: ViewMut<T, D>,
) -> crate::region::Result<()> {
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    let kernel = kernel.spatial()?;
    correlate_windowed_into(matching(src, &dst)?, kernel, dst)
}

/// Cross-correlate with Float64 accumulation for all scalar types.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `kernel` — Odd YX or ZYX coefficient view. The center aligns with the output voxel, without
///   reversing taps.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn correlate_wide_into<T: Scalar, K: Copy + Into<f64>, const D: usize>(
    src: View<T, D>,
    kernel: View<K, D>,
    dst: ViewMut<T, D>,
) -> crate::region::Result<()> {
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    let kernel = kernel.spatial()?;
    correlate_wide_windowed_into(matching(src, &dst)?, kernel, dst)
}

/// The pixel type sets the precision of the kernel weights and the running sum.
///
/// For example, a `u16` image can use fractional weights such as
/// `[0.25f32, 0.5, 0.25]` while both input and output remain `u16`.
/// Rust infers the coefficient type from the image at compile time.
///
/// Convolution accumulates in `f64` for `i32`, `u32` and `f64` pixels
/// and in `f32` for the other supported pixel types.
pub trait ConvolutionSample: Scalar + ConvolutionDispatch<Self::Weight> {
    /// The type of each kernel coefficient is `f64` for `f64` pixels and
    /// `f32` for all other supported pixel types.
    type Weight: Copy + Into<f64>;
}

// Private dispatch keeps the direct Float32 loops independent of blocked
// accumulation. All calls are monomorphized, including plane owner types.
use dispatch::{Accumulator, ConvolutionDispatch};
mod dispatch {
    use super::{ImageError, PlaneWindow, Scalar, View, ViewMut, Window};
    pub trait ConvolutionDispatch<W: Copy + Into<f64>>: Scalar {
        type Sum: Accumulator;
        const FMA_BLOCKS: bool = false;
        // Callers validate weights at construction or at the unprepared entry point.
        #[inline]
        fn window<const FLIP: bool>(
            src: Window<Self, 3>,
            kernel: View<W, 3>,
            dst: ViewMut<Self, 3>,
        ) -> Result<(), ImageError> {
            super::filter_blocks::<FLIP, _, _, Self::Sum>(src, kernel, dst, Self::FMA_BLOCKS)
        }
        fn plane(
            src: PlaneWindow<'_, Self, impl AsRef<[Self]>>,
            z: usize,
            kernel_shape: [usize; 3],
            weights: &[W],
            dst: &mut [Self],
        ) -> Result<(), ImageError>;
    }

    // CPU numerics: never round through Float32 on the wide path. Both
    // accumulator widths reserve 512 bytes per block independent of the image.
    pub trait Accumulator: Copy + Default {
        type Block: AsMut<[Self]>;
        const LEN: usize = size_of::<Self::Block>() / size_of::<Self>();
        fn zeros() -> Self::Block;
        fn add(self, sample: impl Into<f64>, tap: impl Into<f64>) -> Self;
        fn store<T: Scalar>(self) -> T;
    }
}
impl Accumulator for f32 {
    type Block = [f32; 128];
    #[inline]
    fn zeros() -> Self::Block {
        [0.; 128]
    }
    #[inline]
    fn add(self, sample: impl Into<f64>, tap: impl Into<f64>) -> Self {
        (sample.into() as f32).mul_add(tap.into() as f32, self)
    }
    #[inline]
    fn store<T: Scalar>(self) -> T {
        T::nearest(self)
    }
}
impl Accumulator for f64 {
    type Block = [f64; 64];
    #[inline]
    fn zeros() -> Self::Block {
        [0.; 64]
    }
    #[inline]
    fn add(self, sample: impl Into<f64>, tap: impl Into<f64>) -> Self {
        sample.into().mul_add(tap.into(), self)
    }
    #[inline]
    fn store<T: Scalar>(self) -> T {
        T::nearest(self)
    }
}

macro_rules! sample {
    ($t:ty, $weight:ty, $sum:ty, $plane:ident $(, $window:ident)? $(; fma_blocks = $guard:literal)?) => {
        impl ConvolutionSample for $t {
            type Weight = $weight;
        }
        impl ConvolutionDispatch<$weight> for $t {
            type Sum = $sum;
            $(const FMA_BLOCKS: bool = $guard;)?
            $(
            #[inline]
            fn window<const FLIP: bool>(
                src: Window<Self, 3>,
                kernel: View<$weight, 3>,
                dst: ViewMut<Self, 3>,
            ) -> Result<(), ImageError> {
                $window::<FLIP>(src, kernel, dst)
            }
            )?
            #[inline]
            fn plane(
                src: PlaneWindow<'_, Self, impl AsRef<[Self]>>,
                z: usize,
                kernel_shape: [usize; 3],
                weights: &[$weight],
                dst: &mut [Self],
            ) -> Result<(), ImageError> {
                $plane(src, z, kernel_shape, weights, dst)
            }
        }
    };
}
sample!(u8, f32, f32, blocked_plane);
sample!(i8, f32, f32, blocked_plane);
sample!(u16, f32, f32, blocked_plane; fma_blocks = true);
sample!(i16, f32, f32, blocked_plane);
sample!(u32, f32, f64, blocked_plane);
sample!(i32, f32, f64, blocked_plane; fma_blocks = true);
sample!(f32, f32, f32, float_plane, float_window);
sample!(f64, f64, f64, blocked_plane; fma_blocks = true);

/// Convolve the destination region with a centered 3D kernel.
/// Omit exterior taps. The destination selects the output region.
/// See [ConvolutionSample] for precision and [correlate_wide_windowed_into] for
/// explicit Float64 accumulation. Supply finite samples and weights with
/// representable floating results.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `kernel` — Odd ZYX kernel. Convolution reverses the weights on all three axes.
/// * `dst` — Output view defining the requested global region.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{Shape, convolve_windowed_into, View, ViewMut, Window};
/// let shape = Shape::new([1, 1, 3])?;
/// let src = Window::whole(&[10u16,20,30], shape)?;
/// let kernel = View::new(&[1f32,2.,3.], shape)?;
/// let mut dst = [0u16;3];
/// convolve_windowed_into(src, kernel, ViewMut::new(&mut dst, shape)?)?;
/// assert_eq!(dst, [40,100,120]); // true
/// # Ok(())
/// # }
/// ```
pub fn convolve_windowed_into<T: ConvolutionSample>(
    src: Window<T, 3>,
    kernel: View<T::Weight, 3>,
    dst: ViewMut<T, 3>,
) -> Result<(), ImageError> {
    validate_kernel(kernel)?;
    T::window::<true>(src, kernel, dst)
}

/// Cross-correlate a destination region using the same arithmetic as [correlate_into].
///
/// # Arguments
///
/// * `src` — Input window covering the destination and all in-domain neighbors.
/// * `kernel` — Odd finite ZYX weights in sampling order.
/// * `dst` — Output view identifying the global region to write.
pub fn correlate_windowed_into<T: ConvolutionSample>(
    src: Window<T, 3>,
    kernel: View<T::Weight, 3>,
    dst: ViewMut<T, 3>,
) -> Result<(), ImageError> {
    validate_kernel(kernel)?;
    T::window::<false>(src, kernel, dst)
}

/// Convolve along one axis with zero exterior.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `axis` — Spatial direction of the one-dimensional pass.
/// * `taps` — Odd-length kernel centered at the middle entry and reversed along the axis.
/// * `dst` — Output view defining the requested global region.
pub fn convolve_axis_windowed_into<T: ConvolutionSample>(
    src: Window<T, 3>,
    axis: Axis,
    taps: &[T::Weight],
    dst: ViewMut<T, 3>,
) -> Result<(), ImageError> {
    if taps.len().is_multiple_of(2) {
        return Err(ImageError::Kernel);
    }
    let mut dims = [1; 3];
    dims[match axis {
        Axis::X => 2,
        Axis::Y => 1,
        Axis::Z => 0,
    }] = taps.len() as u64;
    convolve_windowed_into(src, View::new(taps, crate::Shape::new(dims)?)?, dst)
}

fn validate_kernel<W: Copy + Into<f64>>(kernel: View<W, 3>) -> Result<(), ImageError> {
    let k = kernel.region().shape().extents();
    if k.iter().any(|d| d % 2 == 0)
        || kernel
            .region()
            .rows()
            .any(|p| kernel.row(p).iter().any(|&v| !v.into().is_finite()))
    {
        return Err(ImageError::Kernel);
    }
    Ok(())
}

// CPU numerics: traverse input in ascending ZYX order for both operations.
// Flip only coefficient indices, including for clipped and strided kernels.
#[inline]
fn tap_index<const FLIP: bool>(n: usize, i: usize) -> usize {
    if FLIP {
        n - 1 - i
    } else {
        i
    }
}

#[inline]
fn kernel_row<W: Copy, const FLIP: bool>(kernel: View<'_, W, 3>, z: u64, y: u64) -> &[W] {
    let [oz, oy, ox] = kernel.region().origin();
    let [d, h, _] = kernel.shape().extents();
    let (z, y) = if FLIP { (d - 1 - z, h - 1 - y) } else { (z, y) };
    kernel.row([oz + z, oy + y, ox])
}

fn float_window<const FLIP: bool>(
    src: Window<f32, 3>,
    kernel: View<f32, 3>,
    mut dst: ViewMut<f32, 3>,
) -> Result<(), ImageError> {
    let k = kernel.shape().extents();
    let radius = k.map(|d| d / 2);
    let shape = src.shape().extents();
    let output = dst.region();
    let need = src.require(output, radius)?;
    // Reuse the plane kernel when every required XY plane is contiguous.
    // Larger supports and partial rows use the unrestricted span loop below.
    const INLINE_PLANES: usize = 11;
    if k[0] <= INLINE_PLANES as u64 && output.shape().extents()[1..] == shape[1..] {
        if let (Some(taps), Some(out)) = (kernel.dense_data(), dst.dense_data_mut()) {
            if let Some(plane) = src.full_planes(need) {
                let [_, h, w] = shape.map(|n| n as usize);
                let r = radius[0];
                let mut table = [&[][..]; INLINE_PLANES];
                for (z, target) in (output.start[0]..output.end[0]).zip(out.chunks_exact_mut(h * w))
                {
                    let first = z.saturating_sub(r);
                    let end = (z + 1).saturating_add(r).min(shape[0]);
                    let planes = &mut table[..(end - first) as usize];
                    for (p, i) in planes.iter_mut().zip(first..end) {
                        *p = plane(i)
                    }
                    accumulate_plane::<FLIP>(
                        h,
                        w,
                        r.saturating_sub(z) as usize,
                        planes,
                        k.map(|n| n as usize),
                        taps,
                        target,
                    );
                }
                return Ok(());
            }
        }
    }
    for [z, y, x] in dst.region().rows() {
        let out = dst.row_mut([z, y, x]);
        out.fill(0.);
        for iz in 0..k[0] {
            let Some(sz) =
                Boundary::Constant(0.).map(z as i128 + iz as i128 - radius[0] as i128, shape[0])
            else {
                continue;
            };
            for iy in 0..k[1] {
                let Some(sy) = Boundary::Constant(0.)
                    .map(y as i128 + iy as i128 - radius[1] as i128, shape[1])
                else {
                    continue;
                };
                let taps = kernel_row::<_, FLIP>(kernel, iz, iy);
                if x == 0 && out.len() as u64 == shape[2] {
                    let row = src.span([sz, sy, 0]);
                    if row.len() == out.len() {
                        accumulate_full_row::<FLIP>(out, row, taps);
                        continue;
                    }
                }
                for ix in 0..taps.len() {
                    let weight = taps[tap_index::<FLIP>(taps.len(), ix)];
                    src.visit_shifted([sz, sy, x], ix as i128 - radius[2] as i128, out, |s, d| {
                        axis::add_fused(d, s, weight);
                    });
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn accumulate_full_row<const FLIP: bool>(out: &mut [f32], row: &[f32], taps: &[f32]) {
    // A prepared Y or Z kernel has one coefficient per contributing row.
    #[cfg(all(
        target_arch = "x86_64",
        feature = "cpu-dispatch",
        not(target_feature = "fma")
    ))]
    if taps.len() == 1 {
        return fma_run(
            true,
            #[inline(always)]
            || axis::add_fused(out, row, taps[0]),
        );
    }
    // CPU tuning (notes/CPU.md): these X widths were measured on M1.
    // Check register pressure and short rows before expanding the set.
    // Other widths use the general shifted-row loop below.
    if row.len() >= taps.len() {
        match taps.len() {
            3 => return accumulate_fixed::<3, FLIP>(out, row, taps),
            5 => return accumulate_fixed::<5, FLIP>(out, row, taps),
            7 => return accumulate_fixed::<7, FLIP>(out, row, taps),
            9 => return accumulate_fixed::<9, FLIP>(out, row, taps),
            11 => return accumulate_fixed::<11, FLIP>(out, row, taps),
            _ => {}
        }
    }
    let radius = taps.len() / 2;
    for kx in 0..taps.len() {
        let weight = taps[tap_index::<FLIP>(taps.len(), kx)];
        let count = row.len().saturating_sub(kx.abs_diff(radius));
        if count == 0 {
            continue;
        }
        let src_x = kx.saturating_sub(radius);
        let dst_x = radius.saturating_sub(kx);
        let src = &row[src_x..src_x + count];
        axis::add_fused(&mut out[dst_x..dst_x + count], src, weight);
    }
}

// CPU tuning: keep mul_add inside the guarded target-feature context.
#[cfg_attr(
    all(
        target_arch = "x86_64",
        feature = "cpu-dispatch",
        not(target_feature = "fma")
    ),
    inline(always)
)]
fn accumulate_fixed<const N: usize, const FLIP: bool>(out: &mut [f32], row: &[f32], taps: &[f32]) {
    let taps: &[f32; N] = taps.try_into().unwrap();
    let r = N / 2;
    // CPU numerics (notes/CPU.md): vectorize across independent outputs.
    // Preserve ZYX order and one fused rounding per tap, including both edges.
    for (dst, w) in out[r..].iter_mut().zip(row.windows(N)) {
        let mut sum = *dst;
        for i in 0..N {
            sum = w[i].mul_add(taps[tap_index::<FLIP>(N, i)], sum);
        }
        *dst = sum;
    }
    // Clip the two edges independently, visiting samples in increasing order
    // on both sides. The caller guarantees row.len() >= N.
    let head = &row[..N];
    let tail = &row[row.len() - N..];
    for x in 0..r {
        let right = row.len() - 1 - x;
        let mut a = out[x];
        let mut b = out[right];
        for i in 0..N {
            if x + i >= r {
                a = head[x + i - r].mul_add(taps[tap_index::<FLIP>(N, i)], a);
            }
            if i <= r + x {
                b = tail[r - x + i].mul_add(taps[tap_index::<FLIP>(N, i)], b);
            }
        }
        out[x] = a;
        out[right] = b;
    }
}

/// Convolve one XY plane with the supplied 3D kernel.
///
/// Shapes and flattened weights use ZYX order. Supply full, X-contiguous
/// planes in ascending Z, covering at least z ± half the kernel depth clipped
/// to the volume. The caller supplies finite input and non-overflowing sums.
/// Validation precedes all writes. No allocation or halo assembly is needed.
///
/// # Arguments
///
/// * `src` — Borrowed planes covering the clipped support at z.
/// * `z` — Global zero-based index of the output plane.
/// * `kernel` — Contiguous coefficients at the origin with odd ZYX extents.
///   X varies fastest. Only the active view contributes weights.
/// * `dst` — Exclusive output for one full XY plane.
#[inline]
pub fn convolve_plane_into<T: ConvolutionSample>(
    src: PlaneWindow<'_, T, impl AsRef<[T]>>,
    z: usize,
    kernel: View<T::Weight, 3>,
    dst: &mut [T],
) -> Result<(), ImageError> {
    let shape = kernel.shape().extents().map(|n| n as usize);
    let weights = kernel.into_packed()?;
    T::plane(src, z, shape, weights, dst)
}

fn float_plane(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    kernel_shape: [usize; 3],
    weights: &[f32],
    dst: &mut [f32],
) -> Result<(), ImageError> {
    let [_, height, width] = src.plane_extents();
    let (first_tap, planes) = validate_plane(src, z, kernel_shape, weights, dst)?;
    accumulate_plane::<true>(height, width, first_tap, planes, kernel_shape, weights, dst);
    Ok(())
}

fn validate_plane<'a, T, W: Copy + Into<f64>, P: AsRef<[T]>>(
    src: PlaneWindow<'a, T, P>,
    z: usize,
    kernel_shape: [usize; 3],
    weights: &[W],
    dst: &[T],
) -> Result<(usize, &'a [P]), ImageError> {
    let [depth, height, width] = src.plane_extents();
    if z >= depth {
        return Err(ImageError::Bounds);
    }
    if dst.len() != height * width {
        return Err(ImageError::Buffer);
    }
    if kernel_shape.iter().any(|d| d % 2 == 0)
        || kernel_shape
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            != Some(weights.len())
        || weights.iter().any(|&w| !w.into().is_finite())
    {
        return Err(ImageError::Kernel);
    }
    let kd = kernel_shape[0];
    let first = z.saturating_sub(kd / 2);
    let end = (z + 1).saturating_add(kd / 2).min(depth);
    let planes = src.require(first..end)?;
    Ok(((kd / 2).saturating_sub(z), planes))
}

fn blocked_plane<T: ConvolutionSample>(
    src: PlaneWindow<'_, T, impl AsRef<[T]>>,
    z: usize,
    kernel_shape: [usize; 3],
    weights: &[T::Weight],
    dst: &mut [T],
) -> Result<(), ImageError> {
    let (first, planes) = validate_plane(src, z, kernel_shape, weights, dst)?;
    let [_, h, w] = src.plane_extents();
    let [_, kh, kw] = kernel_shape;
    // CPU tuning (notes/CPU.md): bound partial sums independently of row length.
    let block_size = T::Sum::LEN;
    for (y, row) in dst.chunks_exact_mut(w).enumerate() {
        for (block, out) in row.chunks_mut(block_size).enumerate() {
            let x = block * block_size;
            let mut storage = T::Sum::zeros();
            let sums = storage.as_mut();
            for (i, plane) in planes.iter().enumerate() {
                let base = (first + i) * kh * kw;
                for ky in 0..kh {
                    let Some(sy) = (y + ky).checked_sub(kh / 2).filter(|&v| v < h) else {
                        continue;
                    };
                    let input = &plane.as_ref()[sy * w..(sy + 1) * w];
                    let start = weights.len() - (base + (ky + 1) * kw);
                    let taps = &weights[start..start + kw];
                    let acc = &mut sums[..out.len()];
                    if matches!(kw, 3 | 5) {
                        let left = x.saturating_sub(kw / 2);
                        let right = (x + acc.len() + kw / 2).min(w);
                        if short_row::<true, _, _, _>(
                            acc,
                            &input[left..right],
                            taps,
                            (kw / 2).saturating_sub(x),
                        ) {
                            continue;
                        }
                    }
                    // CPU numerics: fuse every tap, including clipped rows.
                    for (kx, &tap) in taps.iter().rev().enumerate() {
                        let shifted = x + kx;
                        let lo = (kw / 2).saturating_sub(shifted);
                        let src = shifted.saturating_sub(kw / 2);
                        let n = acc.len().saturating_sub(lo).min(w.saturating_sub(src));
                        if n != 0 {
                            axis::add_fused(&mut acc[lo..lo + n], &input[src..src + n], tap);
                        }
                    }
                }
            }
            for (to, &sum) in out.iter_mut().zip(sums.iter()) {
                *to = sum.store();
            }
        }
    }
    Ok(())
}

// Clip each shifted row once so the inner loop has contiguous operands.
fn accumulate_plane<const FLIP: bool>(
    height: usize,
    width: usize,
    first_tap: usize,
    planes: &[impl AsRef<[f32]>],
    kernel: [usize; 3],
    weights: &[f32],
    dst: &mut [f32],
) {
    // CPU tuning: select once per validated plane. Only the measured X
    // widths enter the specialized loop, including for clipped Y and Z.
    #[cfg(all(
        target_arch = "x86_64",
        feature = "cpu-dispatch",
        not(target_feature = "fma")
    ))]
    if matches!(kernel[2], 3 | 5) && width >= kernel[2] {
        return chunkprocessing_cpu::with_fma(
            #[inline(always)]
            |fma| {
                plane_rows::<FLIP>(
                    [height, width],
                    first_tap,
                    planes,
                    kernel,
                    weights,
                    dst,
                    fma,
                )
            },
        );
    }
    plane_rows::<FLIP>(
        [height, width],
        first_tap,
        planes,
        kernel,
        weights,
        dst,
        false,
    );
}

#[inline(always)]
fn plane_rows<const FLIP: bool>(
    [height, width]: [usize; 2],
    first_tap: usize,
    planes: &[impl AsRef<[f32]>],
    [kd, kh, kw]: [usize; 3],
    weights: &[f32],
    dst: &mut [f32],
    fma: bool,
) {
    for (y, out) in dst.chunks_exact_mut(width).enumerate() {
        out.fill(0.);
        for (i, plane) in planes.iter().enumerate() {
            let base = (first_tap + i) * kh;
            for ky in 0..kh {
                let Some(sy) = y
                    .checked_add_signed(ky as isize - (kh / 2) as isize)
                    .filter(|&v| v < height)
                else {
                    continue;
                };
                let row = &plane.as_ref()[sy * width..(sy + 1) * width];
                let start = tap_index::<FLIP>(kd * kh, base + ky) * kw;
                let taps = &weights[start..start + kw];
                if fma {
                    if kw == 3 {
                        accumulate_fixed::<3, FLIP>(out, row, taps);
                    } else {
                        accumulate_fixed::<5, FLIP>(out, row, taps);
                    }
                } else {
                    accumulate_full_row::<FLIP>(out, row, taps);
                }
            }
        }
    }
}

// CPU tuning: combine adjacent X taps for each output in one pass over
// the partial sums. The borrowed row includes the available X halo.
#[inline(always)]
fn short_row<const FLIP: bool, T: Scalar, K: Copy + Into<f64>, A: Accumulator>(
    sums: &mut [A],
    row: &[T],
    taps: &[K],
    missing: usize,
) -> bool {
    if row.len() < taps.len() {
        return false;
    }
    match taps.len() {
        3 => fixed_row::<3, FLIP, _, _, _>(sums, row, taps, missing),
        5 => fixed_row::<5, FLIP, _, _, _>(sums, row, taps, missing),
        _ => return false,
    }
    true
}

#[inline(always)]
fn fixed_row<const N: usize, const FLIP: bool, T: Scalar, K: Copy + Into<f64>, A: Accumulator>(
    sums: &mut [A],
    row: &[T],
    taps: &[K],
    missing: usize,
) {
    let taps: &[K; N] = taps.try_into().unwrap();
    let end = missing + row.len() + 1 - N;
    for (i, s) in sums[..missing].iter_mut().enumerate() {
        for j in missing - i..N {
            *s = s.add(row[j - (missing - i)], taps[tap_index::<FLIP>(N, j)]);
        }
    }
    for (s, w) in sums[missing..end].iter_mut().zip(row.windows(N)) {
        let mut acc = *s;
        for i in 0..N {
            acc = acc.add(w[i], taps[tap_index::<FLIP>(N, i)]);
        }
        *s = acc;
    }
    for (i, s) in sums[end..].iter_mut().enumerate() {
        for j in 0..N - 1 - i {
            *s = s.add(
                row[row.len() - N + 1 + i + j],
                taps[tap_index::<FLIP>(N, j)],
            );
        }
    }
}

/// Cross-correlate the requested region in ZYX order using fused binary64 accumulation and a
/// single rounded store.
/// A fixed row block keeps partial sums independent of image and kernel size.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `kernel` — Odd ZYX coefficient view. The center aligns with the output voxel, without
///   reversing taps.
/// * `dst` — Output view defining the requested global region.
pub fn correlate_wide_windowed_into<T: crate::Scalar, K: Copy + Into<f64>>(
    src: Window<T, 3>,
    kernel: View<K, 3>,
    dst: ViewMut<T, 3>,
) -> Result<(), ImageError> {
    validate_kernel(kernel)?;
    filter_blocks::<false, T, _, f64>(src, kernel, dst, false)
}

fn filter_blocks<const FLIP: bool, T: Scalar, K: Copy + Into<f64>, A: Accumulator>(
    src: Window<T, 3>,
    kernel: View<K, 3>,
    dst: ViewMut<T, 3>,
    guarded: bool,
) -> Result<(), ImageError> {
    let k = kernel.shape().extents();
    src.require(dst.region(), k.map(|d| d / 2))?;
    // CPU tuning: one dispatch per validated image or region. Keep
    // wider supports and wide correlation on their existing route.
    fma_run(
        guarded && FLIP && k[2] == 3,
        #[inline(always)]
        || filter_runs::<FLIP, T, K, A>(src, kernel, dst),
    );
    Ok(())
}

#[inline(always)]
fn filter_runs<const FLIP: bool, T: Scalar, K: Copy + Into<f64>, A: Accumulator>(
    src: Window<T, 3>,
    kernel: View<K, 3>,
    mut dst: ViewMut<T, 3>,
) {
    let k = kernel.shape().extents();
    let radius = k.map(|d| d / 2);
    let shape = src.shape().extents();
    let block_size = A::LEN;
    for [z, y, x] in dst.region().rows() {
        for (i, out) in dst.row_mut([z, y, x]).chunks_mut(block_size).enumerate() {
            let mut storage = A::zeros();
            let sums = storage.as_mut();
            let start = x + (i * block_size) as u64;
            let left = start.saturating_sub(radius[2]);
            let right = (start + out.len() as u64)
                .saturating_add(radius[2])
                .min(shape[2]);
            let missing = radius[2].saturating_sub(start) as usize;
            for iz in 0..k[0] {
                let Some(sz) = Boundary::Constant(0.)
                    .map(z as i128 + iz as i128 - radius[0] as i128, shape[0])
                else {
                    continue;
                };
                for iy in 0..k[1] {
                    let Some(sy) = Boundary::Constant(0.)
                        .map(y as i128 + iy as i128 - radius[1] as i128, shape[1])
                    else {
                        continue;
                    };
                    let taps = kernel_row::<_, FLIP>(kernel, iz, iy);
                    // CPU tuning: reuse each contiguous source run across X taps.
                    // CPU numerics: ascending source runs preserve tap order at seams.
                    let mut pos = left;
                    while pos < right {
                        let row = src.span([sz, sy, pos]);
                        let n = row.len().min((right - pos) as usize);
                        if pos == left
                            && n as u64 == right - left
                            && short_row::<FLIP, _, _, _>(
                                &mut sums[..out.len()],
                                &row[..n],
                                taps,
                                missing,
                            )
                        {
                            break;
                        }
                        let offset = missing + (pos - left) as usize;
                        // Tap t and output j address source position t+j
                        // in the unclipped support of this output block.
                        let first = offset.saturating_sub(out.len() - 1);
                        let end = taps.len().min(offset + n);
                        for t in first..end {
                            let tap = taps[tap_index::<FLIP>(taps.len(), t)];
                            let lo = offset.saturating_sub(t);
                            let hi = out.len().min(offset + n - t);
                            let from = t.saturating_sub(offset);

                            for (a, &v) in sums[lo..hi].iter_mut().zip(&row[from..]) {
                                *a = a.add(v, tap);
                            }
                        }
                        pos += n as u64;
                    }
                }
            }
            for (dst, sum) in out.iter_mut().zip(sums.iter()) {
                *dst = sum.store();
            }
        }
    }
}
