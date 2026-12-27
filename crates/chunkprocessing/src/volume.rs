//! Operations on complete, zero-origin views, including singleton dimensions.
//!
//! The dimensions come from the views. For a partial result or independent
//! source owners, use the corresponding [Window] operation.
//!
//! ```
//! use chunkprocessing::{geometry::Interpolation, volume, View, ViewMut};
//! let src = View::new(&[0u8, 10], [1,1,2])?;
//! let mut out = [99; 3];
//! volume::resize_into(src, Interpolation::Linear, ViewMut::new(&mut out, [1,1,3])?)?;
//! assert_eq!(out, [0,5,10]);
//! # Ok::<(),chunkprocessing::ImageError>(())
//! ```
use crate::{
    filters,
    geometry::{self, Interpolation},
    objects,
    region::Result,
    Axis, Boundary, Comparison, ConvolutionSample, Gaussian, GaussianMode, ImageError,
    OrderedSample, PlaneBoundary, RankStorage, Scalar, StructureTensor, SymmetricMatrix3, View,
    ViewMut, Window,
};

#[inline]
fn whole<'a, T: Copy, U, const D: usize>(
    src: View<'a, T, D>,
    dst: &ViewMut<U, D>,
) -> Result<Window<'a, T, D>> {
    if dst.region().origin() != [0; D] {
        return Err(ImageError::Bounds);
    }
    Window::dense(src.shape(), src)
}

#[inline]
fn matching<'a, T: Copy, U, const D: usize>(
    src: View<'a, T, D>,
    dst: &ViewMut<U, D>,
) -> Result<Window<'a, T, D>> {
    let window = whole(src, dst)?;
    if src.shape() != dst.shape() {
        return Err(ImageError::Layout);
    }
    Ok(window)
}

fn packed<'a, T>(dst: &'a mut ViewMut<T, 3>) -> Result<&'a mut [T]> {
    dst.packed_mut(dst.region()).ok_or(ImageError::Layout)
}

/// Write a byte mask using the selected strict or inclusive comparison.
#[inline]
pub fn threshold_into<const D: usize, T: Copy + PartialOrd>(
    src: View<T, D>,
    level: T,
    comparison: Comparison,
    dst: ViewMut<u8, D>,
) -> Result<()> {
    crate::threshold_window_into(matching(src, &dst)?, level, comparison, dst)
}
/// Reflected radius-one minimum on selected axes.
#[inline]
pub fn minimum_into<const D: usize, T: OrderedSample>(
    src: View<T, D>,
    axes: [bool; D],
    dst: ViewMut<T, D>,
) -> Result<()> {
    extrema_output_into::<D, true, _, _>(src, axes, dst)
}
/// Reflected radius-one maximum on selected axes.
#[inline]
pub fn maximum_into<const D: usize, T: OrderedSample>(
    src: View<T, D>,
    axes: [bool; D],
    dst: ViewMut<T, D>,
) -> Result<()> {
    extrema_output_into::<D, false, _, _>(src, axes, dst)
}
/// Radius-one extrema with explicit output storage. MIN selects the minimum.
#[inline]
pub fn extrema_output_into<const D: usize, const MIN: bool, T: OrderedSample, U: RankStorage<T>>(
    src: View<T, D>,
    axes: [bool; D],
    dst: ViewMut<U, D>,
) -> Result<()> {
    crate::extrema_output_into::<D, MIN, _, _>(matching(src, &dst)?, axes, dst)
}
/// Apply a fixed 3D kernel with the accumulation precision of [ConvolutionSample].
#[inline]
pub fn convolve_into<T: ConvolutionSample>(
    src: View<T, 3>,
    kernel: View<T::Weight, 3>,
    dst: ViewMut<T, 3>,
) -> Result<()> {
    crate::convolve_into(matching(src, &dst)?, kernel, dst)
}
/// Apply one odd-length kernel in sampling order with zero exterior.
pub fn convolve_axis_into<T: ConvolutionSample>(
    src: View<T, 3>,
    axis: Axis,
    taps: &[T::Weight],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    crate::convolve_axis_into(matching(src, &dst)?, axis, taps, dst)
}
/// Apply a 3D kernel with Float64 accumulation for all scalar types.
#[inline]
pub fn correlate_wide_into<T: Scalar, K: Copy + Into<f64>>(
    src: View<T, 3>,
    kernel: View<K, 3>,
    dst: ViewMut<T, 3>,
) -> Result<()> {
    crate::correlate_wide_into(matching(src, &dst)?, kernel, dst)
}
/// Exact median using zero exterior on active axes.
#[inline]
pub fn median_into<T: filters::MedianSample>(
    src: View<T, 3>,
    radius: usize,
    work: &mut [T],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    median_with_boundary_into(src, radius, Boundary::Zero, work, dst)
}
/// Exact median with explicit exterior and caller scratch.
#[inline]
pub fn median_with_boundary_into<T: filters::MedianSample>(
    src: View<T, 3>,
    radius: usize,
    boundary: Boundary,
    work: &mut [T],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    median_output_into(src, radius, boundary, work, dst)
}
/// Exact median with scratch in input units and explicit output storage.
#[inline]
pub fn median_output_into<T: filters::MedianSample, U: filters::MedianOutput<T>>(
    src: View<T, 3>,
    radius: usize,
    boundary: Boundary,
    work: &mut [T],
    dst: ViewMut<U, 3>,
) -> Result<()> {
    filters::median_output_into(matching(src, &dst)?, radius, boundary, dst, work)
}
/// Smooth once with temporary coefficients and scratch. See [Gaussian::apply_volume] for reuse.
pub fn gaussian_into<T: Scalar>(
    src: View<T, 3>,
    sigma: [f64; 3],
    radius: Option<[usize; 3]>,
    mode: GaussianMode,
    dst: ViewMut<T, 3>,
) -> Result<()> {
    crate::gaussian_into(matching(src, &dst)?, sigma, radius, mode, dst)
}
impl Gaussian {
    /// Smooth a whole view with [Self::workspace_len] caller elements.
    #[inline]
    pub fn apply_volume<T: Scalar>(
        &self,
        src: View<T, 3>,
        work: &mut [T],
        dst: ViewMut<T, 3>,
    ) -> Result<()> {
        self.apply(matching(src, &dst)?, work, dst)
    }
}
/// Apply an order 1–6 finite difference on one ZYX axis.
pub fn derivative_into(
    src: View<f32, 3>,
    axis: usize,
    order: usize,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    filters::derivative_into(matching(src, &dst)?, axis, order, dst)
}
/// Write the zero-exterior Sobel magnitude.
pub fn sobel_into(src: View<f32, 3>, dst: ViewMut<f32, 3>) -> Result<()> {
    filters::sobel_into(matching(src, &dst)?, dst)
}
/// Write XYZ first differences with an explicit XY boundary and zero Z exterior.
pub fn gradient_into(
    src: View<f32, 3>,
    boundary: PlaneBoundary,
    dst: [ViewMut<f32, 3>; 3],
) -> Result<()> {
    filters::gradient_into(matching(src, &dst[0])?, boundary, dst)
}
/// Write the symmetric Hessian with an explicit XY boundary and zero Z exterior.
pub fn hessian_into(
    src: View<f32, 3>,
    boundary: PlaneBoundary,
    dst: SymmetricMatrix3<ViewMut<f32, 3>>,
) -> Result<()> {
    filters::hessian_into(matching(src, &dst.xx)?, boundary, dst)
}
/// Write the trace of the Hessian with an explicit XY boundary and zero Z exterior.
pub fn laplacian_into(
    src: View<f32, 3>,
    boundary: PlaneBoundary,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    filters::laplacian_into(matching(src, &dst)?, boundary, dst)
}
/// Compute six tensor components with temporary coefficients and scratch.
pub fn structure_tensor_into(
    src: View<f32, 3>,
    sigma: Option<(f64, usize)>,
    rho: Option<(f64, usize)>,
    dst: SymmetricMatrix3<ViewMut<f32, 3>>,
) -> Result<()> {
    crate::structure_tensor_into(matching(src, &dst.xx)?, sigma, rho, dst)
}
impl StructureTensor {
    /// Compute six tensor components with [Self::workspace_len] caller elements.
    pub fn apply_volume(
        &self,
        src: View<f32, 3>,
        work: &mut [f32],
        dst: SymmetricMatrix3<ViewMut<f32, 3>>,
    ) -> Result<()> {
        self.apply(matching(src, &dst.xx)?, work, dst)
    }
}
/// Copy the box starting at the ZYX offset into the entire destination.
pub fn crop_into<T: Copy>(src: View<T, 3>, offset: [u64; 3], dst: ViewMut<T, 3>) -> Result<()> {
    geometry::crop_into(whole(src, &dst)?, offset, dst)
}
/// Resize to the destination extents using endpoint-aligned coordinates.
#[inline]
pub fn resize_into<T: Scalar>(
    src: View<T, 3>,
    mode: Interpolation,
    dst: ViewMut<T, 3>,
) -> Result<()> {
    geometry::resize_into(whole(src, &dst)?, dst.shape(), mode, dst)
}
/// Apply an inverse XYZ affine map with a constant background.
pub fn affine_into(
    src: View<f32, 3>,
    rows: [[f64; 4]; 3],
    background: f32,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    geometry::affine_into(whole(src, &dst)?, rows, background, dst)
}
/// Label six-connected nonzero voxels and return the number of components.
///
/// ```
/// use chunkprocessing::{volume, View, ViewMut};
/// let src = View::new(&[1, 0, 0, 1], [1,2,2])?;
/// let mut labels = [0; 4];
/// let mut parents = [0; 3];
/// let n = volume::connected_components_into(src, &mut parents, ViewMut::new(&mut labels,[1,2,2])?)?;
/// assert_eq!((n,labels),(2,[1,0,0,2]));
/// # Ok::<(),chunkprocessing::ImageError>(())
/// ```
pub fn connected_components_into(
    src: View<u8, 3>,
    parents: &mut [u32],
    mut dst: ViewMut<u32, 3>,
) -> Result<u32> {
    objects::connected_components_into(matching(src, &dst)?, packed(&mut dst)?, parents)
}
/// Label nonzero voxels with connectivity 1, 2 or 3. Reserve ceil(N/2)+1 parents.
pub fn label_into<T: OrderedSample, L: objects::Label>(
    src: View<T, 3>,
    connectivity: u8,
    parents: &mut [L],
    mut dst: ViewMut<L, 3>,
) -> Result<usize> {
    objects::label_into(
        matching(src, &dst)?,
        connectivity,
        packed(&mut dst)?,
        parents,
    )
}
/// Edit small objects using caller labels, parents and sizes.
pub fn edit_into(
    src: View<u8, 3>,
    edit: objects::Edit,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    mut dst: ViewMut<u8, 3>,
) -> Result<()> {
    objects::edit_into(
        matching(src, &dst)?,
        edit,
        labels,
        parents,
        sizes,
        packed(&mut dst)?,
    )
}
/// Banded signed distance with caller buffers from [objects::distance_scratch_for].
pub fn signed_distance_into(
    src: View<u8, 3>,
    radius: usize,
    field: &mut [f64],
    line: &mut [f64],
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    objects::signed_distance_into(matching(src, &dst)?, radius, field, line, dst)
}
impl objects::DistanceWorkspace {
    /// Compute a whole signed distance field within the reserved output depth.
    pub fn signed_volume_into(&mut self, src: View<u8, 3>, dst: ViewMut<f32, 3>) -> Result<()> {
        self.signed_into(matching(src, &dst)?, dst)
    }
}
