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
/// A contiguous chunk of any positive length can use a one-dimensional view.
/// For a subset or a list of owners use [crate::threshold_windowed_into].
///
/// ```
/// use chunkprocessing::{threshold_into, Comparison, View, ViewMut};
/// let shape = [2, 1, 2];
/// let input = View::new(&[4u16, 5, 6, 7], shape)?;
/// let mut mask = [0; 4];
/// threshold_into(input, 5, Comparison::Greater, ViewMut::new(&mut mask, shape)?)?;
/// assert_eq!(mask, [0, 0, 1, 1]);
/// # Ok::<(),chunkprocessing::ImageError>(())
/// ```
#[inline]
pub fn threshold_into<const D: usize, T: Copy + PartialOrd>(
    src: View<T, D>,
    level: T,
    comparison: Comparison,
    dst: ViewMut<u8, D>,
) -> Result<()> {
    let window = matching(src, &dst)?;
    // CPU tuning: a rank-one view is always one contiguous run. Skip
    // general window traversal for short spans from the bindings.
    if D == 1 {
        let mut dst = dst;
        return crate::threshold::run(src.row([0; D]), level, comparison, dst.row_mut([0; D]));
    }
    crate::threshold_windowed_into(window, level, comparison, dst)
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
    crate::extrema_output_windowed_into::<D, MIN, _, _>(matching(src, &dst)?, axes, dst)
}
/// Apply a fixed 3D kernel with the accumulation precision of [ConvolutionSample].
#[inline]
pub fn convolve_into<T: ConvolutionSample>(
    src: View<T, 3>,
    kernel: View<T::Weight, 3>,
    dst: ViewMut<T, 3>,
) -> Result<()> {
    crate::convolve_windowed_into(matching(src, &dst)?, kernel, dst)
}
/// Apply one odd-length kernel in sampling order with zero exterior.
pub fn convolve_axis_into<T: ConvolutionSample>(
    src: View<T, 3>,
    axis: Axis,
    taps: &[T::Weight],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    crate::convolve_axis_windowed_into(matching(src, &dst)?, axis, taps, dst)
}
/// Apply a 3D kernel with Float64 accumulation for all scalar types.
#[inline]
pub fn correlate_wide_into<T: Scalar, K: Copy + Into<f64>>(
    src: View<T, 3>,
    kernel: View<K, 3>,
    dst: ViewMut<T, 3>,
) -> Result<()> {
    crate::correlate_wide_windowed_into(matching(src, &dst)?, kernel, dst)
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
    filters::median_output_windowed_into(matching(src, &dst)?, radius, boundary, work, dst)
}
/// Smooth once with temporary coefficients and scratch. See [Gaussian::apply] for reuse.
pub fn gaussian_into<T: Scalar>(
    src: View<T, 3>,
    sigma: [f64; 3],
    radius: Option<[usize; 3]>,
    mode: GaussianMode,
    dst: ViewMut<T, 3>,
) -> Result<()> {
    crate::gaussian_windowed_into(matching(src, &dst)?, sigma, radius, mode, dst)
}
impl Gaussian {
    /// Smooth a complete view using [Self::workspace_len] caller elements.
    /// Use [Self::apply_windowed] for an output slab or independent owners.
    ///
    /// ```
    /// use chunkprocessing::{Gaussian, GaussianMode, View, ViewMut};
    /// let shape = [2, 2, 2];
    /// let src = View::new(&[1f32; 8], shape)?;
    /// let g = Gaussian::new([1.; 3], None, GaussianMode::ZyxReflect)?;
    /// let mut work = vec![0.; g.workspace_len(src.shape())?];
    /// let mut out = [0.; 8];
    /// g.apply(src, &mut work, ViewMut::new(&mut out, shape)?)?;
    /// assert_eq!(out, [1.; 8]);
    /// # Ok::<(),chunkprocessing::ImageError>(())
    /// ```
    #[inline]
    pub fn apply<T: Scalar>(
        &self,
        src: View<T, 3>,
        work: &mut [T],
        dst: ViewMut<T, 3>,
    ) -> Result<()> {
        self.apply_windowed(matching(src, &dst)?, work, dst)
    }
}
/// Apply an order 1–6 finite difference on one ZYX axis.
pub fn derivative_into(
    src: View<f32, 3>,
    axis: usize,
    order: usize,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    filters::derivative_windowed_into(matching(src, &dst)?, axis, order, dst)
}
/// Write the zero-exterior Sobel magnitude.
pub fn sobel_into(src: View<f32, 3>, dst: ViewMut<f32, 3>) -> Result<()> {
    filters::sobel_windowed_into(matching(src, &dst)?, dst)
}
/// Write XYZ first differences with an explicit XY boundary and zero Z exterior.
pub fn gradient_into(
    src: View<f32, 3>,
    boundary: PlaneBoundary,
    dst: [ViewMut<f32, 3>; 3],
) -> Result<()> {
    filters::gradient_windowed_into(matching(src, &dst[0])?, boundary, dst)
}
/// Write the symmetric Hessian with an explicit XY boundary and zero Z exterior.
pub fn hessian_into(
    src: View<f32, 3>,
    boundary: PlaneBoundary,
    dst: SymmetricMatrix3<ViewMut<f32, 3>>,
) -> Result<()> {
    filters::hessian_windowed_into(matching(src, &dst.xx)?, boundary, dst)
}
/// Write the trace of the Hessian with an explicit XY boundary and zero Z exterior.
pub fn laplacian_into(
    src: View<f32, 3>,
    boundary: PlaneBoundary,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    filters::laplacian_windowed_into(matching(src, &dst)?, boundary, dst)
}
/// Compute six tensor components with temporary coefficients and scratch.
pub fn structure_tensor_into(
    src: View<f32, 3>,
    sigma: Option<(f64, usize)>,
    rho: Option<(f64, usize)>,
    dst: SymmetricMatrix3<ViewMut<f32, 3>>,
) -> Result<()> {
    crate::structure_tensor_windowed_into(matching(src, &dst.xx)?, sigma, rho, dst)
}
impl StructureTensor {
    /// Compute six tensor components with [Self::workspace_len] caller elements.
    pub fn apply(
        &self,
        src: View<f32, 3>,
        work: &mut [f32],
        dst: SymmetricMatrix3<ViewMut<f32, 3>>,
    ) -> Result<()> {
        self.apply_windowed(matching(src, &dst.xx)?, work, dst)
    }
}
/// Copy the box starting at the ZYX offset into the entire destination.
pub fn crop_into<T: Copy>(src: View<T, 3>, offset: [u64; 3], dst: ViewMut<T, 3>) -> Result<()> {
    geometry::crop_windowed_into(whole(src, &dst)?, offset, dst)
}
/// Resize to the destination extents using endpoint-aligned coordinates.
///
/// ```
/// use chunkprocessing::{geometry::{self, Interpolation}, View, ViewMut};
/// let src = View::new(&[0u8, 10], [1,1,2])?;
/// let mut out = [99; 3];
/// geometry::resize_into(src, Interpolation::Linear, ViewMut::new(&mut out, [1,1,3])?)?;
/// assert_eq!(out, [0,5,10]);
/// # Ok::<(),chunkprocessing::ImageError>(())
/// ```
#[inline]
pub fn resize_into<T: Scalar>(
    src: View<T, 3>,
    mode: Interpolation,
    dst: ViewMut<T, 3>,
) -> Result<()> {
    geometry::resize_windowed_into(whole(src, &dst)?, dst.shape(), mode, dst)
}
/// Apply an inverse XYZ affine map with a constant background.
pub fn affine_into(
    src: View<f32, 3>,
    rows: [[f64; 4]; 3],
    background: f32,
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    geometry::affine_windowed_into(whole(src, &dst)?, rows, background, dst)
}
/// Label six-connected nonzero voxels and return the number of components.
///
/// ```
/// use chunkprocessing::{objects, View, ViewMut};
/// let src = View::new(&[1, 0, 0, 1], [1,2,2])?;
/// let mut labels = [0; 4];
/// let mut parents = [0; 3];
/// let n = objects::connected_components_into(src, &mut parents, ViewMut::new(&mut labels,[1,2,2])?)?;
/// assert_eq!((n,labels),(2,[1,0,0,2]));
/// # Ok::<(),chunkprocessing::ImageError>(())
/// ```
pub fn connected_components_into(
    src: View<u8, 3>,
    parents: &mut [u32],
    dst: ViewMut<u32, 3>,
) -> Result<u32> {
    objects::connected_components_windowed_into(whole(src, &dst)?, parents, dst)
}
/// Label nonzero voxels with connectivity 1, 2 or 3. Reserve ceil(N/2)+1 parents.
pub fn label_into<T: OrderedSample, L: objects::Label>(
    src: View<T, 3>,
    connectivity: u8,
    parents: &mut [L],
    dst: ViewMut<L, 3>,
) -> Result<usize> {
    objects::label_windowed_into(whole(src, &dst)?, connectivity, parents, dst)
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
    objects::edit_windowed_into(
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
    objects::signed_distance_windowed_into(matching(src, &dst)?, radius, field, line, dst)
}
impl objects::DistanceWorkspace {
    /// Compute a whole signed distance field within the reserved output depth.
    pub fn signed_into(&mut self, src: View<u8, 3>, dst: ViewMut<f32, 3>) -> Result<()> {
        self.signed_windowed_into(matching(src, &dst)?, dst)
    }
}
