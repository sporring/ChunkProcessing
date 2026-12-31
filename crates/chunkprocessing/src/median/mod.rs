//! Odd median on the nonsingleton axes of an image or volume. Borrowed planes with caller-owned scratch.
use crate::{
    region::Result, view::matching, Boundary, ImageError, PlaneWindow, Shape, View, ViewMut, Window,
};

mod float;
mod integer;

/// Filter an image by the median with zero exterior, skipping singleton axes.
/// The call reserves the preferred selection buffer for this shape and radius.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn median_into<T: MedianSample, const D: usize>(
    src: View<T, D>,
    radius: usize,
    dst: ViewMut<T, D>,
) -> Result<()> {
    median_with_boundary_into(src, radius, Boundary::default(), dst)
}

/// Replace each sample with the median of its neighborhood, using zero outside the image and
/// skipping singleton axes.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
/// * `work` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input
///   elements. A larger preferred buffer may enable histogram selection.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn median_with_workspace_into<T: MedianSample, const D: usize>(
    src: View<T, D>,
    radius: usize,
    work: &mut [T],
    dst: ViewMut<T, D>,
) -> Result<()> {
    median_with_boundary_with_workspace_into(src, radius, Boundary::default(), work, dst)
}
/// Filter an image by the median with the selected boundary rule.
/// The call reserves the preferred selection buffer for this shape and radius.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn median_with_boundary_into<T: MedianSample, const D: usize>(
    src: View<T, D>,
    radius: usize,
    boundary: Boundary<T>,
    dst: ViewMut<T, D>,
) -> Result<()> {
    median_output_into(src, radius, boundary, dst)
}

/// Filter the image by the exact neighborhood median using the chosen boundary rule and
/// caller-provided scratch.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `work` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input
///   elements. A larger preferred buffer may enable histogram selection.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn median_with_boundary_with_workspace_into<T: MedianSample, const D: usize>(
    src: View<T, D>,
    radius: usize,
    boundary: Boundary<T>,
    work: &mut [T],
    dst: ViewMut<T, D>,
) -> Result<()> {
    median_output_with_workspace_into(src, radius, boundary, work, dst)
}
/// Select each median in the input type and convert once at the final write.
/// The call reserves the preferred selection buffer for this shape and radius.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn median_output_into<T: MedianSample, U: MedianOutput<T>, const D: usize>(
    src: View<T, D>,
    radius: usize,
    boundary: Boundary<T>,
    dst: ViewMut<U, D>,
) -> Result<()> {
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    matching(src, &dst)?;
    let n = median_preferred_scratch_len::<T>(src.shape(), radius)?;
    if n == 1 {
        return median_output_with_workspace_into(src, radius, boundary, &mut [T::default()], dst);
    }
    let mut work = crate::types::filled(n, T::default())?;
    median_output_with_workspace_into(src, radius, boundary, &mut work, dst)
}

/// Select each median in the input type and convert it once to the output type. Size scratch in
/// input elements.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `work` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input
///   elements. A larger preferred buffer may enable histogram selection.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn median_output_with_workspace_into<T: MedianSample, U: MedianOutput<T>, const D: usize>(
    src: View<T, D>,
    radius: usize,
    boundary: Boundary<T>,
    work: &mut [T],
    dst: ViewMut<U, D>,
) -> Result<()> {
    let (src, dst) = (src.spatial()?, dst.spatial()?);
    median_output_windowed_into(matching(src, &dst)?, radius, boundary, work, dst)
}

type PlaneKernel<T, U> = fn(&[&[T]], usize, Boundary<T>, &mut [U], &mut [T]);

struct Plane<'a, T> {
    src: &'a [&'a [T]],
    h: usize,
    w: usize,
    r: usize,
    b: Boundary<T>,
}
impl<'a, T: MedianSample> Plane<'a, T> {
    fn coord(&self, i: isize, n: usize) -> Option<usize> {
        if (i as usize) < n {
            Some(i as usize)
        } else {
            self.b.map(i as i128, n as u64).map(|p| p as usize)
        }
    }
    fn row(&self, k: usize, y: isize) -> &'a [T] {
        let plane = self.src[k];
        if plane.is_empty() {
            return &[];
        }
        self.coord(y, self.h)
            .map_or(&[], |j| &plane[j * self.w..(j + 1) * self.w])
    }
    fn sample(&self, row: &[T], x: isize) -> T {
        if row.is_empty() {
            return self.b.fill();
        }
        self.coord(x, self.w)
            .map_or_else(|| self.b.fill(), |i| row[i])
    }
}

/// A zero default and an in-place order statistic for a nonempty odd cube.
/// Floating-point samples use total order, including signed zeros and NaNs.
pub trait MedianSample: Copy + Default {
    // A type can specialize full XY planes. The default keeps external
    // implementors, mask samples and other scalar types on selection.
    #[doc(hidden)]
    fn plane_kernel<U: MedianOutput<Self>>(
        _radius: usize,
    ) -> Option<(usize, PlaneKernel<Self, U>)> {
        None
    }

    /// Partition the votes in place and return the middle order statistic.
    fn select_middle(cube: &mut [Self]) -> Self;
    /// Copy a radius-zero result into a same-type destination.
    fn copy_identity(src: &[Self], dst: &mut [Self]) {
        dst.copy_from_slice(src);
    }
}

macro_rules! integer_samples {
    ($($t:ty),*) => {$(
        impl MedianSample for $t {
            fn select_middle(cube: &mut [Self]) -> Self {
                *cube.select_nth_unstable(cube.len()/2).1
            }
        }
    )*};
}
integer_samples!(u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);

impl MedianSample for f32 {
    fn plane_kernel<U: MedianOutput<Self>>(r: usize) -> Option<(usize, PlaneKernel<Self, U>)> {
        match r {
            1 => Some((27, sliding_float::<U, 3, 9, 27>)),
            2 => Some((125, sliding_float::<U, 5, 25, 125>)),
            3 => Some((343, sliding_float::<U, 7, 49, 343>)),
            _ => None,
        }
    }

    fn select_middle(cube: &mut [Self]) -> Self {
        *cube
            .select_nth_unstable_by(cube.len() / 2, Self::total_cmp)
            .1
    }
}

// K samples per axis, F = K² keys per face and N = K³ per cube.
fn sliding_float<U: MedianOutput<f32>, const K: usize, const F: usize, const N: usize>(
    src: &[&[f32]],
    w: usize,
    b: Boundary<f32>,
    out: &mut [U],
    scratch: &mut [f32],
) {
    let plane = Plane {
        src,
        w,
        h: out.len() / w,
        r: K / 2,
        b,
    };
    let r = plane.r as isize;
    let mut ring = [0u32; N];
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        let rows: [_; F] = std::array::from_fn(|i| plane.row(i / K, (y + i % K) as isize - r));
        // The entire output row equals the fill if more than half the YZ rows
        // supply only exterior votes, regardless of the total-order keys.
        if rows.iter().filter(|r| !r.is_empty()).count() * 2 < F {
            row.fill_with(|| U::store(b.fill()));
            continue;
        }
        let mut previous = float::key(0.);
        for (x, dst) in row.iter_mut().enumerate() {
            float::advance::<K, F, N>(&mut ring, &rows, x, b.fill(), |i| plane.coord(i, w));
            previous = float::rank::<K, F, N>(&ring, x, previous, scratch);
            *dst = U::store(float::decode(previous));
        }
    }
}

impl MedianSample for f64 {
    fn select_middle(cube: &mut [Self]) -> Self {
        *cube
            .select_nth_unstable_by(cube.len() / 2, Self::total_cmp)
            .1
    }
}

/// Convert the selected vote only. Identity preserves mask canonicalization.
pub trait MedianOutput<T>: Sized {
    /// Convert the selected vote to destination precision.
    fn store(v: T) -> Self;
    /// Write the radius-zero result, converting each selected sample once.
    fn identity(src: &[T], dst: &mut [Self]);
}
impl<T: MedianSample> MedianOutput<T> for T {
    fn store(v: T) -> Self {
        v
    }
    fn identity(src: &[T], dst: &mut [Self]) {
        T::copy_identity(src, dst)
    }
}
macro_rules! float_output {
    ($out:ty,$($t:ty),*) => {$(
        impl MedianOutput<$t> for $out {
            fn store(v:$t)->Self {v as Self}
            fn identity(src:&[$t],dst:&mut[Self]) {
                for (d,&v) in dst.iter_mut().zip(src) {*d=v as Self;}
            }
        }
    )*};
}
float_output!(f32, u8, i8, u16, i16, u32, i32);
float_output!(f64, u8, i8, u16, i16, u32, i32);

/// Return the preferred scratch length in input elements per concurrent call.
///
/// For complete packed XY planes on three nonsingleton axes, `u8` and
/// `u16` use a selection network at radius one. At radii two and three,
/// passing at least this length enables rolling histograms. The kernel
/// may overwrite the preferred prefix, even if the buffer is larger.
/// Float32 sliding selection at radii 1–3 uses only the minimum.
/// Pass only the [minimum](median_scratch_len_for) to keep memory low.
/// The result is identical for either length. Reuse scratch without clearing.
///
/// # Arguments
///
/// * `shape` — Logical image dimensions in array order, fastest axis last.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
///
/// # Errors
///
/// Returns [ImageError::Overflow] if the support size overflows `usize`.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{Shape, median, View, ViewMut};
///
/// let src: Vec<u16> = (0..125).collect();
/// let shape = Shape::new([5, 5, 5])?;
/// let input = View::new(&src, shape)?;
/// let mut dst = [0u16; 125];
/// let n = median::median_preferred_scratch_len::<u16>(input.shape(), 2)?;
/// let mut work = vec![0u16; n];
/// let output = ViewMut::new(&mut dst, shape)?;
/// median::median_with_workspace_into(input, 2, &mut work, output)?;
/// assert_eq!((dst[62], dst[0]), (62, 0)); // true
/// # Ok(())
/// # }
/// ```
pub fn median_preferred_scratch_len<T: MedianSample>(
    shape: impl Into<Shape<3>>,
    radius: usize,
) -> Result<usize> {
    let shape = shape.into();
    let minimum = median_scratch_len_for(shape, radius)?;
    Ok(plan::<T, T>(shape, radius).map_or(minimum, |(len, _)| len))
}

fn plan<T: MedianSample, U: MedianOutput<T>>(
    shape: Shape<3>,
    radius: usize,
) -> Option<(usize, PlaneKernel<T, U>)> {
    if shape.extents().contains(&1) || !(1..=3).contains(&radius) {
        return None;
    }
    T::plane_kernel(radius)
}

// Bind at most seven physical planes, duplicating only references on
// reflection. Empty entries represent exterior votes.
fn taps<'a, T: Copy>(
    shape: Shape<3>,
    z: u64,
    r: usize,
    boundary: Boundary<T>,
    plane: impl Fn(u64) -> &'a [T],
) -> [&'a [T]; 7] {
    let mut table = [&[][..]; 7];
    for (i, p) in table[..2 * r + 1].iter_mut().enumerate() {
        if let Some(k) = boundary.map(i128::from(z) + i as i128 - r as i128, shape.extents()[0]) {
            *p = plane(k);
        }
    }
    table
}

/// Return a conservative median scratch length for a full cube when the image shape is unknown.
///
/// # Arguments
///
/// * `radius` — Half width along each of three axes, assuming none are singleton.
pub fn median_scratch_len(radius: usize) -> Result<usize> {
    radius
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_pow(3))
        .ok_or(ImageError::Overflow)
}

/// Return the minimum median scratch length in input elements, `(2 * radius + 1)^k`, where `k`
/// counts logical axes longer than one. Use the full image shape even
/// when writing a single plane. See [median_preferred_scratch_len].
///
/// # Arguments
///
/// * `shape` — Logical image dimensions in array order, fastest axis last.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
pub fn median_scratch_len_for<const D: usize>(shape: Shape<D>, radius: usize) -> Result<usize> {
    let shape = shape.spatial()?;
    let side = radius
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or(ImageError::Overflow)?;
    let axes = shape.extents().into_iter().filter(|&n| n > 1).count();
    side.checked_pow(axes as u32).ok_or(ImageError::Overflow)
}

// CPU tuning: bounded metadata for the common radii 1–5. Larger or X-fragmented
// neighborhoods can always use the general gather below.
const MAX_ROWS: usize = 11 * 11;

/// Select the middle sample of each joint neighborhood with zero exterior.
///
/// A singleton domain axis contributes one position. Exterior zeros count
/// as votes. Floating samples use total order. For half-sample reflection
/// use [median_with_boundary_windowed_into]. Supply the clipped halo and at least
/// [median_scratch_len_for] elements.
/// See [median_preferred_scratch_len] for optional histogram workspace.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
/// * `scratch` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input
///   elements. A larger preferred buffer may enable histogram selection.
/// * `dst` — Output view defining the requested global region.
pub fn median_windowed_into<T: MedianSample>(
    src: Window<T, 3>,
    radius: usize,
    scratch: &mut [T],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    median_with_boundary_windowed_into(src, radius, Boundary::default(), scratch, dst)
}

/// Compute neighborhood medians in the requested region, applying the selected boundary rule only
/// at physical edges. A global window must span any
/// axis that wraps. For streaming, the caller can supply wrapped neighbors in
/// local order and request only the center. Preserve singleton axes.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `scratch` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input
///   elements. A larger preferred buffer may enable histogram selection.
/// * `dst` — Output view defining the requested global region.
pub fn median_with_boundary_windowed_into<T: MedianSample>(
    src: Window<T, 3>,
    radius: usize,
    boundary: Boundary<T>,
    scratch: &mut [T],
    dst: ViewMut<T, 3>,
) -> Result<()> {
    median_output_windowed_into(src, radius, boundary, scratch, dst)
}

/// Select each median in the input type and convert once. Use
/// [median_scratch_len_for] or [median_preferred_scratch_len].
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
/// * `boundary` — Extension rule at a physical image edge. Interior chunk seams require real
///   input samples.
/// * `scratch` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input
///   elements. A larger preferred buffer may enable histogram selection.
/// * `dst` — Output view defining the requested global region.
pub fn median_output_windowed_into<T: MedianSample, U: MedianOutput<T>>(
    src: Window<T, 3>,
    radius: usize,
    boundary: Boundary<T>,
    scratch: &mut [T],
    mut dst: ViewMut<U, 3>,
) -> Result<()> {
    let n = median_scratch_len_for(src.shape(), radius)?;
    if scratch.len() < n {
        return Err(ImageError::Workspace);
    }
    let radii = radii(src.shape(), radius);
    let output = dst.region();
    let support = src.require_boundary(output, radii, boundary)?;
    let shape = src.shape().extents();
    if let Some((len, apply)) = plan::<T, U>(src.shape(), radius)
        .filter(|(len, _)| *len <= scratch.len() && output.shape().extents()[1..] == shape[1..])
    {
        if let Some(out) = dst.dense_data_mut() {
            if let Some(plane) = src.full_planes(support) {
                let width = shape[2] as usize;
                let area = width * shape[1] as usize;
                for (z, target) in
                    (output.origin()[0]..output.end()[0]).zip(out.chunks_exact_mut(area))
                {
                    let table = taps(src.shape(), z, radius, boundary, &plane);
                    apply(
                        &table[..2 * radius + 1],
                        width,
                        boundary,
                        target,
                        &mut scratch[..len],
                    );
                }
                return Ok(());
            }
        }
    }
    let buf = &mut scratch[..n];
    median_rows(
        src.shape(),
        support,
        radii,
        boundary,
        |p| src.span(p),
        dst,
        buf,
    );
    Ok(())
}

fn radii(shape: Shape<3>, radius: usize) -> [u64; 3] {
    shape
        .extents()
        .map(|n| if n == 1 { 0 } else { radius as u64 })
}

/// Filter one XY plane by the median of its spatial neighborhoods, using zero beyond the volume.
/// Cover at least the clipped
/// Z interval in ascending order, with `height * width` samples per plane.
/// Use the global shape and Z coordinate even with independently allocated
/// inputs. No state persists across output planes.
/// The source can be a checked descriptor table of arbitrary feasible depth.
/// Pass only the active scratch prefix. A buffer at least as large as
/// [median_preferred_scratch_len] permits using that entire prefix.
/// Pass a complete, contiguous zero-origin YX destination for the chosen Z.
///
/// # Arguments
///
/// * `src` — Borrowed planes covering the clipped support at z.
/// * `z` — Global zero-based index of the output plane.
/// * `radius` — Half width in samples. A singleton axis always contributes only its center.
/// * `scratch` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input
///   elements. A larger preferred buffer may enable histogram selection.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn median_plane_into<T: MedianSample>(
    src: PlaneWindow<'_, T, impl AsRef<[T]>>,
    z: usize,
    radius: usize,
    scratch: &mut [T],
    dst: ViewMut<T, 2>,
) -> Result<()> {
    let shape = src.shape();
    let z = z as u64;
    let [_, h, w] = shape.extents();
    let n = median_scratch_len_for(shape, radius)?;
    if scratch.len() < n {
        return Err(ImageError::Workspace);
    }
    let radii = radii(shape, radius);
    let dst = dst.packed_for(Shape::new([h, w])?)?;
    let mut out = ViewMut::new(dst, Shape::new([1, h, w])?)?.at([z, 0, 0])?;
    let support = out.region().expand(crate::Halo::new(radii, radii), shape)?;
    let first = support.origin()[0];
    let planes = src.require(first as usize..support.end()[0] as usize)?;
    if let Some((len, apply)) = plan::<T, T>(shape, radius).filter(|(len, _)| *len <= scratch.len())
    {
        let table = taps(shape, z, radius, Boundary::default(), |k| {
            planes[(k - first) as usize].as_ref()
        });
        apply(
            &table[..2 * radius + 1],
            w as usize,
            Boundary::default(),
            out.dense_data_mut().unwrap(),
            &mut scratch[..len],
        );
        return Ok(());
    }
    let buf = &mut scratch[..n];
    median_rows(
        shape,
        support,
        radii,
        Boundary::default(),
        |[k, y, x]| {
            let start = (y * w + x) as usize;
            &planes[(k - first) as usize].as_ref()[start..((y + 1) * w) as usize]
        },
        out,
        buf,
    );
    Ok(())
}

fn median_rows<'a, T: MedianSample + 'a, U: MedianOutput<T>>(
    shape: Shape<3>,
    support: crate::Region<3>,
    radii: [u64; 3],
    boundary: Boundary<T>,
    row_at: impl Fn([u64; 3]) -> &'a [T],
    mut dst: ViewMut<U, 3>,
    buf: &mut [T],
) {
    let n = buf.len();
    let [rz, ry, rx] = radii;
    let [depth, height, width] = shape.extents();
    let left = support.origin()[2];
    let span = support.end()[2] - left;
    let side = 2 * rx as usize + 1;
    let full_count = n / side;
    let mut rows = [&[][..]; MAX_ROWS];
    for [z, y, x] in dst.region().rows() {
        let out = dst.row_mut([z, y, x]);
        let zs = z.saturating_sub(rz)..(z + 1).saturating_add(rz).min(depth);
        let ys = y.saturating_sub(ry)..(y + 1).saturating_add(ry).min(height);
        let count = ((zs.end - zs.start) * (ys.end - ys.start)) as usize;
        // CPU tuning: map Y/Z only once per output row. Retain repeated
        // owners for reflected or periodic votes. Zero fill needs only the
        // real rows, since copy_rows appends the remaining constant votes.
        if boundary.uses_fill() && count <= full_count / 2 {
            out.fill_with(|| U::store(boundary.fill()));
            continue;
        }
        let mapped = !boundary.uses_fill() && count != full_count;
        let needed = if mapped { full_count } else { count };
        if needed <= MAX_ROWS {
            let mut used = 0;
            let mut push = |k, i| {
                let row = row_at([k, i, left]);
                if (row.len() as u64) < span {
                    return false;
                }
                rows[used] = row;
                used += 1;
                true
            };
            let complete = if mapped {
                let positions = |c: u64, r: u64, len| {
                    (c as i128 - r as i128..=c as i128 + r as i128)
                        .map(move |v| boundary.map(v, len).unwrap())
                };
                positions(z, rz, depth).all(|k| positions(y, ry, height).all(|i| push(k, i)))
            } else {
                zs.clone().all(|k| ys.clone().all(|i| push(k, i)))
            };
            if complete {
                let rows = &rows[..used];
                if n == 1 {
                    U::identity(&rows[0][..out.len()], out);
                    continue;
                }
                // Clip the two physical edge bands to this output interval.
                // A short row may have no interior at all.
                let lo = rx.saturating_sub(x).min(out.len() as u64) as usize;
                let hi = width
                    .saturating_sub(rx)
                    .saturating_sub(x)
                    .min(out.len() as u64) as usize;
                let hi = hi.max(lo);
                for j in (0..lo).chain(hi..out.len()) {
                    let center = x + j as u64;
                    if boundary.uses_fill() {
                        let first = center.saturating_sub(rx);
                        let end = (center + 1).saturating_add(rx).min(width);
                        copy_rows(
                            rows,
                            (first - left) as usize,
                            (end - first) as usize,
                            buf,
                            boundary.fill(),
                        );
                        out[j] = U::store(T::select_middle(buf));
                    } else {
                        out[j] = U::store(mapped_votes(
                            boundary,
                            shape,
                            &row_at,
                            [z, y, center],
                            radii,
                            buf,
                        ));
                    }
                }
                if lo < hi {
                    let start = (x + lo as u64 - rx - left) as usize;
                    // Keep the fixed copy widths visible to the compiler.
                    for (j, pixel) in out[lo..hi].iter_mut().enumerate() {
                        match side {
                            3 => copy_rows(rows, start + j, 3, buf, boundary.fill()),
                            5 => copy_rows(rows, start + j, 5, buf, boundary.fill()),
                            7 => copy_rows(rows, start + j, 7, buf, boundary.fill()),
                            _ => copy_rows(rows, start + j, side, buf, boundary.fill()),
                        }
                        *pixel = U::store(T::select_middle(buf));
                    }
                }
                continue;
            }
        }
        // A row may cross multiple owners. Only the physical exterior votes
        // zero. Appending these votes preserves the order statistic.
        for (j, pixel) in out.iter_mut().enumerate() {
            let center = x + j as u64;
            let first = center.saturating_sub(rx);
            let end = (center + 1).saturating_add(rx).min(width);
            if !boundary.uses_fill() && (end - first) as usize * count != n {
                *pixel = U::store(mapped_votes(
                    boundary,
                    shape,
                    &row_at,
                    [z, y, center],
                    radii,
                    buf,
                ));
                continue;
            }
            let mut used = 0;
            for k in zs.clone() {
                for i in ys.clone() {
                    let mut l = first;
                    while l < end {
                        let s = row_at([k, i, l]);
                        let len = s.len().min((end - l) as usize);
                        buf[used..used + len].copy_from_slice(&s[..len]);
                        used += len;
                        l += len as u64;
                    }
                }
            }
            buf[used..].fill(boundary.fill());
            *pixel = U::store(T::select_middle(buf));
        }
    }
}

#[inline(always)]
fn copy_rows<T: MedianSample>(rows: &[&[T]], start: usize, len: usize, buf: &mut [T], fill: T) {
    let (active, pad) = buf.split_at_mut(rows.len() * len);
    for (row, dst) in rows.iter().zip(active.chunks_exact_mut(len)) {
        dst.copy_from_slice(&row[start..start + len]);
    }
    pad.fill(fill);
}

// Only the boundary fringe takes this path. Resolve contiguous X runs
// once per owner, retaining reflected duplicates as separate votes.
fn mapped_votes<'a, T: MedianSample + 'a>(
    boundary: Boundary<T>,
    shape: Shape<3>,
    row_at: &impl Fn([u64; 3]) -> &'a [T],
    [z, y, x]: [u64; 3],
    [rz, ry, rx]: [u64; 3],
    buf: &mut [T],
) -> T {
    let [d, h, w] = shape.extents();
    let mapped = |i, len| boundary.map(i, len).unwrap();
    let offsets = |p: u64, r: u64| i128::from(p) - i128::from(r)..=i128::from(p) + i128::from(r);
    let mut used = 0;
    for k in offsets(z, rz) {
        let sz = mapped(k, d);
        for j in offsets(y, ry) {
            let sy = mapped(j, h);
            let mut i = i128::from(x) - i128::from(rx);
            let end = i128::from(x) + i128::from(rx) + 1;
            while i < end {
                let row = row_at([sz, sy, mapped(i, w)]);
                let len = if (0..i128::from(w)).contains(&i) {
                    row.len().min((end - i) as usize)
                } else {
                    1
                };
                buf[used..used + len].copy_from_slice(&row[..len]);
                used += len;
                i += len as i128;
            }
        }
    }
    T::select_middle(buf)
}
