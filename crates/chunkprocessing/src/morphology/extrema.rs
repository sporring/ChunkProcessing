//! Reflected radius-one minimum and maximum on selected axes.
use crate::{
    region::Result, view::matching, OrderedSample, RankOutput, Region, View, ViewMut, Window,
};
use std::array::from_fn;

/// Replace each sample with the lowest value within one step along the selected axes, reflecting
/// at the edges.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the
///   center coordinate.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn minimum_into<const D: usize, T: OrderedSample>(
    src: View<T, D>,
    axes: [bool; D],
    dst: ViewMut<T, D>,
) -> Result<()> {
    extrema_output_into::<D, true, _, _>(src, axes, dst)
}
/// Replace each sample with the highest value within one step along the selected axes, reflecting
/// at the edges.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the
///   center coordinate.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn maximum_into<const D: usize, T: OrderedSample>(
    src: View<T, D>,
    axes: [bool; D],
    dst: ViewMut<T, D>,
) -> Result<()> {
    extrema_output_into::<D, false, _, _>(src, axes, dst)
}
/// Find the local minimum or maximum within one sample along each selected axis. Set `MIN` to
/// select the minimum.
///
/// # Arguments
///
/// * `src` — Complete input view in logical array order. The last axis is X.
/// * `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the
///   center coordinate.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn extrema_output_into<const D: usize, const MIN: bool, T: OrderedSample, U: RankOutput<T>>(
    src: View<T, D>,
    axes: [bool; D],
    dst: ViewMut<U, D>,
) -> Result<()> {
    extrema_output_windowed_into::<D, MIN, _, _>(matching(src, &dst)?, axes, dst)
}

/// Find the local maximum within one sample along the selected axes in the requested region. At
/// this radius the reflected sample is
/// the edge itself, so ignoring its duplicate preserves the exact maximum.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the
///   center coordinate.
/// * `dst` — Output view defining the requested global region.
///
/// # Errors
///
/// Returns [crate::ImageError::Coverage] if the window omits required interior
/// neighbors. Physical edges are determined by [Window::shape].
///
/// # Examples
///
/// ```
/// use chunkprocessing::{Shape, maximum_windowed_into, ImageError, ViewMut, Window};
/// # fn main() -> Result<(), ImageError> {
/// let shape = Shape::new([2, 3])?;
/// let input = Window::whole(&[1u16, 2, 8, 3, 5, 1], shape)?;
/// let mut dst = [0; 6];
/// maximum_windowed_into(input, [false, true], ViewMut::new(&mut dst, shape)?)?;
/// assert_eq!(dst, [2, 8, 8, 5, 5, 5]); // true
/// # Ok(())
/// # }
/// ```
pub fn maximum_windowed_into<const D: usize, T: OrderedSample>(
    src: Window<T, D>,
    axes: [bool; D],
    dst: ViewMut<T, D>,
) -> Result<()> {
    extrema_output_windowed_into::<D, false, T, T>(src, axes, dst)
}

/// Find the local minimum within one sample along the selected axes, reflecting only at physical
/// image boundaries.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the
///   center coordinate.
/// * `dst` — Output view defining the requested global region.
pub fn minimum_windowed_into<const D: usize, T: OrderedSample>(
    src: Window<T, D>,
    axes: [bool; D],
    dst: ViewMut<T, D>,
) -> Result<()> {
    extrema_output_windowed_into::<D, true, T, T>(src, axes, dst)
}

/// Find local extrema in the requested region, using lossless storage in the destination until
/// the last reduction.
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the
///   center coordinate.
/// * `dst` — Output view defining the requested global region.
pub fn extrema_output_windowed_into<
    const D: usize,
    const MIN: bool,
    T: OrderedSample,
    U: RankOutput<T>,
>(
    src: Window<T, D>,
    axes: [bool; D],
    mut dst: ViewMut<U, D>,
) -> Result<()> {
    let radius = axes.map(u64::from);
    let region = dst.region();
    src.require(region, radius)?;
    let shape = src.shape().extents();
    let x = D - 1;
    // Slabs and regular grids have identical X partitions on every row.
    let full_rows = region.start[x] == 0
        && region.end[x] == shape[x]
        && src.view_at(region.start).region().end[x] == shape[x];
    // CPU tuning: keep the original Windows build after the repeatable
    // Ryzen three-tap loss. See notes/CPU.md for the placement study.
    // Dispatch once for full-width 3D UInt16 maximum. Among
    // 16-bit samples only the unsigned type has zero as its least value.
    cpu_kernel!(
        with_avx2,
        cfg!(any(
            feature = "x86-maximum-trial",
            all(
                feature = "x86-image-defaults",
                any(target_os = "linux", target_os = "macos")
            )
        )) && !MIN
            && D == 3
            && full_rows
            && size_of::<T>() == 2
            && size_of::<U>() == 2
            && !T::LEAST.nonzero(),
        // CPU tuning (notes/CPU.md): a leading-axis slab owns every transverse row at a
        // given coordinate. Resolve its radius-one support once per plane.
        match (src.leading_slabs(), src.singleton_view()) {
            (Some(views), _) if D >= 3 && full_rows => {
                let mut index = views.partition_point(|v| v.region().end[0] <= region.start[0]);
                for z in region.start[0]..region.end[0] {
                    // Consecutive planes can cross at most one owner boundary.
                    if z == views[index].region().end[0] {
                        index += 1;
                    }
                    let center = &views[index];
                    let mut owners = [center; 3];
                    // Coverage was checked above, so any required adjacent
                    // owner exists. Other neighbors stay in the center slab.
                    if axes[0] && z > 0 && z == center.region().start[0] {
                        owners[0] = &views[index - 1];
                    }
                    if axes[0] && z + 1 < shape[0] && z + 1 == center.region().end[0] {
                        owners[2] = &views[index + 1];
                    }
                    let mut plane = region;
                    plane.start[0] = z;
                    plane.end[0] = z + 1;
                    extrema_rows::<D, MIN, _, _>(&src, plane, axes, &mut dst, true, |q| {
                        owners[(q[0] + 1 - z) as usize].row(q)
                    });
                }
            }
            (_, Some(view)) if full_rows => {
                extrema_rows::<D, MIN, _, _>(&src, region, axes, &mut dst, true, |q| view.row(q))
            }
            _ => extrema_rows::<D, MIN, _, _>(&src, region, axes, &mut dst, full_rows, |q| src
                .span(q)),
        }
    );
    Ok(())
}

#[cfg_attr(
    all(
        target_arch = "x86_64",
        any(
            feature = "x86-maximum-trial",
            all(
                feature = "x86-image-defaults",
                any(target_os = "linux", target_os = "macos")
            )
        )
    ),
    inline(always)
)]
fn extrema_rows<'a, const D: usize, const MIN: bool, T: OrderedSample + 'a, U: RankOutput<T>>(
    src: &Window<'a, T, D>,
    region: Region<D>,
    axes: [bool; D],
    dst: &mut ViewMut<U, D>,
    full_rows: bool,
    row: impl Fn([u64; D]) -> &'a [T],
) {
    let shape = src.shape().extents();
    let radius = axes.map(u64::from);
    let x = D - 1;
    let combine = |a: T, b: T| {
        if MIN {
            a.lower(b)
        } else {
            a.higher(b)
        }
    };
    for p in region.rows() {
        let out = dst.row_mut(p);
        let identity = if MIN { T::GREATEST } else { T::LEAST };
        let rows = Region {
            start: from_fn(|i| {
                if i == x {
                    p[i]
                } else {
                    p[i].saturating_sub(radius[i])
                }
            }),
            end: from_fn(|i| (p[i] + 1).saturating_add(radius[i]).min(shape[i])),
        };
        let mut left = identity;
        let mut right = identity;
        if full_rows {
            // CPU tuning (notes/CPU.md): grouping is independent of the X-last
            // reduction. Compare with one row per iteration on each target.
            // Combine three neighbors per destination load/store. Repeating
            // the last available row in a short group preserves the maximum.
            // The center is always present. Initialize from the first
            // group directly, without filling or loading a neutral row.
            let mut lines = rows.rows().map(&row);
            let a = lines.next().expect("nonempty output row support");
            let b = lines.next().unwrap_or(a);
            let c = lines.next().unwrap_or(b);
            for (((dst, &a), &b), &c) in out.iter_mut().zip(a).zip(b).zip(c) {
                *dst = U::save(combine(a, combine(b, c)));
            }
            while let Some(a) = lines.next() {
                let b = lines.next().unwrap_or(a);
                let c = lines.next().unwrap_or(b);
                for (((dst, &a), &b), &c) in out.iter_mut().zip(a).zip(b).zip(c) {
                    *dst = U::save(combine(combine(dst.load(), a), combine(b, c)));
                }
            }
        } else {
            out.fill(U::save(identity));
            for mut q in rows.rows() {
                // First reduce across the other axes, including the two X
                // neighbors outside a partial output. Never pad at a cell edge.
                src.visit_shifted(q, 0, out, |s, d| {
                    for (to, &v) in d.iter_mut().zip(s) {
                        *to = U::save(combine(to.load(), v))
                    }
                });
                if axes[x] && p[x] > 0 {
                    q[x] = p[x] - 1;
                    left = combine(left, src.span(q)[0]);
                }
                if axes[x] && region.end[x] < shape[x] {
                    q[x] = region.end[x];
                    right = combine(right, src.span(q)[0]);
                }
            }
        }
        if axes[x] {
            // CPU tuning (notes/CPU.md): this in-place loop vectorized on M1.
            // Carry the original left neighbor across vector tails and keep
            // the real halo on each side while overwriting the row.
            let last = out.len() - 1;
            for i in 0..last {
                let center = out[i].load();
                out[i] = U::finish(combine(combine(left, center), out[i + 1].load()));
                left = center;
            }
            out[last] = U::finish(combine(combine(left, out[last].load()), right));
        } else {
            for v in out {
                *v = U::finish(v.load());
            }
        }
    }
}
