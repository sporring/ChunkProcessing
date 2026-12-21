//! Odd median on the nonsingleton axes of a logical volume. Only the caller's selection buffer is reordered.
use crate::{region::Result, Boundary, ImageError, ImageViewMut, Shape, Window};

/// A zero default and an in-place order statistic for a nonempty odd cube.
/// Floating-point samples use total order, including signed zeros and NaNs.
pub trait MedianSample: Copy + Default {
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
integer_samples!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);

impl MedianSample for f32 {
    fn select_middle(cube: &mut [Self]) -> Self {
        *cube
            .select_nth_unstable_by(cube.len() / 2, Self::total_cmp)
            .1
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

/// Conservative cube size when the logical domain is unknown.
pub fn median_scratch_len(radius: usize) -> Result<usize> {
    radius
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_pow(3))
        .ok_or(ImageError::Overflow)
}

/// Exact typed scratch, independent of the local window and output size.
pub fn median_scratch_len_for(shape: Shape<3>, radius: usize) -> Result<usize> {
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

/// Compute a 3D median for exactly the requested output box. Supply the
/// clipped halo and median_scratch_len_for(src.shape(), radius) elements.
pub fn median_into<T: MedianSample>(
    src: Window<T, 3>,
    radius: usize,
    dst: ImageViewMut<T, 3>,
    scratch: &mut [T],
) -> Result<()> {
    median_with_boundary_into(src, radius, Boundary::Zero, dst, scratch)
}

/// Reflect or zero-extend only at the physical boundary.
pub fn median_with_boundary_into<T: MedianSample>(
    src: Window<T, 3>,
    radius: usize,
    boundary: Boundary,
    dst: ImageViewMut<T, 3>,
    scratch: &mut [T],
) -> Result<()> {
    median_output_into(src, radius, boundary, dst, scratch)
}

/// Select each median in the input type and convert once. Size scratch with [median_scratch_len_for].
pub fn median_output_into<T: MedianSample, U: MedianOutput<T>>(
    src: Window<T, 3>,
    radius: usize,
    boundary: Boundary,
    dst: ImageViewMut<U, 3>,
    scratch: &mut [T],
) -> Result<()> {
    let n = median_scratch_len_for(src.shape(), radius)?;
    let buf = scratch.get_mut(..n).ok_or(ImageError::Workspace)?;
    let radii = radii(src.shape(), radius);
    let support = src.require(dst.region(), radii)?;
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

/// Zero exterior on a full XY plane. Supply exactly the clipped Z interval.
/// The source can be a checked descriptor table of arbitrary feasible depth.
pub fn median_plane_into<T: MedianSample>(
    shape: Shape<3>,
    z: u64,
    planes: &[impl AsRef<[T]>],
    radius: usize,
    dst: &mut [T],
    scratch: &mut [T],
) -> Result<()> {
    let [_, h, w] = shape.extents();
    let n = median_scratch_len_for(shape, radius)?;
    let buf = scratch.get_mut(..n).ok_or(ImageError::Workspace)?;
    let radii = radii(shape, radius);
    let area = Shape::new([h, w])?.elements()?;
    if dst.len() != area {
        return Err(ImageError::Buffer);
    }
    let out = ImageViewMut::new(dst, [1, h, w])?.at([z, 0, 0])?;
    let support = out.region().expand(crate::Halo::new(radii, radii), shape)?;
    let first = support.origin()[0];
    if planes.len() as u64 != support.end()[0] - first
        || planes.iter().any(|p| p.as_ref().len() != area)
    {
        return Err(ImageError::Window);
    }
    median_rows(
        shape,
        support,
        radii,
        Boundary::Zero,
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
    boundary: Boundary,
    row_at: impl Fn([u64; 3]) -> &'a [T],
    mut dst: ImageViewMut<U, 3>,
    buf: &mut [T],
) {
    let n = buf.len();
    let [rz, ry, rx] = radii;
    let [depth, height, width] = shape.extents();
    let left = support.origin()[2];
    let span = support.end()[2] - left;
    let mut rows = [&[][..]; MAX_ROWS];
    for [z, y, x] in dst.region().rows() {
        let out = dst.row_mut([z, y, x]);
        let zs = z.saturating_sub(rz)..(z + 1).saturating_add(rz).min(depth);
        let ys = y.saturating_sub(ry)..(y + 1).saturating_add(ry).min(height);
        let count = ((zs.end - zs.start) * (ys.end - ys.start)) as usize;
        if count <= MAX_ROWS {
            let mut used = 0;
            'gather: for k in zs.clone() {
                for i in ys.clone() {
                    let row = row_at([k, i, left]);
                    if (row.len() as u64) < span {
                        break 'gather;
                    }
                    rows[used] = row;
                    used += 1;
                }
            }
            if used == count {
                let rows = &rows[..count];
                if n == 1 {
                    U::identity(&rows[0][..out.len()], out);
                    continue;
                }
                for (j, pixel) in out.iter_mut().enumerate() {
                    let center = x + j as u64;
                    let first = center.saturating_sub(rx);
                    let end = (center + 1).saturating_add(rx).min(width);
                    let start = (first - left) as usize;
                    let len = (end - first) as usize;
                    if boundary == Boundary::Reflect && len * count != n {
                        *pixel = U::store(reflected(shape, &row_at, [z, y, center], radii, buf));
                        continue;
                    }
                    // Keep the small common row copies visible to the compiler.
                    match len {
                        3 => copy_rows(rows, start, 3, buf),
                        5 => copy_rows(rows, start, 5, buf),
                        7 => copy_rows(rows, start, 7, buf),
                        _ => copy_rows(rows, start, len, buf),
                    }
                    *pixel = U::store(T::select_middle(buf));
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
            if boundary == Boundary::Reflect && (end - first) as usize * count != n {
                *pixel = U::store(reflected(shape, &row_at, [z, y, center], radii, buf));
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
            buf[used..].fill(T::default());
            *pixel = U::store(T::select_middle(buf));
        }
    }
}

#[inline(always)]
fn copy_rows<T: MedianSample>(rows: &[&[T]], start: usize, len: usize, buf: &mut [T]) {
    let (active, pad) = buf.split_at_mut(rows.len() * len);
    for (row, dst) in rows.iter().zip(active.chunks_exact_mut(len)) {
        dst.copy_from_slice(&row[start..start + len]);
    }
    pad.fill(T::default());
}

// Only the boundary fringe takes this path. Resolve contiguous X runs
// once per owner, retaining reflected duplicates as separate votes.
fn reflected<'a, T: MedianSample + 'a>(
    shape: Shape<3>,
    row_at: &impl Fn([u64; 3]) -> &'a [T],
    [z, y, x]: [u64; 3],
    [rz, ry, rx]: [u64; 3],
    buf: &mut [T],
) -> T {
    let [d, h, w] = shape.extents();
    let reflect = |i, len| Boundary::Reflect.map(i, len).unwrap();
    let offsets = |p: u64, r: u64| i128::from(p) - i128::from(r)..=i128::from(p) + i128::from(r);
    let mut used = 0;
    for k in offsets(z, rz) {
        let sz = reflect(k, d);
        for j in offsets(y, ry) {
            let sy = reflect(j, h);
            let mut i = i128::from(x) - i128::from(rx);
            let end = i128::from(x) + i128::from(rx) + 1;
            while i < end {
                let row = row_at([sz, sy, reflect(i, w)]);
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
