use super::labeling_slabs::slab_parent_len;
use crate::{
    region::Result,
    view::{matching, whole},
    ImageError, OrderedSample, Region, Shape, View, ViewMut, Window,
};

/// Count and label foreground components with four neighbors in 2D and six in 3D.
/// The temporary parent table holds ceil(N/2) + 1 UInt32 entries for N pixels.
///
/// # Arguments
///
/// * `src` — Complete mask. Zero is background and nonzero is foreground.
/// * `dst` — Writable view of the target shape, with one result per output position.
///
/// ```
/// use chunkprocessing::{Shape, morphology, View, ViewMut};
/// let shape = Shape::new([1, 2, 2])?;
/// let src = View::new(&[1, 0, 0, 1], shape)?;
/// let mut labels = [0; 4];
/// let n = morphology::connected_components_into(src, ViewMut::new(&mut labels,shape)?)?;
/// assert_eq!((n,labels),(2,[1,0,0,2])); // true
/// # Ok::<(),chunkprocessing::ImageError>(())
/// ```
#[inline]
pub fn connected_components_into<const D: usize>(
    src: View<u8, D>,
    dst: ViewMut<u32, D>,
) -> Result<u32> {
    Ok(label_into(src, 1, dst)? as u32)
}

/// Label four-connected pixels or six-connected voxels with a reusable parent table.
///
/// # Arguments
///
/// * `src` — Complete mask. Zero is background and nonzero is foreground.
/// * `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn connected_components_with_workspace_into<const D: usize>(
    src: View<u8, D>,
    parents: &mut [u32],
    dst: ViewMut<u32, D>,
) -> Result<u32> {
    connected_components_windowed_into(whole(src, &dst)?, parents, dst)
}
/// Label nonzero samples with the requested connectivity and return the component count.
/// The temporary parent table holds ceil(N/2) + 1 entries of the output type.
///
/// # Arguments
///
/// * `src` — Complete mask. Zero is background and nonzero is foreground.
/// * `connectivity` — In 2D, 1 or 2 selects four or eight neighbors. In 3D, 1, 2 or 3 selects 6, 18 or 26 neighbors.
/// * `dst` — Writable view of the target shape, with one result per output position.
#[inline]
pub fn label_into<T: OrderedSample, L: Label, const D: usize>(
    src: View<T, D>,
    connectivity: u8,
    dst: ViewMut<L, D>,
) -> Result<usize> {
    whole(src, &dst)?;
    dst.check_packed(src.shape())?;
    if !(1..=D).contains(&usize::from(connectivity)) {
        return Err(ImageError::Kernel);
    }
    let mut parents = crate::types::filled(
        slab_parent_len::<L>(src.shape().spatial()?)?,
        L::checked(0).ok_or(ImageError::Overflow)?,
    )?;
    label_with_workspace_into(src, connectivity, &mut parents, dst)
}

/// Label nonzero samples using the chosen connectivity. Reserve ceil(N/2)+1 parents.
///
/// # Arguments
///
/// * `src` — Complete mask. Zero is background and nonzero is foreground.
/// * `connectivity` — In 2D, 1 or 2 selects four or eight neighbors. In 3D, 1, 2 or 3 selects 6, 18 or 26 neighbors.
/// * `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
/// * `dst` — Writable view of the target shape, with one result per output position.
pub fn label_with_workspace_into<T: OrderedSample, L: Label, const D: usize>(
    src: View<T, D>,
    connectivity: u8,
    parents: &mut [L],
    dst: ViewMut<L, D>,
) -> Result<usize> {
    label_windowed_into(whole(src, &dst)?, connectivity, parents, dst)
}
/// Return the parent entry count for a complete plane or volume, including background.
///
/// # Arguments
///
/// * `shape` — Logical image dimensions in array order, fastest axis last.
pub fn label_workspace_len<const D: usize>(shape: Shape<D>) -> Result<usize> {
    slab_parent_len::<u32>(shape.spatial()?)
}

fn root<L: Label>(parents: &mut [L], mut x: usize) -> usize {
    while parents[x].index() != x {
        let next = parents[x].index();
        parents[x] = parents[next];
        x = next;
    }
    x
}

/// Unsigned storage for provisional and compact IDs.
pub trait Label: Copy {
    /// Convert a stored label to a table index.
    fn index(self) -> usize;
    /// Represent the given index if it fits in this label type.
    fn checked(id: usize) -> Option<Self>;
}
impl Label for u32 {
    fn index(self) -> usize {
        self as usize
    }
    fn checked(id: usize) -> Option<Self> {
        id.try_into().ok()
    }
}
impl Label for u64 {
    fn index(self) -> usize {
        // An unaddressable external ID must fail the table bounds check.
        self.try_into().unwrap_or(usize::MAX)
    }
    fn checked(id: usize) -> Option<Self> {
        id.try_into().ok()
    }
}
impl Label for usize {
    fn index(self) -> usize {
        self
    }
    fn checked(id: usize) -> Option<Self> {
        Some(id)
    }
}

/// Label four-connected pixels or six-connected voxels across a complete borrowed domain.
///
/// # Arguments
///
/// * `src` — Complete logical domain. All owners must be present.
/// * `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
/// * `dst` — Contiguous, zero-origin labels covering the complete domain. Zero is background.
pub fn connected_components_windowed_into<const D: usize>(
    src: Window<u8, D>,
    parents: &mut [u32],
    dst: ViewMut<u32, D>,
) -> Result<u32> {
    Ok(label_windowed_into(src, 1, parents, dst)? as u32)
}

/// Label foreground components across chunk boundaries with the chosen connectivity.
/// Supply the entire domain, a parent table and a contiguous, zero-origin
/// output view. The window may span multiple independent owners.
///
/// # Arguments
///
/// * `src` — Complete logical domain. All owners must be present.
/// * `connectivity` — In 2D, 1 or 2 selects four or eight neighbors. In 3D, 1, 2 or 3 selects 6, 18 or 26 neighbors.
/// * `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
/// * `dst` — Contiguous, zero-origin labels covering the complete domain. Zero is background.
pub fn label_windowed_into<T: crate::OrderedSample, L: Label, const D: usize>(
    src: Window<T, D>,
    connectivity: u8,
    parents: &mut [L],
    dst: ViewMut<L, D>,
) -> Result<usize> {
    let labels = dst.packed_for(src.shape())?;
    match connectivity {
        1 => label::<_, _, D, 1>(src, false, labels, parents),
        2 => label::<_, _, D, 2>(src, false, labels, parents),
        3 if D == 3 => label::<_, _, D, 3>(src, false, labels, parents),
        _ => Err(ImageError::Kernel),
    }
}

fn label<T: crate::OrderedSample, L: Label, const D: usize, const K: u8>(
    src: Window<T, D>,
    invert: bool,
    labels: &mut [L],
    parents: &mut [L],
) -> Result<usize> {
    let shape = src.shape();
    let n = shape.elements()?;
    if labels.len() != n {
        return Err(ImageError::Buffer);
    }
    let limit = n.div_ceil(2);
    L::checked(limit).ok_or(ImageError::Overflow)?;
    if parents.len() <= limit {
        return Err(ImageError::Workspace);
    }
    let domain = Region::new([0; D], shape)?;
    src.require(domain, [0; D])?;
    let [_, h, w] = shape.spatial()?.extents().map(|v| v as usize);
    let mut next = 0;
    for mut pos in domain.rows() {
        let [z, y, _] = crate::region::spatial(pos, 0)?;
        let mut x = 0;
        while x < w {
            pos[D - 1] = x as u64;
            for &value in src.span(pos) {
                let i = (z as usize * h + y as usize) * w + x;
                let mut id = 0;
                if value.nonzero() != invert {
                    // Only inspect earlier samples. Each union keeps the first root.
                    let mut join = |j: usize| {
                        let l = labels[j].index();
                        if l == 0 || l == id {
                            return;
                        }
                        let r = root(parents, l);
                        if id == 0 {
                            id = r;
                        } else if id != r {
                            parents[id.max(r)] = L::checked(id.min(r)).unwrap();
                            id = id.min(r);
                        }
                    };
                    if x > 0 {
                        join(i - 1);
                    }
                    let mut row = |j: usize, edges: bool| {
                        join(j);
                        if edges && x > 0 {
                            join(j - 1);
                        }
                        if edges && x + 1 < w {
                            join(j + 1);
                        }
                    };
                    if y > 0 {
                        row(i - w, K >= 2);
                    }
                    if z > 0 {
                        let above = i - w * h;
                        row(above, K >= 2);
                        if K >= 2 && y > 0 {
                            row(above - w, K == 3);
                        }
                        if K >= 2 && y + 1 < h as u64 {
                            row(above + w, K == 3);
                        }
                    }
                    if id == 0 {
                        next += 1;
                        id = next;
                        parents[id] = L::checked(id).unwrap();
                    }
                }
                labels[i] = L::checked(id).unwrap();
                x += 1;
            }
        }
    }
    // Smaller labels always win, so every parent is already compacted
    // when the increasing scan reaches its child.
    let mut count = 0;
    parents[0] = L::checked(0).unwrap();
    for i in 1..=next {
        let p = parents[i].index();
        parents[i] = if p == i {
            count += 1;
            L::checked(count).unwrap()
        } else {
            parents[p]
        };
    }
    for l in labels {
        *l = parents[l.index()];
    }
    Ok(count)
}

/// Find the smallest axis-aligned box containing every sample of each positive label.
///
/// Coordinates follow the input axes, such as YX for a plane and ZYX for
/// a volume. Rust infers the number of axes (one through four) from the
/// view and output rows. Singleton axes are preserved.
///
/// * `labels` — Contiguous, zero-origin image. Ignore nonpositive labels
///   and labels larger than the number of requested rows.
/// * `starts` — Inclusive lower coordinates for label `i + 1` in row `i`.
/// * `stops` — Exclusive upper coordinates in the same order.
/// * `present` — One byte per row. An observed label sets it to one.
///   Missing labels leave zero in all three tables.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{morphology::bounding_boxes_into, Shape, View};
/// let labels = View::new(&[0, 0, 1, 0, 1, 1], Shape::new([2, 3])?)?;
/// let mut starts = [[0; 2]];
/// let mut stops = [[0; 2]];
/// let mut present = [0];
/// bounding_boxes_into(labels, &mut starts, &mut stops, &mut present)?;
/// assert_eq!(starts, [[0, 1]]); // true
/// assert_eq!(stops, [[2, 3]]); // true
/// assert_eq!(present, [1]); // true
/// # Ok(())
/// # }
/// ```
pub fn bounding_boxes_into<L: Copy + TryInto<usize>, const D: usize>(
    labels: View<L, D>,
    starts: &mut [[usize; D]],
    stops: &mut [[usize; D]],
    present: &mut [u8],
) -> Result<()> {
    let extents = labels.shape().local_extents()?;
    let labels = labels.into_packed()?;
    if starts.len() != present.len() || stops.len() != present.len() {
        return Err(ImageError::Buffer);
    }
    if present.is_empty() {
        return Ok(());
    }
    starts.fill([0; D]);
    stops.fill([0; D]);
    present.fill(0);
    let mut pos = [0; D];
    for row in labels.chunks_exact(extents[D - 1]) {
        for (x, &id) in row.iter().enumerate() {
            let Some(i) = id.try_into().ok().and_then(|v: usize| v.checked_sub(1)) else {
                continue;
            };
            if i >= present.len() {
                continue;
            }
            pos[D - 1] = x;
            if present[i] == 0 {
                starts[i] = pos;
                present[i] = 1;
            }
            for (a, v) in pos.into_iter().enumerate() {
                starts[i][a] = starts[i][a].min(v);
                stops[i][a] = stops[i][a].max(v + 1);
            }
        }
        // Advance the outer axes once per row without per-sample division.
        for axis in (0..D - 1).rev() {
            pos[axis] += 1;
            if pos[axis] < extents[axis] {
                break;
            }
            pos[axis] = 0;
        }
    }
    Ok(())
}
#[derive(Clone, Copy)]
enum ObjectFilter {
    /// Clear components with at most this many samples.
    RemoveSmall(u32),
    /// Fill enclosed background components up to the size limit with the supplied nonzero byte.
    FillHoles(u32, u8),
}
impl ObjectFilter {
    fn parameters(self) -> Result<(bool, u32, u8)> {
        let (holes, limit, value) = match self {
            ObjectFilter::RemoveSmall(limit) => (false, limit, 0),
            ObjectFilter::FillHoles(limit, v) => (true, limit, v),
        };
        if (holes && value == 0) || limit > i32::MAX as u32 {
            return Err(ImageError::Kernel);
        }
        Ok((holes, limit, value))
    }
}

#[inline]
fn filter_volume<const D: usize>(
    src: View<u8, D>,
    edit: ObjectFilter,
    dst: ViewMut<u8, D>,
) -> Result<()> {
    let window = matching(src, &dst)?;
    let dst = dst.into_packed()?;
    edit.parameters()?;
    let n = label_workspace_len(src.shape())?;
    let mut labels = crate::types::filled(src.shape().elements()?, 0)?;
    let mut parents = crate::types::filled(n, 0)?;
    let mut sizes = crate::types::filled(n, 0)?;
    filter_objects(window, edit, &mut labels, &mut parents, &mut sizes, dst)
}

fn filter_objects<const D: usize>(
    src: Window<u8, D>,
    edit: ObjectFilter,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: &mut [u8],
) -> Result<()> {
    let (holes, limit, value) = edit.parameters()?;
    if dst.len() != src.shape().elements()? {
        return Err(ImageError::Buffer);
    }
    if sizes.len() < label_workspace_len(src.shape())? {
        return Err(ImageError::Workspace);
    }
    let count = label::<_, _, D, 1>(src, holes, labels, parents)?;
    sizes[..=count].fill(0);
    let [d, h, w] = src.shape().spatial()?.extents().map(|v| v as usize);
    for (i, &id) in labels.iter().enumerate() {
        if id == 0 {
            continue;
        }
        let (x, y, z) = (i % w, i / w % h, i / (w * h));
        let size = &mut sizes[id as usize];
        // In XY the physical image border closes background regions.
        if D == 3 && holes && (x == 0 || x + 1 == w || y == 0 || y + 1 == h || z == 0 || z + 1 == d)
        {
            *size = u64::MAX;
        } else {
            *size = size.saturating_add(1)
        }
    }
    let mut i = 0;
    for mut pos in src.region().rows() {
        let mut x = 0;
        while x < w {
            pos[D - 1] = x as u64;
            let row = src.span(pos);
            for &original in row {
                let id = labels[i] as usize;
                dst[i] = if id != 0 && sizes[id] <= u64::from(limit) {
                    value
                } else {
                    original
                };
                i += 1;
            }
            x += row.len();
        }
    }
    Ok(())
}

/// Remove foreground objects containing at most `limit` samples.
/// Use four neighbors on a plane and six in a volume.
/// All nonzero bytes count as foreground. Larger objects keep their original values.
/// The call reserves one UInt32 label per sample plus parent and size tables.
/// Use [remove_small_objects_with_workspace_into] to reuse these buffers.
///
/// * `src` — Complete YX or ZYX mask.
/// * `limit` — Inclusive size cutoff from zero through `i32::MAX`.
/// * `dst` — Matching contiguous output mask.
pub fn remove_small_objects<const D: usize>(
    src: View<u8, D>,
    limit: u32,
    dst: ViewMut<u8, D>,
) -> Result<()> {
    filter_volume(src, ObjectFilter::RemoveSmall(limit), dst)
}

/// Fill connected regions of zeros containing at most `limit` samples.
/// On a YX image the border closes each four-connected region. A region
/// touching an edge or corner qualifies, even if it covers the entire image.
/// Only pixels inside the image count toward the limit.
///
/// In a ZYX volume a six-connected region touching any outer face stays
/// zero. This includes every voxel when the volume has a singleton axis.
///
/// The call reserves one UInt32 label per sample plus parent and size tables.
/// Use [fill_holes_with_workspace_into] to reuse these buffers.
///
/// * `src` — Complete YX or ZYX mask.
/// * `limit` — Inclusive size cutoff from zero through `i32::MAX`.
/// * `value` — Nonzero byte written into each selected hole.
/// * `dst` — Matching contiguous output mask.
pub fn fill_holes<const D: usize>(
    src: View<u8, D>,
    limit: u32,
    value: u8,
    dst: ViewMut<u8, D>,
) -> Result<()> {
    filter_volume(src, ObjectFilter::FillHoles(limit, value), dst)
}

/// Perform [remove_small_objects] with caller-owned workspace.
///
/// * `src` — Complete YX or ZYX mask.
/// * `limit` — Inclusive size cutoff from zero through `i32::MAX`.
/// * `labels` — One label per sample.
/// * `parents`, `sizes` — At least [label_workspace_len] entries each.
/// * `dst` — Matching contiguous output mask.
pub fn remove_small_objects_with_workspace_into<const D: usize>(
    src: View<u8, D>,
    limit: u32,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: ViewMut<u8, D>,
) -> Result<()> {
    filter_objects(
        matching(src, &dst)?,
        ObjectFilter::RemoveSmall(limit),
        labels,
        parents,
        sizes,
        dst.into_packed()?,
    )
}

/// Perform [fill_holes] with caller-owned workspace.
///
/// * `src` — Complete YX or ZYX mask.
/// * `limit` — Inclusive size cutoff from zero through `i32::MAX`.
/// * `value` — Nonzero byte written into each selected hole.
/// * `labels` — One label per sample.
/// * `parents`, `sizes` — At least [label_workspace_len] entries each.
/// * `dst` — Matching contiguous output mask.
pub fn fill_holes_with_workspace_into<const D: usize>(
    src: View<u8, D>,
    limit: u32,
    value: u8,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: ViewMut<u8, D>,
) -> Result<()> {
    filter_objects(
        matching(src, &dst)?,
        ObjectFilter::FillHoles(limit, value),
        labels,
        parents,
        sizes,
        dst.into_packed()?,
    )
}

/// Perform [remove_small_objects] across borrowed chunks of one image.
///
/// * `src` — Window covering the complete YX or ZYX mask. Chunk seams do not close regions.
/// * `limit` — Inclusive size cutoff from zero through `i32::MAX`.
/// * `labels` — One label per sample.
/// * `parents`, `sizes` — At least [label_workspace_len] entries each.
/// * `dst` — One byte per sample in contiguous YX or ZYX order.
pub fn remove_small_objects_windowed_into<const D: usize>(
    src: Window<u8, D>,
    limit: u32,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: &mut [u8],
) -> Result<()> {
    filter_objects(
        src,
        ObjectFilter::RemoveSmall(limit),
        labels,
        parents,
        sizes,
        dst,
    )
}

/// Perform [fill_holes] across borrowed chunks of one image.
///
/// * `src` — Window covering the complete YX or ZYX mask. Chunk seams do not close regions.
/// * `limit` — Inclusive size cutoff from zero through `i32::MAX`.
/// * `value` — Nonzero byte written into each selected hole.
/// * `labels` — One label per sample.
/// * `parents`, `sizes` — At least [label_workspace_len] entries each.
/// * `dst` — One byte per sample in contiguous YX or ZYX order.
pub fn fill_holes_windowed_into<const D: usize>(
    src: Window<u8, D>,
    limit: u32,
    value: u8,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: &mut [u8],
) -> Result<()> {
    filter_objects(
        src,
        ObjectFilter::FillHoles(limit, value),
        labels,
        parents,
        sizes,
        dst,
    )
}
