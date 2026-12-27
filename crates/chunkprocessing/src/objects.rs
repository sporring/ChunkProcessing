//! Connected objects and Euclidean distance transforms.
pub use crate::volume::{connected_components_into, edit_into, label_into, signed_distance_into};
use crate::{filled, region::Result, ImageError, Region, Shape, View, ViewMut, Window};

mod slabs;
pub use slabs::{
    compact_labels, label_plane_into, merge_label_faces, remap_labels, slab_parent_len, LabelScan,
};

/// Return the parent entry count for a whole volume, including background.
pub fn label_workspace_len(shape: Shape<3>) -> Result<usize> {
    slab_parent_len::<u32>(shape)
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

/// Label nonzero components in a fully covered domain using caller-provided parent storage.
pub fn connected_components_windowed_into(
    src: Window<u8, 3>,
    parents: &mut [u32],
    dst: ViewMut<u32, 3>,
) -> Result<u32> {
    Ok(label_windowed_into(src, 1, parents, dst)? as u32)
}

/// Faces (1), faces and edges (2), or all neighbors (3).
/// Supply the entire domain, a parent table and a contiguous, zero-origin
/// output view. The window may span multiple independent owners.
pub fn label_windowed_into<T: crate::OrderedSample, L: Label>(
    src: Window<T, 3>,
    connectivity: u8,
    parents: &mut [L],
    dst: ViewMut<L, 3>,
) -> Result<usize> {
    let labels = dst.packed_for(src.shape())?;
    match connectivity {
        1 => label::<_, _, 1>(src, false, labels, parents),
        2 => label::<_, _, 2>(src, false, labels, parents),
        3 => label::<_, _, 3>(src, false, labels, parents),
        _ => Err(ImageError::Kernel),
    }
}

fn label<T: crate::OrderedSample, L: Label, const K: u8>(
    src: Window<T, 3>,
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
    let domain = Region::new([0; 3], shape.extents())?;
    src.require(domain, [0; 3])?;
    let [_, h, w] = shape.extents().map(|v| v as usize);
    let mut next = 0;
    for [z, y, _] in domain.rows() {
        let mut x = 0;
        while x < w {
            for &value in src.span([z, y, x as u64]) {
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

/// Half-open ZYX bounds for positive IDs in a contiguous, zero-origin label view.
/// One row per ID, with zeroed gaps.
pub fn boxes_into<L: Copy + TryInto<usize>>(
    labels: View<L, 3>,
    starts: &mut [[usize; 3]],
    stops: &mut [[usize; 3]],
    present: &mut [u8],
) -> Result<()> {
    boxes_rank_into(labels, starts, stops, present)
}

/// Like [boxes_into] with either YX or ZYX output coordinates.
/// For YX, supply a label view of shape `[height, width, 1]`.
pub fn boxes_rank_into<L: Copy + TryInto<usize>, const D: usize>(
    labels: View<L, 3>,
    starts: &mut [[usize; D]],
    stops: &mut [[usize; D]],
    present: &mut [u8],
) -> Result<()> {
    let shape = labels.shape();
    let labels = labels.into_packed()?;
    if !(D == 3 || (D == 2 && shape.extents()[2] == 1))
        || starts.len() != present.len()
        || stops.len() != present.len()
    {
        return Err(ImageError::Buffer);
    }
    starts.fill([0; D]);
    stops.fill([0; D]);
    present.fill(0);
    let [_, h, w] = shape.extents().map(|a| a as usize);
    for (z, plane) in labels.chunks_exact(h * w).enumerate() {
        for (y, row) in plane.chunks_exact(w).enumerate() {
            for (x, &id) in row.iter().enumerate() {
                let Some(i) = id.try_into().ok().and_then(|v: usize| v.checked_sub(1)) else {
                    continue;
                };
                if i >= present.len() {
                    continue;
                }
                let pos: [usize; D] = std::array::from_fn(|i| [z, y, x][i]);
                if present[i] == 0 {
                    starts[i] = pos;
                    present[i] = 1;
                }
                for (a, v) in pos.into_iter().enumerate() {
                    starts[i][a] = starts[i][a].min(v);
                    stops[i][a] = stops[i][a].max(v + 1);
                }
            }
        }
    }
    Ok(())
}
/// Size-limited change to a labeled 3D mask.
#[derive(Clone, Copy)]
pub enum Edit {
    /// Clear components with at most this many samples.
    RemoveSmall(u32),
    /// Fill enclosed background components up to the size limit with the supplied nonzero byte.
    FillHoles(u32, u8),
}
/// Edit a full mask by component size using caller-owned labels, parents and counts.
pub fn edit_windowed_into(
    src: Window<u8, 3>,
    edit: Edit,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: &mut [u8],
) -> Result<()> {
    let (holes, limit, value) = match edit {
        Edit::RemoveSmall(limit) => (false, limit, 0),
        Edit::FillHoles(limit, v) => (true, limit, v),
    };
    if (holes && value == 0) || limit > i32::MAX as u32 {
        return Err(ImageError::Kernel);
    }
    if dst.len() != src.shape().elements()? {
        return Err(ImageError::Buffer);
    }
    if sizes.len() < label_workspace_len(src.shape())? {
        return Err(ImageError::Workspace);
    }
    let count = label::<_, _, 1>(src, holes, labels, parents)?;
    sizes[..=count].fill(0);
    let [d, h, w] = src.shape().extents().map(|v| v as usize);
    for (i, &id) in labels.iter().enumerate() {
        if id == 0 {
            continue;
        }
        let (x, y, z) = (i % w, i / w % h, i / (w * h));
        let size = &mut sizes[id as usize];
        if holes && (x == 0 || x + 1 == w || y == 0 || y + 1 == h || z == 0 || z + 1 == d) {
            *size = u64::MAX;
        } else {
            *size = size.saturating_add(1)
        }
    }
    let mut i = 0;
    for [z, y, _] in src.region().rows() {
        let mut x = 0;
        while x < w {
            let row = src.span([z, y, x as u64]);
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

// Lower envelope of squared distances along a strided line. Only the
// envelope records survive until evaluation, so output may replace input.
fn transform(data: &mut [f64], step: usize, n: usize, line: &mut [[f64; 3]]) {
    let mut used = 0;
    for i in 0..n {
        let base = data[i * step];
        if !base.is_finite() {
            continue;
        }
        let center = i as f64;
        let mut start = f64::NEG_INFINITY;
        while used > 0 {
            let [position, cost, begin] = line[used - 1];
            start = (center + position + (base - cost) / (center - position)) * 0.5;
            if start > begin {
                break;
            }
            used -= 1;
        }
        line[used] = [center, base, start];
        used += 1;
    }
    if used == 0 {
        return;
    }
    let mut j = 0;
    for i in 0..n {
        while j + 1 < used && line[j + 1][2] <= i as f64 {
            j += 1
        }
        let diff = i as f64 - line[j][0];
        data[i * step] = line[j][1] + diff * diff;
    }
}

/// Maximum field and envelope lengths, both in f64 elements.
pub fn distance_scratch_for(
    domain: Shape<3>,
    max_output_depth: usize,
    radius: usize,
) -> Result<(usize, usize)> {
    if max_output_depth == 0 || radius == 0 {
        return Err(ImageError::Extent);
    }
    let depth = radius
        .checked_mul(2)
        .and_then(|v| v.checked_add(max_output_depth))
        .filter(|&v| v <= i32::MAX as usize)
        .ok_or(ImageError::Overflow)?;
    let [global, h, w] = domain.extents();
    scratch([global.min(depth as u64), h, w])
}

fn scratch(extent: [u64; 3]) -> Result<(usize, usize)> {
    let n = Shape::new(extent)?.elements()?;
    let max = isize::MAX as usize / size_of::<f64>();
    let longest = *extent.iter().max().unwrap() as usize;
    if n > max || longest > max / 3 {
        return Err(ImageError::Overflow);
    }
    Ok((n, 3 * longest))
}

/// Clipped global support, shared by validation and both execution routes.
pub fn distance_input_range(
    domain: Shape<3>,
    first: u64,
    count: usize,
    radius: usize,
) -> Result<std::ops::Range<u64>> {
    distance_scratch_for(domain, count, radius)?;
    let depth = domain.extents()[0];
    let end = first
        .checked_add(count as u64)
        .filter(|&z| z <= depth)
        .ok_or(ImageError::Bounds)?;
    Ok(first.saturating_sub(radius as u64)..end.saturating_add(radius as u64).min(depth))
}

/// Owned, reusable scratch for banded signed distances on output slabs.
pub struct DistanceWorkspace {
    domain: Shape<3>,
    limit: usize,
    radius: usize,
    field: Vec<f64>,
    line: Vec<f64>,
}
impl DistanceWorkspace {
    /// Reserve reusable banded-distance storage for the maximum output slab depth.
    pub fn new(domain: Shape<3>, max_output_depth: usize, radius: usize) -> Result<Self> {
        let (n, l) = distance_scratch_for(domain, max_output_depth, radius)?;
        Ok(Self {
            domain,
            limit: max_output_depth,
            radius,
            field: filled(n, 0.)?,
            line: filled(l, 0.)?,
        })
    }
    /// Compute signed distances to the opposite class in a full-XY slab using the reserved scratch.
    pub fn signed_windowed_into(&mut self, src: Window<u8, 3>, dst: ViewMut<f32, 3>) -> Result<()> {
        let output = dst.region();
        if src.shape() != self.domain || output.shape().extents()[0] > self.limit as u64 {
            return Err(ImageError::Layout);
        }
        signed_distance_windowed_into(src, self.radius, &mut self.field, &mut self.line, dst)
    }
}

/// Compute a signed distance slab with caller scratch from [distance_scratch_for].
pub fn signed_distance_windowed_into(
    src: Window<u8, 3>,
    radius: usize,
    field: &mut [f64],
    line: &mut [f64],
    dst: ViewMut<f32, 3>,
) -> Result<()> {
    let output = dst.region();
    src.require(output, [radius as u64, 0, 0])?;
    distance(
        src.shape(),
        output,
        radius,
        &mut (src, dst),
        |(src, _), p| src.span(p),
        |(_, dst), p| dst.row_mut(p),
        (field, line),
    )
}

/// A checked descriptor table can lend one plane at a time without
/// first building a second array of Rust slice references. Plane lengths
/// and counts must remain stable for the duration of a call.
pub trait DistancePlanes {
    /// Number of available input masks and output planes.
    fn counts(&self) -> (usize, usize);
    /// Borrow the indicated contiguous input mask.
    fn mask(&self, index: usize) -> &[u8];
    /// Borrow the indicated exclusive distance destination.
    fn output(&mut self, index: usize) -> &mut [f32];
}

impl DistancePlanes for (&[&[u8]], &mut [&mut [f32]]) {
    fn counts(&self) -> (usize, usize) {
        (self.0.len(), self.1.len())
    }
    fn mask(&self, i: usize) -> &[u8] {
        self.0[i]
    }
    fn output(&mut self, i: usize) -> &mut [f32] {
        self.1[i]
    }
}

/// Input planes cover exactly distance_input_range. Independent outputs
/// are consecutive in global Z, with no synthetic padding or scatter copy.
pub fn signed_distance_slab_into(
    masks: &[&[u8]],
    domain: Shape<3>,
    radius: usize,
    first: u64,
    field: &mut [f64],
    line: &mut [f64],
    outputs: &mut [&mut [f32]],
) -> Result<()> {
    signed_distance_planes_into(&mut (masks, outputs), domain, radius, first, field, line)
}

/// Compute on a borrowed plane table, including large windows.
pub fn signed_distance_planes_into(
    planes: &mut impl DistancePlanes,
    domain: Shape<3>,
    radius: usize,
    first: u64,
    field: &mut [f64],
    line: &mut [f64],
) -> Result<()> {
    let (n, m) = planes.counts();
    let range = distance_input_range(domain, first, m, radius)?;
    let [_, h, w] = domain.extents();
    let area = Shape::new([h, w])?.elements()?;
    if n as u64 != range.end - range.start
        || (0..n).any(|i| planes.mask(i).len() != area)
        || (0..m).any(|i| planes.output(i).len() != area)
    {
        return Err(ImageError::Coverage);
    }
    let output = Region::new([first, 0, 0], [m as u64, h, w])?;
    let width = w as usize;
    let row = |y: u64| y as usize * width..(y as usize + 1) * width;
    distance(
        domain,
        output,
        radius,
        planes,
        |table, [z, y, _]| &table.mask((z - range.start) as usize)[row(y)],
        |table, [z, y, _]| &mut table.output((z - first) as usize)[row(y)],
        (field, line),
    )
}

fn emit(out: &mut [f32], squared: &[f64], foreground: bool, border: f64, radius: usize) {
    for (pixel, &distance) in out.iter_mut().zip(squared) {
        // Seeds are written by the opposite transform. Only physical Z
        // ends introduce implicit background. Round before the strict cutoff.
        if distance == 0. {
            continue;
        }
        let sq = if foreground {
            distance
        } else {
            distance.min(border * border)
        };
        let d = (sq as f32).sqrt();
        *pixel = if d >= radius as f32 {
            f32::NAN
        } else if foreground {
            d
        } else {
            -d
        };
    }
}

fn distance<T>(
    domain: Shape<3>,
    output: Region<3>,
    radius: usize,
    storage: &mut T,
    span: impl Fn(&T, [u64; 3]) -> &[u8],
    target: impl Fn(&mut T, [u64; 3]) -> &mut [f32],
    (field, line): (&mut [f64], &mut [f64]),
) -> Result<()> {
    let [global, h, w] = domain.extents();
    if output.shape().extents()[1..] != [h, w] {
        return Err(ImageError::Layout);
    }
    let support = distance_input_range(
        domain,
        output.origin()[0],
        output.shape().extents()[0] as usize,
        radius,
    )?;
    let start = support.start;
    let extent = [support.end - start, h, w];
    let (n, l) = scratch(extent)?;
    let field = field.get_mut(..n).ok_or(ImageError::Workspace)?;
    let (line, _) = line
        .get_mut(..l)
        .ok_or(ImageError::Workspace)?
        .as_chunks_mut::<3>();
    let [d, h, w] = extent.map(|v| v as usize);
    let area = h * w;
    for foreground in [true, false] {
        let mut cursor = 0;
        for z in support.clone() {
            for y in 0..h {
                let mut x = 0;
                while x < w {
                    let samples = span(storage, [z, y as u64, x as u64]);
                    for (dst, &v) in field[cursor..cursor + samples.len()]
                        .iter_mut()
                        .zip(samples)
                    {
                        *dst = if (v != 0) == foreground {
                            0.
                        } else {
                            f64::INFINITY
                        };
                    }
                    x += samples.len();
                    cursor += samples.len();
                }
            }
        }
        for plane in field.chunks_exact_mut(area) {
            for row in plane.chunks_exact_mut(w) {
                transform(row, 1, w, line)
            }
            for x in 0..w {
                transform(&mut plane[x..], w, h, line)
            }
        }
        for i in 0..area {
            transform(&mut field[i..], area, d, line)
        }
        for p in output.rows() {
            let [z, y, _] = p;
            let offset = (z - start) as usize * area + y as usize * w;
            emit(
                target(storage, p),
                &field[offset..offset + w],
                foreground,
                (z + 1).min(global - z) as f64,
                radius,
            );
        }
    }
    Ok(())
}

/// Write the Euclidean distance to the nearest zero on a unit grid.
///
/// Both views must be contiguous, start at the origin and have equal ZYX
/// extents. Supply one scratch triple per sample of the longest axis.
/// The three passes reuse the destination. If every sample is foreground,
/// distances are measured from a virtual site at `(-1, 0, 0)`.
///
/// ```
/// use chunkprocessing::{objects::edt_into, View, ViewMut};
/// let dims = [1, 2, 3];
/// let mask = View::new(&[0u8, 1, 1, 1, 1, 1], dims)?;
/// let mut distances = [0.; 6];
/// edt_into(mask, &mut [[0.; 3]; 3], ViewMut::new(&mut distances, dims)?)?;
/// assert_eq!(distances, [0., 1., 2., 1., 2f64.sqrt(), 5f64.sqrt()]);
/// # Ok::<(), chunkprocessing::ImageError>(())
/// ```
pub fn edt_into<T: crate::OrderedSample>(
    src: View<T, 3>,
    line: &mut [[f64; 3]],
    dst: ViewMut<f64, 3>,
) -> Result<()> {
    let [d, h, w] = src.shape().extents().map(|v| v as usize);
    let dst = dst.packed_for(src.shape())?;
    let src = src.into_packed()?;
    if line.len() < d.max(h).max(w) {
        return Err(ImageError::Workspace);
    }
    let mut any = false;
    for (&v, cost) in src.iter().zip(dst.iter_mut()) {
        *cost = if !v.nonzero() {
            any = true;
            0.
        } else {
            f64::INFINITY
        };
    }
    if !any {
        // ndimage's no-site convention, equivalent to a site at (-1,0,0).
        for (i, v) in dst.iter_mut().enumerate() {
            let (z, y, x) = ((i / (h * w) + 1) as f64, (i / w % h) as f64, (i % w) as f64);
            *v = (z * z + y * y + x * x).sqrt();
        }
        return Ok(());
    }
    for plane in dst.chunks_exact_mut(w * h) {
        for row in plane.chunks_exact_mut(w) {
            transform(row, 1, w, line);
        }
        if h > 1 {
            for x in 0..w {
                transform(&mut plane[x..], w, h, line);
            }
        }
    }
    if d > 1 {
        for i in 0..w * h {
            transform(&mut dst[i..], w * h, d, line);
        }
    }
    for v in dst {
        *v = v.sqrt();
    }
    Ok(())
}
