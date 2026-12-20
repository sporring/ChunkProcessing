//! Six-connected objects and bounded Euclidean distance slabs.
use crate::{filled, region::Result, ImageError, ImageViewMut, Region, Shape, Window};

pub fn label_workspace_len(shape: Shape<3>) -> Result<usize> {
    // Provisional starts form an independent set on the rectangular lattice.
    let max = shape.elements()?.div_ceil(2);
    u32::try_from(max).map_err(|_| ImageError::Overflow)?;
    max.checked_add(1).ok_or(ImageError::Overflow)
}

fn root(parents: &mut [u32], mut x: u32) -> u32 {
    while parents[x as usize] != x {
        let next = parents[x as usize];
        parents[x as usize] = parents[next as usize];
        x = next;
    }
    x
}

pub fn connected_components_into(
    src: Window<u8, 3>,
    labels: &mut [u32],
    parents: &mut [u32],
) -> Result<u32> {
    label(src, false, labels, parents)
}

fn label(src: Window<u8, 3>, invert: bool, labels: &mut [u32], parents: &mut [u32]) -> Result<u32> {
    let shape = src.shape();
    let n = shape.elements()?;
    if labels.len() != n {
        return Err(ImageError::Buffer);
    }
    if parents.len() < label_workspace_len(shape)? {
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
                if (value != 0) != invert {
                    let adjacent = [
                        if x > 0 { labels[i - 1] } else { 0 },
                        if y > 0 { labels[i - w] } else { 0 },
                        if z > 0 { labels[i - w * h] } else { 0 },
                    ];
                    for l in adjacent {
                        if l == 0 {
                            continue;
                        }
                        let r = root(parents, l);
                        if id != 0 {
                            parents[id.max(r) as usize] = id.min(r);
                            id = id.min(r);
                        } else {
                            id = r
                        }
                    }
                    if id == 0 {
                        next += 1;
                        id = next;
                        parents[id as usize] = id;
                    }
                }
                labels[i] = id;
                x += 1;
            }
        }
    }
    // Smaller labels always win, so every parent is already compacted
    // when the increasing scan reaches its child.
    let mut count = 0;
    parents[0] = 0;
    for i in 1..=next as usize {
        let p = parents[i] as usize;
        parents[i] = if p == i {
            count += 1;
            count
        } else {
            parents[p]
        };
    }
    for l in labels {
        *l = parents[*l as usize];
    }
    Ok(count)
}

#[derive(Clone, Copy)]
pub enum Edit {
    RemoveSmall(u32),
    FillHoles(u32, u8),
}
pub fn edit_into(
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
    let count = label(src, holes, labels, parents)? as usize;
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

pub struct DistanceWorkspace {
    domain: Shape<3>,
    limit: usize,
    radius: usize,
    field: Vec<f64>,
    line: Vec<f64>,
}
impl DistanceWorkspace {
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
    pub fn signed_into(&mut self, src: Window<u8, 3>, dst: ImageViewMut<f32, 3>) -> Result<()> {
        let output = dst.region();
        if src.shape() != self.domain || output.shape().extents()[0] > self.limit as u64 {
            return Err(ImageError::Layout);
        }
        src.require(output, [self.radius as u64, 0, 0])?;
        distance(
            self.domain,
            output,
            self.radius,
            &mut (src, dst),
            |(src, _), p| src.span(p),
            |(_, dst), p| dst.row_mut(p),
            (&mut self.field, &mut self.line),
        )
    }
}

/// A checked descriptor table can lend one plane at a time without
/// first building a second array of Rust slice references. Plane lengths
/// and counts must remain stable for the duration of a call.
pub trait DistancePlanes {
    fn counts(&self) -> (usize, usize);
    fn mask(&self, index: usize) -> &[u8];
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
    domain: Shape<3>,
    radius: usize,
    first: u64,
    masks: &[&[u8]],
    outputs: &mut [&mut [f32]],
    field: &mut [f64],
    line: &mut [f64],
) -> Result<()> {
    signed_distance_planes_into(domain, radius, first, &mut (masks, outputs), field, line)
}

/// Compute on a borrowed plane table, including large windows.
pub fn signed_distance_planes_into(
    domain: Shape<3>,
    radius: usize,
    first: u64,
    planes: &mut impl DistancePlanes,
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
