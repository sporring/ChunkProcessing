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

#[derive(Clone, Copy, Default)]
struct Parabola {
    center: f64,
    base: f64,
    start: f64,
}

// Lower envelope of squared distances along a strided line. Only the
// envelope records survive until evaluation, so output may replace input.
fn transform(data: &mut [f64], step: usize, n: usize, line: &mut [Parabola]) {
    let mut used = 0;
    for i in 0..n {
        let base = data[i * step];
        if !base.is_finite() {
            continue;
        }
        let center = i as f64;
        let mut start = f64::NEG_INFINITY;
        while used > 0 {
            let prev = line[used - 1];
            start = (center + prev.center + (base - prev.base) / (center - prev.center)) * 0.5;
            if start > prev.start {
                break;
            }
            used -= 1;
        }
        line[used] = Parabola {
            center,
            base,
            start,
        };
        used += 1;
    }
    if used == 0 {
        return;
    }
    let mut j = 0;
    for i in 0..n {
        while j + 1 < used && line[j + 1].start <= i as f64 {
            j += 1
        }
        let diff = i as f64 - line[j].center;
        data[i * step] = line[j].base + diff * diff;
    }
}
pub struct DistanceWorkspace {
    domain: Shape<3>,
    limit: usize,
    radius: usize,
    field: Vec<f64>,
    line: Vec<Parabola>,
}
impl DistanceWorkspace {
    pub fn new(domain: Shape<3>, max_output_depth: usize, radius: usize) -> Result<Self> {
        if max_output_depth == 0 || radius == 0 {
            return Err(ImageError::Extent);
        }
        let depth = radius
            .checked_mul(2)
            .and_then(|v| v.checked_add(max_output_depth))
            .filter(|&v| v <= i32::MAX as usize)
            .ok_or(ImageError::Overflow)?;
        let [global, h, w] = domain.extents();
        let d = global.min(depth as u64);
        let n = Shape::new([d, h, w])?.elements()?;
        Ok(Self {
            domain,
            limit: max_output_depth,
            radius,
            field: filled(n, 0.)?,
            line: filled(d.max(h).max(w) as usize, Parabola::default())?,
        })
    }
    pub fn signed_into(&mut self, src: Window<u8, 3>, mut dst: ImageViewMut<f32, 3>) -> Result<()> {
        let output = dst.region();
        let shape = output.shape().extents();
        let [global, h, w] = self.domain.extents();
        if src.shape() != self.domain || shape[0] > self.limit as u64 || shape[1..] != [h, w] {
            return Err(ImageError::Layout);
        }
        let need = src.require(output, [self.radius as u64, 0, 0])?;
        let [d, h, w] = need.shape().extents().map(|v| v as usize);
        let area = h * w;
        let start = need.origin()[0];
        let field = &mut self.field[..d * area];
        for foreground in [true, false] {
            let mut cursor = 0;
            for [z, y, _] in need.rows() {
                let mut x = 0;
                while x < w {
                    let span = src.span([z, y, x as u64]);
                    for &v in span {
                        field[cursor] = if (v != 0) == foreground {
                            0.
                        } else {
                            f64::INFINITY
                        };
                        cursor += 1;
                    }
                    x += span.len();
                }
            }
            for plane in field.chunks_exact_mut(area) {
                for row in plane.chunks_exact_mut(w) {
                    transform(row, 1, w, &mut self.line)
                }
                for x in 0..w {
                    transform(&mut plane[x..], w, h, &mut self.line)
                }
            }
            for i in 0..area {
                transform(&mut field[i..], area, d, &mut self.line)
            }
            for [z, y, x] in output.rows() {
                let offset = (z - start) as usize * area + y as usize * w;
                let border = (z + 1).min(global - z) as f64;
                for (pixel, &distance) in dst.row_mut([z, y, x]).iter_mut().zip(&field[offset..]) {
                    // A zero marks a seed, written by the opposite transform.
                    if distance == 0. {
                        continue;
                    }
                    let sq = if foreground {
                        distance
                    } else {
                        distance.min(border * border)
                    };
                    *pixel = if sq >= (self.radius as f64).powi(2) {
                        f32::NAN
                    } else if foreground {
                        sq.sqrt() as f32
                    } else {
                        -(sq.sqrt() as f32)
                    };
                }
            }
        }
        Ok(())
    }
}
