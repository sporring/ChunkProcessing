use crate::{
    region::Result, types::filled, view::matching, ImageError, Region, Shape, View, ViewMut, Window,
};

/// Compute signed distances within the specified band.
/// Reserve one Float64 field and a line for the complete image.
/// A YX image uses only samples inside the image. A ZYX volume also counts
/// both planes immediately beyond the physical Z faces as background.
/// A missing opposite class within the band gives NaN.
///
/// # Arguments
///
/// * `src` — Complete mask. Zero is background and nonzero is foreground.
/// * `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
/// * `dst` — Signed distances in pixels. Foreground is negative and background is positive.
#[inline]
pub fn signed_distance_into<const D: usize>(
    src: View<u8, D>,
    radius: usize,
    dst: ViewMut<f32, D>,
) -> Result<()> {
    matching(src, &dst)?;
    DistanceWorkspace::new(src.shape(), src.shape().local_extents()?[0], radius)?
        .signed_into(src, dst)
}

/// Measure the distance to the opposite mask class within a band around the boundary. Size the
/// two buffers with [distance_scratch_for].
///
/// # Arguments
///
/// * `src` — Complete mask. Zero is background and nonzero is foreground.
/// * `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
/// * `field` — Float64 distance field sized by distance_scratch_for.
/// * `line` — Float64 envelope scratch sized by distance_scratch_for.
/// * `dst` — Signed distances in pixels. Foreground is negative and background is positive.
pub fn signed_distance_with_workspace_into<const D: usize>(
    src: View<u8, D>,
    radius: usize,
    field: &mut [f64],
    line: &mut [f64],
    dst: ViewMut<f32, D>,
) -> Result<()> {
    signed_distance_windowed_into(matching(src, &dst)?, radius, field, line, dst)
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

/// Return the maximum lengths of the field and envelope buffers needed for signed distance
/// calculations, both in f64 elements.
///
/// # Arguments
///
/// * `domain` — Full physical image shape, including parts outside the borrowed region.
/// * `max_output_depth` — Maximum rows per call for YX or planes per call for ZYX.
/// * `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
pub fn distance_scratch_for<const D: usize>(
    domain: Shape<D>,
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
    let mut extent = domain.extents();
    extent[0] = extent[0].min(depth as u64);
    scratch(crate::region::spatial(extent, 1)?)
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

/// Return the half-open input range for signed distances along the first array axis.
/// The range covers full rows in 2D or full XY planes in 3D, clipped at both ends.
///
/// # Arguments
///
/// * `domain` — Full physical image shape, including parts outside the borrowed region.
/// * `first` — Global index of the first output row or plane.
/// * `count` — Number of consecutive output rows or planes.
/// * `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
pub fn distance_input_range<const D: usize>(
    domain: Shape<D>,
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

/// Reusable storage for banded signed distances on row strips or XY slabs.
pub struct DistanceWorkspace<const D: usize = 3> {
    domain: Shape<D>,
    limit: usize,
    radius: usize,
    field: Vec<f64>,
    line: Vec<f64>,
}
impl<const D: usize> DistanceWorkspace<D> {
    /// Reserve banded-distance storage for the largest output strip or slab.
    ///
    /// # Arguments
    ///
    /// * `domain` — Full physical image shape, including parts outside the borrowed region.
    /// * `max_output_depth` — Maximum rows per call for YX or planes per call for ZYX.
    /// * `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
    pub fn new(domain: Shape<D>, max_output_depth: usize, radius: usize) -> Result<Self> {
        let (n, l) = distance_scratch_for(domain, max_output_depth, radius)?;
        Ok(Self {
            domain,
            limit: max_output_depth,
            radius,
            field: filled(n, 0.)?,
            line: filled(l, 0.)?,
        })
    }

    /// Compute a whole signed distance field within the reserved output depth.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete mask. Zero is background and nonzero is foreground.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn signed_into(&mut self, src: View<u8, D>, dst: ViewMut<f32, D>) -> Result<()> {
        self.signed_windowed_into(matching(src, &dst)?, dst)
    }

    /// Compute signed distances in full-width rows or full XY planes with the reserved scratch.
    ///
    /// # Arguments
    ///
    /// * `src` — Logical source with all interior neighbors required for the destination
    ///   region.
    /// * `dst` — Output view defining the requested global region.
    pub fn signed_windowed_into(&mut self, src: Window<u8, D>, dst: ViewMut<f32, D>) -> Result<()> {
        let output = dst.region();
        if src.shape() != self.domain || output.shape().extents()[0] > self.limit as u64 {
            return Err(ImageError::Layout);
        }
        signed_distance_windowed_into(src, self.radius, &mut self.field, &mut self.line, dst)
    }
}

/// Compute signed distances for full-width rows or full XY planes.
/// Borrow the range from [distance_input_range] and size scratch with [distance_scratch_for].
///
/// # Arguments
///
/// * `src` — Logical source with all interior neighbors required for the destination region.
/// * `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
/// * `field` — Float64 distance field sized by distance_scratch_for.
/// * `line` — Float64 envelope scratch sized by distance_scratch_for.
/// * `dst` — Output view defining the requested global region.
pub fn signed_distance_windowed_into<const D: usize>(
    src: Window<u8, D>,
    radius: usize,
    field: &mut [f64],
    line: &mut [f64],
    dst: ViewMut<f32, D>,
) -> Result<()> {
    let output = dst.region();
    let mut halo = [0; D];
    halo[0] = radius as u64;
    src.require(output, halo)?;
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
    /// Return the number of available mask planes and the number of distance planes to write.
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

/// Compute signed distances for an output slab using independently allocated planes. Input planes
/// cover exactly `distance_input_range`. Independent outputs
/// are consecutive in global Z, with no synthetic padding or scatter copy.
///
/// # Arguments
///
/// * `masks` — Byte planes covering the clipped range from distance_input_range.
/// * `domain` — Full physical image shape, including parts outside the borrowed region.
/// * `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
/// * `first` — Global index of the first output plane.
/// * `field` — Float64 distance field sized by distance_scratch_for.
/// * `line` — Float64 envelope scratch sized by distance_scratch_for.
/// * `outputs` — Independent full XY output planes in increasing Z order.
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

/// Compute banded signed distances from a borrowed table of mask planes, including windows
/// spanning many planes.
///
/// # Arguments
///
/// * `planes` — Borrowed mask and output planes. The inputs cover the clipped
///   distance_input_range.
/// * `domain` — Full physical image shape, including parts outside the borrowed region.
/// * `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
/// * `first` — Global index of the first output plane.
/// * `field` — Float64 distance field sized by distance_scratch_for.
/// * `line` — Float64 envelope scratch sized by distance_scratch_for.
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
    let output = Region::new([first, 0, 0], Shape::new([m as u64, h, w])?)?;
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

fn distance<T, const D: usize>(
    domain: Shape<D>,
    output: Region<D>,
    radius: usize,
    storage: &mut T,
    span: impl Fn(&T, [u64; D]) -> &[u8],
    target: impl Fn(&mut T, [u64; D]) -> &mut [f32],
    (field, line): (&mut [f64], &mut [f64]),
) -> Result<()> {
    let dims = domain.extents();
    if output.shape().extents()[1..] != dims[1..] {
        return Err(ImageError::Layout);
    }
    let support = distance_input_range(
        domain,
        output.origin()[0],
        output.shape().extents()[0] as usize,
        radius,
    )?;
    let start = support.start;
    let mut local = dims;
    local[0] = support.end - start;
    let extent = crate::region::spatial(local, 1)?;
    let mut origin = [0; D];
    origin[0] = start;
    let needed = Region::new(origin, Shape::new(local)?)?;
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
        for mut p in needed.rows() {
            let mut x = 0;
            while x < w {
                p[D - 1] = x as u64;
                let samples = span(storage, p);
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
        for plane in field.chunks_exact_mut(area) {
            for row in plane.chunks_exact_mut(w) {
                transform(row, 1, w, line)
            }
            for x in 0..w {
                transform(&mut plane[x..], w, h, line)
            }
        }
        if d > 1 {
            for i in 0..area {
                transform(&mut field[i..], area, d, line)
            }
        }
        let offset = (output.origin()[0] - start) as usize * if D == 2 { w } else { area };
        for (p, row) in output.rows().zip(field[offset..].chunks_exact(w)) {
            let border = if D == 3 {
                (p[0] + 1).min(dims[0] - p[0]) as f64
            } else {
                f64::INFINITY
            };
            emit(target(storage, p), row, foreground, border, radius);
        }
    }
    Ok(())
}

/// Compute the Euclidean distance to the nearest zero sample on a unit grid.
/// Use contiguous, zero-origin views. If every sample is foreground, distances
/// are measured from YX `(-1, 0)` or ZYX `(-1, 0, 0)`.
/// One temporary line holds three Float64 values per position along the longest axis.
///
/// # Arguments
///
/// * `src` — Complete mask. Zero is background and nonzero is foreground.
/// * `dst` — Distance to the nearest zero sample, in pixels, for each input position.
///
/// ```
/// use chunkprocessing::{Shape, morphology::edt_into, View, ViewMut};
/// let dims = Shape::new([1, 2, 3])?;
/// let mask = View::new(&[0u8, 1, 1, 1, 1, 1], dims)?;
/// let mut distances = [0.; 6];
/// edt_into(mask, ViewMut::new(&mut distances, dims)?)?;
/// assert_eq!(distances, [0., 1., 2., 1., 2f64.sqrt(), 5f64.sqrt()]); // true
/// # Ok::<(), chunkprocessing::ImageError>(())
/// ```
#[inline]
pub fn edt_into<T: crate::OrderedSample, const D: usize>(
    src: View<T, D>,
    dst: ViewMut<f64, D>,
) -> Result<()> {
    dst.check_packed(src.shape())?;
    src.into_packed()?;
    let mut line = filled(
        *src.shape()
            .spatial()?
            .local_extents()?
            .iter()
            .max()
            .unwrap(),
        [0.; 3],
    )?;
    edt_with_workspace_into(src, &mut line, dst)
}

/// Write the Euclidean distance to the nearest zero on a unit grid.
///
/// Both views must be contiguous, start at the origin and have equal YX or ZYX
/// extents. Supply one scratch triple per sample of the longest axis.
/// All axis passes reuse the destination. If every sample is foreground,
/// distances are measured from YX `(-1, 0)` or ZYX `(-1, 0, 0)`.
///
/// # Arguments
///
/// * `src` — Complete mask. Zero is background and nonzero is foreground.
/// * `line` — One writable Float64 triple per position along the longest axis.
/// * `dst` — Distance to the nearest zero sample, in pixels, for each input position.
pub fn edt_with_workspace_into<T: crate::OrderedSample, const D: usize>(
    src: View<T, D>,
    line: &mut [[f64; 3]],
    dst: ViewMut<f64, D>,
) -> Result<()> {
    let [d, h, w] = src.shape().spatial()?.local_extents()?;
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
        // The virtual site lies one step before the origin on the first axis.
        for (i, v) in dst.iter_mut().enumerate() {
            let x = (i % w) as f64;
            let y = (i / w % h + usize::from(D == 2)) as f64;
            let z = if D == 3 { (i / (h * w) + 1) as f64 } else { 0. };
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
