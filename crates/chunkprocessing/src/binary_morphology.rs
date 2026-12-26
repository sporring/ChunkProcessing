//! Ordered line passes for StackProcessing-compatible 3D binary morphology.
use crate::PlaneWindow;
use std::ops::Range;

/// Operation performed by each directional line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// Expand the foreground along the line.
    Dilate,
    /// Shrink the foreground along the line.
    Erode,
}

/// Invalid binary filter parameters or storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MorphologyError {
    /// The radius is outside the supported plan range.
    Radius,
    /// Image dimensions, sample counts or output coordinates are invalid.
    Shape,
    /// The supplied planes do not form the required neighborhood.
    Window,
}

/// One directional pass. Apply in plan order, using the previous pass's results.
#[derive(Clone, Copy, Debug)]
pub struct BinaryLine {
    direction: [isize; 3],
    length: isize,
}

// Jensen et al. zonohedral approximation, Gorpho/pygorpho parameters.
// See THIRD_PARTY_NOTICES.md and spec/operations/binary-morphology.md.
// Entries by radius: axis, face diagonal, body diagonal lengths.
#[rustfmt::skip]
const LENGTHS: [[u8; 3]; 33] = [
    [0, 0, 0],
    [2, 0, 0], [4, 0, 0], [3, 0, 2], [4, 0, 2],
    [3, 2, 2], [4, 2, 2], [3, 2, 3], [4, 3, 2],
    [3, 3, 3], [4, 4, 2], [6, 3, 3], [4, 4, 3],
    [6, 4, 3], [8, 3, 4], [6, 4, 4], [7, 5, 3],
    [6, 5, 4], [7, 6, 3], [9, 5, 4], [7, 6, 4],
    [9, 5, 5], [7, 7, 4], [9, 6, 5], [11, 5, 6],
    [9, 7, 5], [11, 6, 6], [12, 7, 5], [10, 8, 5],
    [9, 8, 6], [10, 9, 5], [12, 8, 6], [14, 7, 7],
];

/// Return the separable plan for radius 0..=32. An empty plan means identity.
pub fn binary_lines(radius: u32) -> Result<impl Iterator<Item = BinaryLine>, MorphologyError> {
    let &[axis, face, body] = LENGTHS
        .get(radius as usize)
        .ok_or(MorphologyError::Radius)?;
    // Signed XYZ directions matter for even lengths.
    let groups: [(u8, &[[isize; 3]]); 3] = [
        (axis, &[[1, 0, 0], [0, -1, 0], [0, 0, 1]]),
        (
            face,
            &[
                [1, 1, 0],
                [-1, 1, 0],
                [-1, 0, -1],
                [1, 0, -1],
                [0, 1, 1],
                [0, -1, 1],
            ],
        ),
        (body, &[[-1, -1, -1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]]),
    ];
    Ok(groups
        .into_iter()
        .filter(|(length, _)| *length > 1)
        .flat_map(|(length, directions)| {
            directions.iter().map(move |&direction| BinaryLine {
                direction,
                length: length.into(),
            })
        }))
}

impl BinaryLine {
    /// Required input planes in ascending Z order, clipped to physical bounds.
    pub fn input_range(&self, depth: usize, z: usize) -> Result<Range<usize>, MorphologyError> {
        if z >= depth {
            return Err(MorphologyError::Shape);
        }
        let dz = self.direction[2];
        let a = -((self.length - 1) / 2) * dz;
        let b = (self.length / 2) * dz;
        Ok(z.saturating_add_signed(a.min(b))..(z + 1).saturating_add_signed(a.max(b)).min(depth))
    }

    /// Write one full XY plane. Cover the required input_range() with independent
    /// X-contiguous planes of 0/1 bytes. Outside the image each pass reads zero.
    pub fn apply_into(
        &self,
        op: BinaryOp,
        src: PlaneWindow<'_, u8, impl AsRef<[u8]>>,
        z: usize,
        dst: &mut [u8],
    ) -> Result<(), MorphologyError> {
        let [depth, height, width] = src.dims();
        if height * width != dst.len() {
            return Err(MorphologyError::Shape);
        }
        let range = self.input_range(depth, z)?;
        let planes = src
            .require(range.clone())
            .map_err(|_| MorphologyError::Window)?;

        let [dx, dy, dz] = self.direction;
        // Every planned line includes t=0 and t=1. AND and OR are exact
        // in any order within a pass. Never reorder the passes themselves.
        if op == BinaryOp::Erode && dz != 0 && planes.len() < self.length as usize {
            dst.fill(0);
            return Ok(());
        }
        let center = planes[z - range.start].as_ref();
        let neighbor = z.checked_add_signed(dz).and_then(|q| src.plane(q));
        pair_into(op, center, neighbor, [dx, dy], width, dst);
        if self.length == 2 {
            return Ok(());
        }
        for t in (-((self.length - 1) / 2)..0).chain(2..=self.length / 2) {
            let Some(source_z) = z.checked_add_signed(t * dz).filter(|&i| i < depth) else {
                continue;
            };
            let plane = planes[source_z - range.start].as_ref();
            let shift = t * dx;
            let x = (-shift).max(0) as usize;
            let source_x = shift.max(0) as usize;
            let count = width.saturating_sub(shift.unsigned_abs());
            if count == 0 {
                if op == BinaryOp::Erode {
                    dst.fill(0);
                    break;
                }
                continue;
            }
            for (y, row) in dst.chunks_exact_mut(width).enumerate() {
                let Some(source_y) = y.checked_add_signed(t * dy).filter(|&i| i < height) else {
                    if op == BinaryOp::Erode {
                        row.fill(0);
                    }
                    continue;
                };
                let start = source_y * width + source_x;
                let src = &plane[start..start + count];
                match op {
                    BinaryOp::Dilate => {
                        for (a, b) in row[x..x + count].iter_mut().zip(src) {
                            *a |= b;
                        }
                    }
                    BinaryOp::Erode => {
                        row[..x].fill(0);
                        row[x + count..].fill(0);
                        for (a, b) in row[x..x + count].iter_mut().zip(src) {
                            *a &= b;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

// CPU tuning: start with p and p + direction. Combine both
// byte spans in one traversal without initializing or rereading dst.
fn pair_into(
    op: BinaryOp,
    center: &[u8],
    neighbor: Option<&[u8]>,
    [dx, dy]: [isize; 2],
    width: usize,
    dst: &mut [u8],
) {
    let edge = |src: &[u8], out: &mut [u8]| match op {
        BinaryOp::Dilate => out.copy_from_slice(src),
        BinaryOp::Erode => out.fill(0),
    };
    let Some(other) = neighbor else {
        return edge(center, dst);
    };
    let start = if dy < 0 { width } else { 0 };
    let end = if dy > 0 { dst.len() - width } else { dst.len() };
    let from = if dy > 0 { width } else { 0 };
    edge(&center[..start], &mut dst[..start]);
    edge(&center[end..], &mut dst[end..]);
    let center = &center[start..end];
    let other = &other[from..from + center.len()];
    let dst = &mut dst[start..end];
    let combine = |a: &[u8], b: &[u8], d: &mut [u8]| {
        let triples = d.iter_mut().zip(a).zip(b);
        match op {
            BinaryOp::Dilate => {
                for ((v, x), y) in triples {
                    *v = x | y;
                }
            }
            BinaryOp::Erode => {
                for ((v, x), y) in triples {
                    *v = x & y & 1;
                }
            }
        }
    };
    if dx == 0 {
        return combine(center, other, dst);
    }
    let x = usize::from(dx < 0);
    let from = 1 - x;
    let border = if dx < 0 { 0 } else { width - 1 };
    for ((d, a), b) in dst
        .chunks_exact_mut(width)
        .zip(center.chunks_exact(width))
        .zip(other.chunks_exact(width))
    {
        d[border] = if op == BinaryOp::Dilate { a[border] } else { 0 };
        let end = x + width - 1;
        combine(&a[x..end], &b[from..from + width - 1], &mut d[x..end]);
    }
}

/// Sequence of directional operations approximating a 3D ball.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryFilter {
    /// Expand the foreground along the line.
    Dilate,
    /// Shrink the foreground along the line.
    Erode,
    /// Erode then dilate.
    Open,
    /// Dilate then erode.
    Close,
}

/// A pass consumes the previous pass's domain, including physical edges.
pub fn binary_plan(
    op: BinaryFilter,
    radius: u32,
) -> Result<impl Iterator<Item = (BinaryOp, BinaryLine)>, MorphologyError> {
    use BinaryOp::*;
    let (a, b) = match op {
        BinaryFilter::Dilate => (Dilate, None),
        BinaryFilter::Erode => (Erode, None),
        BinaryFilter::Open => (Erode, Some(Dilate)),
        BinaryFilter::Close => (Dilate, Some(Erode)),
    };
    Ok(binary_lines(radius)?.map(move |line| (a, line)).chain(
        binary_lines(if b.is_some() { radius } else { 0 })?.map(move |line| (b.unwrap_or(a), line)),
    ))
}

/// Apply the existing signed line plan in XY only, as if the selected
/// slice repeated indefinitely through Z. Keep even anchors and duplicates.
pub fn binary_plan_xy(
    op: BinaryFilter,
    radius: u32,
) -> Result<impl Iterator<Item = (BinaryOp, BinaryLine)>, MorphologyError> {
    Ok(binary_plan(op, radius)?.filter_map(|(op, mut line)| {
        line.direction[2] = 0;
        (line.direction != [0; 3]).then_some((op, line))
    }))
}

/// Pair of binary branches combined by mask difference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryContrast {
    /// Original foreground minus its opening.
    WhiteTopHat,
    /// Closing minus the original foreground.
    BlackTopHat,
    /// Dilation minus erosion.
    Gradient,
    /// Foreground remaining after subtracting the erosion.
    Contour,
}
/// Branches for foreground difference. None means retain the input.
pub fn binary_branches(
    op: BinaryContrast,
    radius: u32,
) -> Result<(Option<BinaryFilter>, Option<BinaryFilter>, u32), MorphologyError> {
    use BinaryContrast::*;
    use BinaryFilter::*;
    if radius > 32 && op != Contour {
        return Err(MorphologyError::Radius);
    }
    Ok(match op {
        WhiteTopHat => (None, Some(Open), radius),
        BlackTopHat => (Some(Close), None, radius),
        Gradient => (Some(Dilate), Some(Erode), radius),
        Contour => (None, Some(Erode), 1),
    })
}

impl BinaryLine {
    /// Apply this pass to packed XY planes. The window width counts words.
    /// The separate logical width counts pixels. Require zero row padding.
    pub fn apply_packed_into(
        &self,
        op: BinaryOp,
        src: PlaneWindow<'_, u64, impl AsRef<[u64]>>,
        w: usize,
        z: usize,
        dst: &mut [u64],
    ) -> Result<(), MorphologyError> {
        self.apply_packed_window::<true>(op, src, w, z, dst)
    }

    // Only the resident plan may supply previously validated rows. Every
    // other caller borrows new storage, even if the addresses are unchanged.
    fn apply_packed_window<const CHECK_PADDING: bool>(
        &self,
        op: BinaryOp,
        src: PlaneWindow<'_, u64, impl AsRef<[u64]>>,
        w: usize,
        z: usize,
        dst: &mut [u64],
    ) -> Result<(), MorphologyError> {
        let [depth, h, pitch] = src.dims();
        if pitch != w.div_ceil(64) || dst.len() != pitch * h || h.checked_mul(w).is_none() {
            return Err(MorphologyError::Shape);
        }
        let range = self.input_range(depth, z)?;
        let first = range.start;
        let planes = src.require(range).map_err(|_| MorphologyError::Window)?;
        if CHECK_PADDING && !w.is_multiple_of(64) {
            for plane in planes {
                crate::BinaryView::packed(plane.as_ref(), w)
                    .map_err(|_| MorphologyError::Window)?;
            }
        }
        let [dx, dy, dz] = self.direction;
        let center = planes[z - first].as_ref();
        let erode = op == BinaryOp::Erode;
        if erode && dz != 0 && planes.len() < self.length as usize {
            dst.fill(0);
            return Ok(());
        }
        // Every line has t=0 and t=1. Read the center in the first
        // combination. Subsequent offsets update the same destination.
        for t in (1..=self.length / 2).chain(-((self.length - 1) / 2)..0) {
            let Some(zz) = z.checked_add_signed(t * dz).filter(|&i| i < depth) else {
                if t == 1 {
                    dst.copy_from_slice(center);
                }
                continue;
            };
            let source = planes[zz - first].as_ref();
            let dy = dy * t;
            let top = (-dy).max(0) as usize;
            let bottom = dy.max(0) as usize;
            let n = h.saturating_sub(top + bottom) * pitch;
            let first_row = top.min(h) * pitch;
            let border = |a: &[u64], out: &mut [u64]| {
                if erode {
                    out.fill(0);
                } else if t == 1 {
                    out.copy_from_slice(a);
                }
            };
            border(&center[..first_row], &mut dst[..first_row]);
            let end = first_row + n;
            border(&center[end..], &mut dst[end..]);
            if n == 0 {
                continue;
            }
            let b = &source[bottom * pitch..bottom * pitch + n];
            let d = &mut dst[first_row..end];
            let a = &center[first_row..end];
            let shift = t * dx;
            match (t == 1, erode) {
                (true, true) => merge_words::<true, true>(a, b, shift, pitch, d),
                (true, false) => merge_words::<true, false>(a, b, shift, pitch, d),
                (false, true) => merge_words::<false, true>(a, b, shift, pitch, d),
                (false, false) => merge_words::<false, false>(a, b, shift, pitch, d),
            }
        }
        crate::binary::clear_tail(dst, w);
        Ok(())
    }
}

// CPU tuning: merge adjacent words only within the same physical row.
// The longest supported line has offsets of at most seven bits.
#[inline]
fn merge_words<const FIRST: bool, const ERODE: bool>(
    a: &[u64],
    b: &[u64],
    shift: isize,
    pitch: usize,
    dst: &mut [u64],
) {
    let combine = |out: &mut u64, x: u64, y: u64| {
        let v = if FIRST { x } else { *out };
        *out = if ERODE { v & y } else { v | y };
    };
    if shift == 0 {
        for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
            combine(d, x, y);
        }
        return;
    }
    let k = shift.unsigned_abs();
    let last = pitch - 1;
    for ((d, x), y) in dst
        .chunks_exact_mut(pitch)
        .zip(a.chunks_exact(pitch))
        .zip(b.chunks_exact(pitch))
    {
        if shift > 0 {
            for i in 0..last {
                combine(&mut d[i], x[i], (y[i] >> k) | (y[i + 1] << (64 - k)));
            }
            combine(&mut d[last], x[last], y[last] >> k);
        } else {
            combine(&mut d[0], x[0], y[0] << k);
            for i in 1..pitch {
                combine(&mut d[i], x[i], (y[i] << k) | (y[i - 1] >> (64 - k)));
            }
        }
    }
}

/// Apply a full directional plan to a resident packed ZYX volume.
///
/// Supply logical dimensions in pixels. All arrays contain native UInt64
/// words. For radius zero pass empty scratch. Otherwise provide one disjoint
/// packed volume as scratch. For streaming use [BinaryLine::apply_packed_into].
pub fn packed_zonohedral_into(
    [depth, h, w]: [usize; 3],
    src: &[u64],
    filter: BinaryFilter,
    radius: u32,
    dst: &mut [u64],
    scratch: &mut [u64],
) -> Result<(), MorphologyError> {
    let mut plan = binary_plan(filter, radius)?;
    let pitch = w.div_ceil(64);
    let area = h.checked_mul(pitch).ok_or(MorphologyError::Shape)?;
    if depth.checked_mul(area) != Some(src.len())
        || src.len() != dst.len()
        || scratch.len() != if radius == 0 { 0 } else { src.len() }
    {
        return Err(MorphologyError::Shape);
    }
    crate::BinaryView::packed(src, w).map_err(|_| MorphologyError::Shape)?;
    let Some(first) = plan.next() else {
        dst.copy_from_slice(src);
        return Ok(());
    };
    let apply = |(op, line): (BinaryOp, BinaryLine), a: &[u64], b: &mut [u64]| {
        // The largest Z support in LENGTHS is fourteen. Borrow just
        // its row-major interval, with no plane copies or heap table.
        let mut table: [&[u64]; 14] = [&[]; 14];
        for (z, d) in b.chunks_exact_mut(area).enumerate() {
            let need = line.input_range(depth, z)?;
            let entries = &mut table[..need.len()];
            for (p, i) in entries.iter_mut().zip(need.clone()) {
                *p = &a[i * area..(i + 1) * area];
            }
            let win = PlaneWindow::new([depth, h, pitch], need.start, entries)
                .map_err(|_| MorphologyError::Window)?;
            // The source passed BinaryView::packed above. Subsequent
            // inputs were written exclusively by this plan, which clears
            // every tail (or fills the entire plane with zero).
            line.apply_packed_window::<false>(op, win, w, z, d)?;
        }
        Ok(())
    };
    let (mut current, mut next) = if binary_plan(filter, radius)?.count() % 2 == 1 {
        (dst, scratch)
    } else {
        (scratch, dst)
    };
    apply(first, src, current)?;
    for pass in plan {
        apply(pass, current, next)?;
        std::mem::swap(&mut current, &mut next);
    }
    Ok(())
}
