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
