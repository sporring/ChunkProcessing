//! Exact and directional ball morphology on borrowed storage.
use super::{dense_pair, GreySample, Operation, Operation::*};
use crate::{
    types::BinaryPlanes, BinaryPlaneWindow, BinaryView, BinaryViewMut, ImageError, Scalar, Shape,
    View, ViewMut,
};
use std::ops::Range;

/// The operation to perform in one [BallPass]. [Ball::passes] pairs each
/// pass with the dilation or erosion required at that stage of the filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// Expand the foreground using this pass's neighborhood.
    Dilate,
    /// Shrink the foreground using this pass's neighborhood.
    Erode,
}

/// A filled ball that defines the neighborhood for dilation and erosion.
/// A YX image uses a disk. A ZYX volume uses a ball even at depth one.
/// Samples outside the
/// image count as zero. You can reuse the same ball across pixel types.
///
/// Use [`ball.xy()`](Self::xy) to filter each plane of a volume as a separate
/// 2D image. The exact ball becomes a disk of the same radius. For example,
/// dilating a single bright voxel with a radius of one reaches its four
/// immediate neighbors in the same plane. The 3D ball also reaches the
/// voxels directly above and below it.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{Shape, Ball, View, ViewMut};
/// let ball = Ball::new(1)?;
/// let shape = Shape::new([3, 3, 3])?;
/// let mut pixels = [0u8; 27];
/// pixels[13] = 1; // Center of the middle plane.
/// let src = View::new(&pixels, shape)?;
/// let mut out = [0; 27];
/// ball.xy().dilate(src, ViewMut::new(&mut out, shape)?)?;
/// assert_eq!(out[..9], [0; 9]); // true
/// assert_eq!(out[9..18], [0, 1, 0, 1, 1, 1, 0, 1, 0]); // true
/// assert_eq!(out[18..], [0; 9]); // true
///
/// ball.dilate(src, ViewMut::new(&mut out, shape)?)?;
/// assert_eq!([out[4], out[13], out[22]], [1, 1, 1]); // true
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ball {
    radius: u8,
    xy: bool,
    approximate: bool,
}

/// One element of a [Ball] decomposition. Query support for the same
/// operation used to apply this pass. Erosion reflects the sampling offsets.
#[derive(Clone, Copy, Debug)]
pub struct BallPass(Element);

#[derive(Clone, Copy, Debug)]
enum Element {
    Exact {
        radius: isize,
        xy: bool,
    },
    Line {
        direction: [isize; 3],
        length: isize,
    },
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

impl Ball {
    fn for_rank<const D: usize>(self) -> Result<Self, ImageError> {
        match D {
            2 => Ok(self.xy()),
            3 => Ok(self),
            _ => Err(ImageError::Rank),
        }
    }

    /// Create a filled Euclidean ball for morphological filtering with an integer radius from 0
    /// through 32.
    ///
    /// # Arguments
    ///
    /// * `radius` — Ball radius in pixels, from zero through 32.
    pub fn new(radius: u32) -> Result<Self, ImageError> {
        if radius as usize >= LENGTHS.len() {
            return Err(ImageError::Radius);
        }
        Ok(Self {
            radius: radius as u8,
            xy: false,
            approximate: false,
        })
    }

    /// Select the directional approximation for this radius and axes.
    /// Even lines have a half-sample anchor. Erosion and dilation use
    /// opposite offsets. Query workspace on the returned value.
    #[must_use]
    pub fn approximate(self) -> Self {
        Self {
            approximate: true,
            ..self
        }
    }

    /// Return a structuring element that reads only the current XY plane.
    ///
    /// Pass the entire volume as usual. Each output plane depends only on
    /// the input at the same Z index. Zero exterior applies at the X and Y
    /// edges. This also lets you erode a single-plane image without treating
    /// the missing planes above and below it as background.
    ///
    /// For [`ball.approximate()`](Self::approximate), each directional line
    /// is projected onto the XY plane. Lines parallel to Z are omitted.
    pub fn xy(self) -> Self {
        Self { xy: true, ..self }
    }

    /// Iterate over the elements that compose this ball in dilation order. Use [Self::passes] for
    /// a filter.
    pub fn decompose(self) -> impl DoubleEndedIterator<Item = BallPass> {
        let (exact, [axis, face, body]) = if self.approximate {
            (None, LENGTHS[self.radius as usize])
        } else {
            let exact = (self.radius != 0).then_some(BallPass(Element::Exact {
                radius: self.radius as isize,
                xy: self.xy,
            }));
            (exact, [0; 3])
        };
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
        exact.into_iter().chain(
            groups
                .into_iter()
                .filter(|(length, _)| *length > 1)
                .flat_map(move |(length, directions)| {
                    directions.iter().copied().filter_map(move |mut direction| {
                        if self.xy {
                            direction[2] = 0;
                        }
                        (direction != [0; 3]).then_some(BallPass(Element::Line {
                            direction,
                            length: length.into(),
                        }))
                    })
                }),
        )
    }

    /// Return the passes needed to apply this binary filter in execution order. An empty sequence
    /// leaves the mask unchanged.
    ///
    /// # Arguments
    ///
    /// * `filter` — Binary operation, including the order of its erosion and dilation passes.
    pub fn passes(self, filter: BinaryFilter) -> impl Iterator<Item = (BinaryOp, BallPass)> {
        use BinaryOp::*;
        let ops: &[BinaryOp] = match filter {
            BinaryFilter::Dilate => &[Dilate],
            BinaryFilter::Erode => &[Erode],
            BinaryFilter::Open => &[Erode, Dilate],
            BinaryFilter::Close => &[Dilate, Erode],
        };
        ops.iter().flat_map(move |&op| {
            let mut passes = self.decompose();
            std::iter::from_fn(move || {
                let pass = if op == Erode {
                    passes.next_back()
                } else {
                    passes.next()
                };
                pass.map(|pass| (op, pass))
            })
        })
    }
}

impl BallPass {
    #[inline]
    fn oriented(self, op: BinaryOp) -> Element {
        match (self.0, op) {
            (Element::Line { direction, length }, BinaryOp::Erode) => Element::Line {
                direction: direction.map(|v| -v),
                length,
            },
            _ => self.0,
        }
    }

    /// Return the range of input planes needed to filter one output plane, clipped to the volume.
    ///
    /// # Arguments
    ///
    /// * `op` — Directional erosion or dilation. Query support for this same operation.
    /// * `depth` — Total plane count in the logical volume.
    /// * `z` — Global zero-based index of the output plane.
    #[inline]
    pub fn input_range(
        &self,
        op: BinaryOp,
        depth: usize,
        z: usize,
    ) -> Result<Range<usize>, ImageError> {
        if z >= depth {
            return Err(ImageError::Bounds);
        }
        Ok(self.support(op, depth, z))
    }

    #[inline]
    fn support(self, op: BinaryOp, depth: usize, z: usize) -> Range<usize> {
        let (a, b) = match self.oriented(op) {
            Element::Line {
                direction: [_, _, dz],
                length,
            } => (-((length - 1) / 2) * dz, (length / 2) * dz),
            Element::Exact { radius, xy } => {
                if xy {
                    (0, 0)
                } else {
                    (-radius, radius)
                }
            }
        };
        z.saturating_add_signed(a.min(b))..(z + 1).saturating_add_signed(a.max(b)).min(depth)
    }

    fn offsets(self, op: BinaryOp, mut vote: impl FnMut([isize; 3])) {
        match self.oriented(op) {
            Element::Line { direction, length } => {
                for t in -((length - 1) / 2)..=length / 2 {
                    vote(direction.map(|v| t * v));
                }
            }
            Element::Exact { radius: r, xy } => {
                let depth = if xy { 0 } else { r };
                for z in -depth..=depth {
                    let rr = r * r - z * z;
                    let h = rr.isqrt();
                    for y in -h..=h {
                        let w = (rr - y * y).isqrt();
                        for x in -w..=w {
                            vote([x, y, z]);
                        }
                    }
                }
            }
        }
    }

    fn extrema<'a, T: Scalar + 'a>(
        self,
        op: BinaryOp,
        max: bool,
        z: usize,
        w: usize,
        plane: impl Fn(usize) -> Option<&'a [T]>,
        dst: &mut [T],
    ) {
        dst.fill(if max { T::LOW } else { T::HIGH });
        self.offsets(op, |[dx, dy, dz]| {
            super::combine(
                super::Boundary::default(),
                z.checked_add_signed(dz).and_then(&plane),
                dst,
                w,
                dy as i64,
                dx as i64,
                max,
            );
        });
    }

    /// Erode one binary plane with this element. See [Self::apply].
    ///
    /// # Arguments
    ///
    /// * `src` — Borrowed planes covering the clipped support at z.
    /// * `z` — Global zero-based index of the output plane.
    /// * `dst` — One YX plane matching the input shape and storage format.
    #[inline]
    pub fn erode(
        &self,
        src: BinaryPlaneWindow<'_, impl AsRef<[u8]>, impl AsRef<[u64]>>,
        z: usize,
        dst: BinaryViewMut<'_, 2>,
    ) -> Result<(), ImageError> {
        self.apply(src, BinaryOp::Erode, z, dst)
    }

    /// Dilate one binary plane with this element. See [Self::apply].
    ///
    /// # Arguments
    ///
    /// * `src` — Borrowed planes covering the clipped support at z.
    /// * `z` — Global zero-based index of the output plane.
    /// * `dst` — One YX plane matching the input shape and storage format.
    #[inline]
    pub fn dilate(
        &self,
        src: BinaryPlaneWindow<'_, impl AsRef<[u8]>, impl AsRef<[u64]>>,
        z: usize,
        dst: BinaryViewMut<'_, 2>,
    ) -> Result<(), ImageError> {
        self.apply(src, BinaryOp::Dilate, z, dst)
    }

    /// Apply one binary morphology pass to an XY plane. Cover the required input_range() with
    /// independent
    /// canonical 0/1 byte masks or packed masks. Exterior samples are zero.
    /// Packed padding is checked only in the required planes.
    ///
    /// # Arguments
    ///
    /// * `src` — Borrowed planes covering the clipped support at z.
    /// * `op` — Directional erosion or dilation. Query support for this same operation.
    /// * `z` — Global zero-based index of the output plane.
    /// * `dst` — One YX plane matching the input shape and storage format.
    #[inline]
    pub fn apply(
        &self,
        src: BinaryPlaneWindow<'_, impl AsRef<[u8]>, impl AsRef<[u64]>>,
        op: BinaryOp,
        z: usize,
        dst: BinaryViewMut<'_, 2>,
    ) -> Result<(), ImageError> {
        let [d, h, w] = src.shape().extents();
        if dst.shape().extents() != [h, w] {
            return Err(ImageError::Layout);
        }
        let dims = [d as usize, h as usize, w as usize];
        let range = self.input_range(op, dims[0], z)?;
        let first = range.start;
        // CPU tuning: select the representation once, before the specialized loops.
        match src.require(range)? {
            BinaryPlanes::Bytes(planes) => {
                let dst = dst.into_bytes().ok_or(ImageError::Layout)?;
                self.byte_plane(op, dims, z, first, planes, dst);
            }
            BinaryPlanes::Packed(planes) => {
                let dst = dst.into_packed().ok_or(ImageError::Layout)?;
                if !w.is_multiple_of(64) {
                    for plane in planes {
                        crate::binary::check_padding(plane.as_ref(), dims[2])?;
                    }
                }
                self.packed_plane(op, dims, z, |q| planes[q - first].as_ref(), dst);
            }
        }
        Ok(())
    }

    fn byte_plane(
        &self,
        op: BinaryOp,
        [depth, height, width]: [usize; 3],
        z: usize,
        first: usize,
        planes: &[impl AsRef<[u8]>],
        dst: &mut [u8],
    ) {
        let plane = |q: usize| planes.get(q.checked_sub(first)?).map(AsRef::as_ref);
        let Element::Line {
            direction: [dx, dy, dz],
            length,
        } = self.oriented(op)
        else {
            self.extrema(op, op == BinaryOp::Dilate, z, width, plane, dst);
            return;
        };
        // Every directional line includes t=0 and t=1. AND and OR are exact
        // in any order within a pass. Never reorder the passes themselves.
        if op == BinaryOp::Erode && dz != 0 && planes.len() < length as usize {
            dst.fill(0);
            return;
        }
        let center = planes[z - first].as_ref();
        let neighbor = z.checked_add_signed(dz).and_then(plane);
        pair_into(op, center, neighbor, [dx, dy], width, dst);
        if length == 2 {
            return;
        }
        for t in (-((length - 1) / 2)..0).chain(2..=length / 2) {
            let Some(source_z) = z.checked_add_signed(t * dz).filter(|&i| i < depth) else {
                continue;
            };
            let plane = planes[source_z - first].as_ref();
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
    // CPU tuning: on short rows one contiguous combine amortizes the
    // vector tails. Correct each cross-row vote before returning. Longer
    // rows benefit from finishing each border while the row is hot.
    if width == 1 || dst.is_empty() {
        return edge(center, dst);
    }
    if width <= 512 {
        let n = dst.len() - 1;
        combine(
            &center[x..x + n],
            &other[from..from + n],
            &mut dst[x..x + n],
        );
        for i in (border..dst.len()).step_by(width) {
            dst[i] = if op == BinaryOp::Dilate { center[i] } else { 0 };
        }
        return;
    }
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

/// Choose the complete filter to apply to a binary mask. Use [Ball::apply_packed]
/// to run it on a packed volume or [Ball::passes] to schedule individual passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryFilter {
    /// Expand the foreground using the ball.
    Dilate,
    /// Shrink the foreground using the ball.
    Erode,
    /// Erode then dilate.
    Open,
    /// Dilate then erode.
    Close,
}

/// A morphological filter that keeps foreground pixels present in the first
/// mask and absent from the second. Use [Ball::branches] to obtain both filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryDifference {
    /// Original foreground minus its opening.
    WhiteTopHat,
    /// Closing minus the original foreground.
    BlackTopHat,
    /// Dilation minus erosion.
    Gradient,
    /// Inner contour of the foreground, obtained by subtracting its radius-one erosion.
    Contour,
}
impl Ball {
    /// Plan a binary difference by returning the left filter, right filter and ball.
    ///
    /// Apply both filters to the original mask using the returned ball. Use the
    /// original mask unchanged wherever the filter is `None`. Combine the results
    /// with [`Logic::Difference`](crate::types::Logic::Difference) to keep pixels
    /// in the left mask that are absent from the right.
    /// [BinaryDifference::Contour] uses radius one and preserves the selected
    /// axes and algorithm.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{Ball, BinaryDifference, BinaryFilter};
    /// let ball = Ball::new(2)?;
    /// let (left, right, support) = ball.branches(BinaryDifference::Gradient);
    /// assert_eq!(left, Some(BinaryFilter::Dilate)); // true
    /// assert_eq!(right, Some(BinaryFilter::Erode)); // true
    /// assert_eq!(support, ball); // true
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Arguments
    ///
    /// * `op` — Choose a white or black top hat, a morphological gradient or a contour.
    pub fn branches(
        self,
        op: BinaryDifference,
    ) -> (Option<BinaryFilter>, Option<BinaryFilter>, Self) {
        use BinaryDifference::*;
        use BinaryFilter::*;
        match op {
            WhiteTopHat => (None, Some(Open), self),
            BlackTopHat => (Some(Close), None, self),
            Gradient => (Some(Dilate), Some(Erode), self),
            Contour => (None, Some(Erode), Self { radius: 1, ..self }),
        }
    }
}

impl BallPass {
    // CPU tuning: specialize the plane accessor for a dense slice or an
    // independently borrowed table. Both callers have checked the support.
    fn packed_plane<'a>(
        &self,
        op: BinaryOp,
        [depth, h, w]: [usize; 3],
        z: usize,
        plane: impl Fn(usize) -> &'a [u64],
        dst: &mut [u64],
    ) {
        let pitch = w.div_ceil(64);
        let Element::Line {
            direction: [dx, dy, dz],
            length,
        } = self.oriented(op)
        else {
            let erode = op == BinaryOp::Erode;
            dst.fill(if erode { !0 } else { 0 });
            self.offsets(op, |[dx, dy, dz]| {
                let Some(q) = z.checked_add_signed(dz).filter(|&q| q < depth) else {
                    if erode {
                        dst.fill(0);
                    }
                    return;
                };
                let top = dy.saturating_neg().max(0) as usize;
                let start = top.min(h) * pitch;
                let n = h.saturating_sub(dy.unsigned_abs()) * pitch;
                if erode {
                    dst[..start].fill(0);
                    dst[start + n..].fill(0);
                }
                if n == 0 {
                    return;
                }
                let from = dy.max(0) as usize * pitch;
                let b = &plane(q)[from..from + n];
                let out = &mut dst[start..start + n];
                if erode {
                    merge_words::<false, true>(b, b, dx, pitch, out);
                } else {
                    merge_words::<false, false>(b, b, dx, pitch, out);
                }
            });
            crate::binary::clear_tail(dst, w);
            return;
        };
        let erode = op == BinaryOp::Erode;
        if erode && dz != 0 && self.support(op, depth, z).len() < length as usize {
            dst.fill(0);
            return;
        }
        let center = plane(z);
        // Every line has t=0 and t=1. Read the center in the first
        // combination. Subsequent offsets update the same destination.
        for t in (1..=length / 2).chain(-((length - 1) / 2)..0) {
            let Some(zz) = z.checked_add_signed(t * dz).filter(|&i| i < depth) else {
                if t == 1 {
                    dst.copy_from_slice(center);
                }
                continue;
            };
            let source = plane(zz);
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
        // AND includes the validated center. Only a horizontal shift in
        // a dilation can introduce ones into the unused high bits.
        if !erode && dx != 0 {
            crate::binary::clear_tail(dst, w);
        }
    }
}

// CPU tuning: merge adjacent words only within the same physical row.
// Maximum shifts are seven bits for lines and 32 bits for exact balls.
// Inlining this loop into each accessor slowed 17-word rows on M1 with
// rustc 1.100.1. Recheck aligned and partial rows with packed/padding.sh.
#[inline(never)]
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

impl Ball {
    /// Return the number of `u64` scratch elements needed to filter a packed mask with
    /// [Self::apply_packed].
    ///
    /// # Arguments
    ///
    /// * `filter` — Binary operation, including the order of its erosion and dilation passes.
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn packed_workspace_len<const D: usize>(
        self,
        filter: BinaryFilter,
        shape: Shape<D>,
    ) -> Result<usize, ImageError> {
        let ball = self.for_rank::<D>()?;
        let words = crate::binary::packed_len(shape)?;
        Ok(if ball.passes(filter).nth(1).is_some() {
            words
        } else {
            0
        })
    }

    /// Filter a packed mask, reserving at most one temporary packed image.
    ///
    /// # Arguments
    ///
    /// * `src` — Packed UInt64 rows with low X in the low bits and zero high padding.
    /// * `filter` — Binary operation, including the order of its erosion and dilation passes.
    /// * `dst` — Packed image with the same logical shape as `src`.
    #[inline]
    pub fn apply_packed<const D: usize>(
        self,
        src: BinaryView<'_, D>,
        filter: BinaryFilter,
        dst: BinaryViewMut<'_, D>,
    ) -> Result<(), ImageError> {
        if src.shape() != dst.shape() || src.into_packed().is_none() || !dst.is_packed() {
            return Err(ImageError::Layout);
        }
        let mut work = crate::types::filled(self.packed_workspace_len(filter, src.shape())?, 0)?;
        self.apply_packed_with_workspace(src, filter, &mut work, dst)
    }

    /// Filter a packed binary image with this ball without expanding it to a byte mask. Both
    /// views must use packed
    /// `u64` storage and agree on every pixel extent. Mismatched layouts return
    /// [ImageError::Layout] and insufficient scratch returns [ImageError::Workspace]
    /// before any writes.
    /// For streaming use [Self::passes] and [BallPass::apply].
    ///
    /// # Arguments
    ///
    /// * `src` — Packed UInt64 rows with low X in the low bits and zero high padding.
    /// * `filter` — Binary operation, including the order of its erosion and dilation passes.
    /// * `scratch` — Separate `u64` buffer sized by [Self::packed_workspace_len]. Identity needs no
    ///   scratch.
    /// * `dst` — Packed image with the same logical shape as `src`.
    pub fn apply_packed_with_workspace<const D: usize>(
        self,
        src: BinaryView<'_, D>,
        filter: BinaryFilter,
        scratch: &mut [u64],
        dst: BinaryViewMut<'_, D>,
    ) -> Result<(), ImageError> {
        let shape = src.shape();
        if shape != dst.shape() {
            return Err(ImageError::Layout);
        }
        let src = src.into_packed().ok_or(ImageError::Layout)?;
        let dst = dst.into_packed().ok_or(ImageError::Layout)?;
        let scratch = scratch
            .get_mut(..self.packed_workspace_len(filter, shape)?)
            .ok_or(ImageError::Workspace)?;
        let shape = shape.spatial()?.extents().map(|n| n as usize);
        let [_, h, w] = shape;
        let area = h * w.div_ceil(64);
        // A whole pass borrows one contiguous volume. Subsequent inputs
        // were written by this plan, which clears all row padding.
        self.for_rank::<D>()?
            .run(filter, src, scratch, dst, |(op, pass), a, b| {
                let plane = |q: usize| &a[q * area..(q + 1) * area];
                for (z, out) in b.chunks_exact_mut(area).enumerate() {
                    pass.packed_plane(op, shape, z, plane, out);
                }
            });
        Ok(())
    }

    fn run<T: Copy>(
        self,
        filter: BinaryFilter,
        src: &[T],
        scratch: &mut [T],
        dst: &mut [T],
        apply: impl Fn((BinaryOp, BallPass), &[T], &mut [T]),
    ) {
        let mut plan = self.passes(filter);
        let Some(first) = plan.next() else {
            dst.copy_from_slice(src);
            return;
        };
        let (mut current, mut next) = if self.passes(filter).count() % 2 == 1 {
            (dst, scratch)
        } else {
            (scratch, dst)
        };
        apply(first, src, current);
        for pass in plan {
            apply(pass, current, next);
            std::mem::swap(&mut current, &mut next);
        }
    }
}

fn filter(op: Operation) -> crate::region::Result<BinaryFilter> {
    Ok(match op {
        Median => return Err(ImageError::Kernel),
        Minimum | Maximum => BinaryFilter::Erode,
        Dilation => BinaryFilter::Dilate,
        Opening | WhiteTophat => BinaryFilter::Open,
        Closing | BlackTophat => BinaryFilter::Close,
    })
}

impl Ball {
    flat_methods!(<T:GreySample,const D:usize>);

    /// Return the number of scratch elements needed to filter an image with this ball.
    /// Multiple passes alternate between the destination and one borrowed work volume.
    ///
    /// # Arguments
    ///
    /// * `op` — Requested rank or morphology operation.
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn required_workspace<const D: usize>(
        &self,
        op: Operation,
        shape: Shape<D>,
    ) -> crate::region::Result<usize> {
        let ball = self.for_rank::<D>()?;
        let n = shape.elements()?;
        Ok(if ball.passes(filter(op)?).nth(1).is_some() {
            n
        } else {
            0
        })
    }

    /// Apply the selected morphological filter to a dense volume using this ball and zero
    /// exterior at every pass. Maximum uses the erosion offsets. Dilation reflects them.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `op` — Requested rank or morphology operation.
    /// * `work` — Exclusive element storage sized by required_workspace for this operation and
    ///   shape. Reuse after the call returns.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn apply_with_workspace<T: GreySample, const D: usize>(
        &self,
        src: View<T, D>,
        op: Operation,
        work: &mut [T],
        mut dst: ViewMut<T, D>,
    ) -> crate::region::Result<()> {
        let shape = src.shape();
        let (src, dst) = dense_pair(src, &mut dst)?;
        if !T::TOPHAT && matches!(op, WhiteTophat | BlackTophat) {
            return Err(ImageError::Kernel);
        }
        let work = work
            .get_mut(..self.required_workspace(op, shape)?)
            .ok_or(ImageError::Workspace)?;
        let [_, h, w] = shape.spatial()?.local_extents()?;
        let area = h * w;
        self.for_rank::<D>()?
            .run(filter(op)?, src, work, dst, |(kind, pass), a, b| {
                for (z, out) in b.chunks_exact_mut(area).enumerate() {
                    pass.extrema(
                        kind,
                        kind == BinaryOp::Dilate || op == Maximum,
                        z,
                        w,
                        |q| a.get(q.checked_mul(area)?..)?.get(..area),
                        out,
                    );
                }
            });
        if matches!(op, WhiteTophat | BlackTophat) {
            for (v, &s) in dst.iter_mut().zip(src) {
                *v = if op == WhiteTophat {
                    s.difference(*v)
                } else {
                    v.difference(s)
                };
            }
        }
        Ok(())
    }
}
