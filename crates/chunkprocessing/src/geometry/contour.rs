use super::{append, fraction, MeshBatch};
use crate::{region::Result, Curve, ImageError, Line, Point2, Scalar, View};

impl<T: Scalar> View<'_, T, 2> {
    /// Trace a signed image's zero crossings as subpixel XY segments.
    /// Each square is split from top left to bottom right, matching the XY
    /// faces of [View::zero_surface]. A segment ends at each triangle edge.
    /// No exterior samples are added. Zero is on the nonnegative side.
    ///
    /// * `self` — Contiguous origin-zero YX view with finite samples. A single
    ///   row or column produces an empty curve.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{Shape, View};
    /// let src = View::new(&[-1, 3, -1, 3], Shape::new([2, 2])?)?;
    /// let curve = src.zero_lines()?;
    /// assert_eq!(curve.segments.len(), 2); // true
    /// assert!(curve.segments.iter().all(|s| s.a.x == 0.25 && s.b.x == 0.25)); // true
    /// # Ok(())
    /// # }
    /// ```
    pub fn zero_lines(self) -> Result<Curve<Point2<f64>>> {
        let [height, width] = self.shape().local_extents()?;
        let data = self.into_packed()?;
        let mut curve = Curve::default();
        for y in 0..height - 1 {
            let start = y * width;
            let (top, bottom) = data[start..start + 2 * width].split_at(width);
            trace([top, bottom], Point2 { x: 0., y: y as f64 }, |line| {
                append(&mut curve.segments, line)
            })?;
        }
        Ok(curve)
    }

    /// Trace complete cells of the zero contour into a reusable segment buffer.
    ///
    /// * `first_cell` — Zero or [MeshBatch::next_cell] for this image, X fastest.
    /// * `dst` — At least two XY segments. Discard a failed batch.
    pub fn zero_lines_into(
        self,
        first_cell: usize,
        dst: &mut [Line<Point2<f64>>],
    ) -> Result<MeshBatch> {
        let [h, w] = self.shape().local_extents()?;
        let data = self.into_packed()?;
        let stride = w - 1;
        let count = (h - 1) * stride;
        super::validate_batch(first_cell, count, dst.len(), 2)?;
        let mut written = 0;
        let mut cursor = first_cell;
        while cursor < count && dst.len() - written >= 2 {
            let (y, x) = (cursor / stride, cursor % stride);
            let n = (stride - x).min((dst.len() - written) / 2);
            let start = y * w + x;
            let rows = [&data[start..=start + n], &data[start + w..=start + w + n]];
            written += zero_lines_rows_into(
                rows,
                Point2 {
                    x: x as f64,
                    y: y as f64,
                },
                &mut dst[written..],
            )?;
            cursor += n;
        }
        Ok(MeshBatch {
            written,
            next_cell: (cursor < count).then_some(cursor),
        })
    }
}

/// Trace the zero contour between two adjacent rows into caller storage.
/// Returns the number of segments written. Share one sample column between
/// horizontal tiles and one row between vertical tiles. No heap storage.
///
/// * `rows` — Upper then lower finite rows of equal nonzero length. Discard
///   this batch if a nonfinite sample is encountered.
/// * `origin` — Global XY index of the first upper sample. Keep the entire
///   tile within ±2^52.
/// * `dst` — Space for two segments per cell, or 2 × (width − 1).
pub fn zero_lines_rows_into<T: Scalar>(
    rows: [&[T]; 2],
    origin: Point2<f64>,
    dst: &mut [Line<Point2<f64>>],
) -> Result<usize> {
    let w = rows[0].len();
    if w == 0 || rows[1].len() != w || dst.len() / 2 < w - 1 {
        return Err(ImageError::Buffer);
    }
    let limit = (1_u64 << 52) as f64;
    if origin
        .xy()
        .iter()
        .any(|v| v.fract() != 0. || v.abs() > limit)
        || origin.x + (w - 1) as f64 > limit
        || origin.y + 1. > limit
    {
        return Err(ImageError::Bounds);
    }
    let mut written = 0;
    trace(rows, origin, |line| {
        dst[written] = line;
        written += 1;
        Ok(())
    })?;
    Ok(written)
}

fn trace<T: Scalar>(
    [top, bottom]: [&[T]; 2],
    origin: Point2<f64>,
    mut emit: impl FnMut(Line<Point2<f64>>) -> Result<()>,
) -> Result<()> {
    for (x, (a, b)) in top.windows(2).zip(bottom.windows(2)).enumerate() {
        let values: [f64; 4] = [a[0].into(), a[1].into(), b[1].into(), b[0].into()];
        if !T::IS_INTEGER && values.iter().any(|v| !v.is_finite()) {
            return Err(ImageError::Kernel);
        }
        let inside = values.map(|v| v >= 0.);
        if inside.iter().all(|s| *s == inside[0]) {
            continue;
        }
        let x = origin.x + x as f64;
        let y = origin.y;
        let points = [(x, y), (x + 1., y), (x + 1., y + 1.), (x, y + 1.)];
        let edge = |i: usize, j: usize| {
            let (i, j) = if inside[i] { (i, j) } else { (j, i) };
            let t = fraction::<false>(values[i], values[j], 0.);
            let (x, y) = points[i];
            Point2 {
                x: x + t * (points[j].0 - x),
                y: y + t * (points[j].1 - y),
            }
        };
        for [i, j, k] in [[0, 1, 2], [0, 2, 3]] {
            let (a, b, c) = if inside[i] == inside[j] {
                if inside[i] == inside[k] {
                    continue;
                }
                (k, i, j)
            } else if inside[i] == inside[k] {
                (j, k, i)
            } else {
                (i, j, k)
            };
            let line = Line {
                a: edge(a, b),
                b: edge(a, c),
            };
            if line.a != line.b {
                emit(line)?;
            }
        }
    }
    Ok(())
}
