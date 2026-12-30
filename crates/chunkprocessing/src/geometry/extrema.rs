//! Locate strict extrema in a 3D response image or across adjacent scales.
//!
//! Compute scores with [crate::derivatives] first. Use [View::fast_extrema] or
//! [View::scale_extrema] for a coordinate list. The plane calls write offsets
//! into caller storage and need only three consecutive Z planes per scale.

use crate::{region::Result, ImageError, Point2, Point3, Shape, View};

use super::{append, writer, CriticalKind, ExtremaBatch};

impl View<'_, f32, 3> {
    /// Find peaks and troughs in a 3D response image. A peak must exceed all
    /// its neighbors and a trough must be lower than all of them. A tie rejects
    /// the candidate even when it meets the inclusive threshold.
    /// Return zero-based [Point3] voxel locations in scan order (X fastest), excluding
    /// all six faces. Use [Point3::xyz] for Cartesian coordinates or [Point3::zyx] for indexing.
    /// Only the result list allocates. Use [fast_extrema_plane_into] for fixed storage.
    ///
    /// * `self` — Contiguous Float32 volume at the origin.
    /// * `kind` — Maximum or Minimum selects one polarity. Unknown selects both.
    ///   Saddle and Degenerate require curvature and are rejected.
    /// * `threshold` — Inclusive lower bound for peaks, upper bound for troughs,
    ///   or lower bound on magnitude for Unknown. NaN selects
    ///   nothing. Ignore NaN neighbors and exclude NaN centers.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{geometry::CriticalKind, Shape, View};
    /// let mut scores = [0_f32; 60];
    /// scores[33] = 5.;
    /// let src = View::new(&scores, Shape::new([3, 4, 5])?)?;
    /// let peaks = src.fast_extrema(CriticalKind::Maximum, 5.)?;
    /// assert_eq!(peaks[0].xyz(), [3, 2, 1]); // true
    /// assert_eq!(peaks[0].zyx(), [1, 2, 3]); // true
    /// # Ok(())
    /// # }
    /// ```
    pub fn fast_extrema(self, kind: CriticalKind, threshold: f64) -> Result<Vec<Point3<usize>>> {
        let mut points = Vec::new();
        coordinates([None, None], self, kind, threshold, 0, usize::MAX, |p| {
            append(&mut points, p)
        })?;
        Ok(points)
    }

    /// Write strict voxel peaks or troughs into a reusable coordinate buffer.
    ///
    /// * `kind`, `threshold` — Same rules as [Self::fast_extrema].
    /// * `first_cell` — Zero or [ExtremaBatch::next_cell], counting only interior voxels, X fastest.
    /// * `dst` — At least one XYZ point. Only the returned prefix changes.
    pub fn fast_extrema_into(
        self,
        kind: CriticalKind,
        threshold: f64,
        first_cell: usize,
        dst: &mut [Point3<usize>],
    ) -> Result<ExtremaBatch> {
        coordinates(
            [None, None],
            self,
            kind,
            threshold,
            first_cell,
            dst.len(),
            writer(dst),
        )
    }

    /// Find strict peaks and troughs at one scale of a 3D response pyramid.
    /// Return zero-based [Point3] locations at the current scale in scan order
    /// (X fastest), excluding all six spatial faces.
    /// Compare with 80 neighbors, or 53 at a scale endpoint. Ties fail, NaN
    /// centers fail and NaN neighbors do not veto. Only the result list allocates.
    ///
    /// * `lower` — Previous volume, or None at the first scale.
    /// * `self` — Response volume to test. All views must be contiguous at
    ///   the origin and have the same shape.
    /// * `upper` — Next volume, or None at the last scale. Supply at least one adjacent scale.
    /// * `contrast` — Inclusive, finite, nonnegative lower bound on absolute response.
    pub fn scale_extrema(
        self,
        lower: Option<View<f32, 3>>,
        upper: Option<View<f32, 3>>,
        contrast: f64,
    ) -> Result<Vec<Point3<usize>>> {
        check_scale(lower.is_some() || upper.is_some(), contrast)?;
        let mut points = Vec::new();
        coordinates(
            [lower, upper],
            self,
            CriticalKind::Unknown,
            contrast,
            0,
            usize::MAX,
            |p| append(&mut points, p),
        )?;
        Ok(points)
    }

    /// Write strict scale-space extrema at this scale into a reusable coordinate buffer.
    ///
    /// * `lower`, `upper` — Matching adjacent volumes. Supply at least one.
    /// * `contrast` — Finite nonnegative absolute threshold as in [Self::scale_extrema].
    /// * `first_cell` — Zero or [ExtremaBatch::next_cell] for this scale.
    /// * `dst` — At least one XYZ point. Only the returned prefix changes.
    pub fn scale_extrema_into(
        self,
        lower: Option<View<f32, 3>>,
        upper: Option<View<f32, 3>>,
        contrast: f64,
        first_cell: usize,
        dst: &mut [Point3<usize>],
    ) -> Result<ExtremaBatch> {
        check_scale(lower.is_some() || upper.is_some(), contrast)?;
        coordinates(
            [lower, upper],
            self,
            CriticalKind::Unknown,
            contrast,
            first_cell,
            dst.len(),
            writer(dst),
        )
    }
}

fn check_scale(has_neighbor: bool, contrast: f64) -> Result<()> {
    if !has_neighbor || !contrast.is_finite() || contrast < 0. {
        return Err(ImageError::Kernel);
    }
    Ok(())
}

fn coordinates<'a>(
    [lower, upper]: [Option<View<'a, f32, 3>>; 2],
    current: View<'a, f32, 3>,
    kind: CriticalKind,
    threshold: f64,
    first: usize,
    capacity: usize,
    mut emit: impl FnMut(Point3<usize>) -> Result<()>,
) -> Result<ExtremaBatch> {
    if matches!(kind, CriticalKind::Saddle | CriticalKind::Degenerate) {
        return Err(ImageError::Kernel);
    }
    let shape = current.shape();
    let [depth, h, w] = shape.local_extents()?;
    let current = current.into_packed()?;
    let lower = lower.map(|v| v.packed_for(shape)).transpose()?;
    let upper = upper.map(|v| v.packed_for(shape)).transpose()?;
    let per = h.saturating_sub(2) * w.saturating_sub(2);
    let count = depth.saturating_sub(2) * per;
    super::validate_batch(first, count, capacity, 1)?;
    let mut batch = ExtremaBatch {
        written: 0,
        next_cell: None,
    };
    if count == 0 || threshold.is_nan() {
        return Ok(batch);
    }
    let area = h * w;
    let mut start = first % per;
    for z in first / per + 1..depth - 1 {
        let planes = |data: &'a [f32]| {
            std::array::from_fn(|i| {
                let start = (z - 1 + i) * area;
                &data[start..start + area]
            })
        };
        let neighborhood: Neighborhood<3> = Neighborhood {
            current: planes(current),
            lower: lower.map(planes),
            upper: upper.map(planes),
        };
        let next = neighborhood.visit([h, w], kind, threshold, start, |i| {
            emit(Point3 {
                x: i % w,
                y: i / w,
                z,
            })?;
            batch.written += 1;
            Ok(batch.written < capacity)
        })?;
        if let Some(local) = next {
            let cursor = (z - 1) * per + local;
            batch.next_cell = (cursor < count).then_some(cursor);
            break;
        }
        start = 0;
    }
    Ok(batch)
}

/// Find strict spatial extrema in the center of three response planes.
/// Return the number of row-major offsets `y * width + x` written, skipping the XY border.
///
/// * `planes` — Previous, center and next response planes in Z order. Supply real neighbors.
/// * `shape` — Common YX dimensions of every response plane.
/// * `kind` — Maximum or Minimum selects one polarity. Unknown selects both.
///   Saddle and Degenerate require curvature and are rejected.
/// * `threshold` — Inclusive cutoff as in [View::fast_extrema]. Ties fail.
/// * `indices` — Reserve one i32 per interior pixel. Only the returned prefix changes.
pub fn fast_extrema_plane_into(
    planes: [&[f32]; 3],
    shape: Shape<2>,
    kind: CriticalKind,
    threshold: f64,
    indices: &mut [i32],
) -> Result<usize> {
    Neighborhood {
        current: planes,
        lower: None,
        upper: None,
    }
    .offsets(shape, kind, threshold, indices)
}

/// Find strict peaks and troughs across space and scale in precomputed response planes.
/// Return the number of row-major XY offsets written for the current scale and center Z plane.
/// See [View::scale_extrema] for neighborhood and tie rules.
///
/// * `lower` — Three Z planes at the previous scale, or None at the first scale.
/// * `current` — Previous, center and next Z planes at this scale.
/// * `upper` — Next scale, or None at the final scale. Supply at least one adjacent scale.
/// * `shape` — Common YX dimensions of every response plane.
/// * `contrast` — Inclusive, finite, nonnegative lower bound on absolute response.
/// * `indices` — Reserve one i32 per interior pixel. Only the returned prefix changes.
pub fn scale_extrema_plane_into(
    lower: Option<[&[f32]; 3]>,
    current: [&[f32]; 3],
    upper: Option<[&[f32]; 3]>,
    shape: Shape<2>,
    contrast: f64,
    indices: &mut [i32],
) -> Result<usize> {
    check_scale(lower.is_some() || upper.is_some(), contrast)?;
    Neighborhood {
        current,
        lower,
        upper,
    }
    .offsets(shape, CriticalKind::Unknown, contrast, indices)
}

struct Neighborhood<'a, const N: usize = 3> {
    current: [&'a [f32]; N],
    lower: Option<[&'a [f32]; N]>,
    upper: Option<[&'a [f32]; N]>,
}

impl<const N: usize> Neighborhood<'_, N> {
    fn offsets(
        &self,
        shape: Shape<2>,
        kind: CriticalKind,
        threshold: f64,
        indices: &mut [i32],
    ) -> Result<usize> {
        let [h, w] = shape.local_extents()?;
        let area = h * w;
        if area - 1 > i32::MAX as usize {
            return Err(ImageError::Extent);
        }
        if [Some(self.current), self.lower, self.upper]
            .iter()
            .flatten()
            .flatten()
            .any(|p| p.len() != area)
            || indices.len() < h.saturating_sub(2) * w.saturating_sub(2)
        {
            return Err(ImageError::Buffer);
        }
        let mut count = 0;
        self.visit([h, w], kind, threshold, 0, |i| {
            indices[count] = i as i32;
            count += 1;
            Ok(true)
        })?;
        Ok(count)
    }

    fn visit(
        &self,
        dims: [usize; 2],
        kind: CriticalKind,
        threshold: f64,
        first: usize,
        emit: impl FnMut(usize) -> Result<bool>,
    ) -> Result<Option<usize>> {
        // CPU tuning: select the comparison once per plane. A one-sided search
        // needs no scale checks and can reject a candidate on the first blocking row.
        match kind {
            CriticalKind::Maximum => self.scan::<true, false>(dims, threshold, first, emit),
            CriticalKind::Minimum => self.scan::<false, true>(dims, threshold, first, emit),
            CriticalKind::Unknown => self.scan::<true, true>(dims, threshold, first, emit),
            CriticalKind::Saddle | CriticalKind::Degenerate => Err(ImageError::Kernel),
        }
    }

    fn scan<const HIGH: bool, const LOW: bool>(
        &self,
        [h, w]: [usize; 2],
        threshold: f64,
        first: usize,
        mut emit: impl FnMut(usize) -> Result<bool>,
    ) -> Result<Option<usize>> {
        if w < 3 || h < 3 {
            return Ok(None);
        }
        let mut start_x = 1 + first % (w - 2);
        for y in 1 + first / (w - 2)..h - 1 {
            'candidate: for x in start_x..w - 1 {
                let i = y * w + x;
                let v = self.current[N / 2][i];
                let qualifies = if HIGH && LOW {
                    f64::from(v.abs()) >= threshold
                } else if HIGH {
                    f64::from(v) >= threshold
                } else {
                    f64::from(v) <= threshold
                };
                if !qualifies {
                    continue;
                }
                let (mut high, mut low) = (HIGH, LOW);
                for (z, p) in self.current.iter().enumerate() {
                    for row in [i - w, i, i + w] {
                        let other = z != N / 2 || row != i;
                        if high && (p[row - 1] >= v || (other && p[row] >= v) || p[row + 1] >= v) {
                            high = false;
                        }
                        if low && (p[row - 1] <= v || (other && p[row] <= v) || p[row + 1] <= v) {
                            low = false;
                        }
                        if !high && !low {
                            continue 'candidate;
                        }
                    }
                }
                if HIGH && LOW {
                    for planes in [self.lower.as_ref(), self.upper.as_ref()]
                        .into_iter()
                        .flatten()
                    {
                        for p in planes {
                            for row in [i - w, i, i + w] {
                                if high && (p[row - 1] >= v || p[row] >= v || p[row + 1] >= v) {
                                    high = false;
                                }
                                if low && (p[row - 1] <= v || p[row] <= v || p[row + 1] <= v) {
                                    low = false;
                                }
                                if !high && !low {
                                    continue 'candidate;
                                }
                            }
                        }
                    }
                }
                if !emit(i)? {
                    return Ok(Some((y - 1) * (w - 2) + x));
                }
            }
            start_x = 1;
        }
        Ok(None)
    }
}

impl View<'_, f32, 2> {
    /// Find strict peaks or troughs relative to eight XY neighbors, excluding the border.
    /// The inclusive threshold is a minimum for peaks, a maximum for troughs,
    /// or a minimum absolute response for Unknown. Ties reject a candidate.
    pub fn fast_extrema(self, kind: CriticalKind, threshold: f64) -> Result<Vec<Point2<usize>>> {
        let mut points = Vec::new();
        coordinates_xy([None, None], self, kind, threshold, 0, usize::MAX, |p| {
            append(&mut points, p)
        })?;
        Ok(points)
    }

    /// Write strict XY peaks or troughs in scan order, using the same threshold as fast_extrema.
    /// Start at zero, then pass the returned next cell. Reserve at least one point.
    pub fn fast_extrema_into(
        self,
        kind: CriticalKind,
        threshold: f64,
        first_cell: usize,
        dst: &mut [Point2<usize>],
    ) -> Result<ExtremaBatch> {
        coordinates_xy(
            [None, None],
            self,
            kind,
            threshold,
            first_cell,
            dst.len(),
            writer(dst),
        )
    }

    /// Find strict spatial extrema that also beat all nine neighbors in each adjacent scale.
    /// Supply at least one adjacent packed XY image and a finite nonnegative minimum absolute contrast.
    pub fn scale_extrema(
        self,
        lower: Option<View<f32, 2>>,
        upper: Option<View<f32, 2>>,
        contrast: f64,
    ) -> Result<Vec<Point2<usize>>> {
        check_scale(lower.is_some() || upper.is_some(), contrast)?;
        let mut points = Vec::new();
        coordinates_xy(
            [lower, upper],
            self,
            CriticalKind::Unknown,
            contrast,
            0,
            usize::MAX,
            |p| append(&mut points, p),
        )?;
        Ok(points)
    }
    /// Write XY extrema across adjacent scales with the same contrast test as scale_extrema.
    /// Start at zero, resume at the next cell and reserve at least one point.
    pub fn scale_extrema_into(
        self,
        lower: Option<View<f32, 2>>,
        upper: Option<View<f32, 2>>,
        contrast: f64,
        first_cell: usize,
        dst: &mut [Point2<usize>],
    ) -> Result<ExtremaBatch> {
        check_scale(lower.is_some() || upper.is_some(), contrast)?;
        coordinates_xy(
            [lower, upper],
            self,
            CriticalKind::Unknown,
            contrast,
            first_cell,
            dst.len(),
            writer(dst),
        )
    }
}
fn coordinates_xy<'a>(
    [lower, upper]: [Option<View<'a, f32, 2>>; 2],
    current: View<'a, f32, 2>,
    kind: CriticalKind,
    threshold: f64,
    first: usize,
    capacity: usize,
    mut emit: impl FnMut(Point2<usize>) -> Result<()>,
) -> Result<ExtremaBatch> {
    let s = current.shape();
    let [h, w] = s.local_extents()?;
    let count = h.saturating_sub(2) * w.saturating_sub(2);
    super::validate_batch(first, count, capacity, 1)?;
    let plane = |v: View<'a, f32, 2>| v.packed_for(s).map(|p| [p]);
    let n = Neighborhood {
        current: plane(current)?,
        lower: lower.map(plane).transpose()?,
        upper: upper.map(plane).transpose()?,
    };
    let mut written = 0;
    let next = n.visit([h, w], kind, threshold, first, |i| {
        emit(Point2 { x: i % w, y: i / w })?;
        written += 1;
        Ok(written < capacity)
    })?;
    Ok(ExtremaBatch {
        written,
        next_cell: next.filter(|&c| c < count),
    })
}
