use super::{append, fraction};
use crate::{region::Result, ImageError, Point3, Scalar, SurfaceMesh, Triangle, View};

// The subdivision and explicit padded path follow StackProcessing's StackMesh.fs
// at 08fa6071 (MPL-2.0). Each tetrahedron includes the body diagonal 0–6.
pub(super) const TETS: [[usize; 4]; 6] = [
    [0, 5, 1, 6],
    [0, 1, 2, 6],
    [0, 2, 3, 6],
    [0, 3, 7, 6],
    [0, 7, 4, 6],
    [0, 4, 5, 6],
];
const MAX_PER_CELL: usize = 2 * TETS.len();

/// Progress through a contour or surface scan. No input borrow survives the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshBatch {
    /// Number of initialized segments or triangles in the output prefix.
    pub written: usize,
    /// First unprocessed cell for the same input, or None when complete.
    pub next_cell: Option<usize>,
}

impl<T: Scalar> View<'_, T, 3> {
    /// Extract an isosurface from a scalar volume as ordered triangles in XYZ voxel coordinates.
    /// Split each cell into six tetrahedra, interpolating the level on crossing edges.
    /// A one-sample zero exterior closes positive-level objects at all six faces.
    /// The returned list can be large. For fixed storage use [marching_tetrahedra_padded_plane_into].
    ///
    /// * `self` — Contiguous finite samples at the origin in ZYX array order.
    /// * `iso` — Finite isovalue. Values at or above it are inside. Ties can
    ///   produce degenerate triangles, which are retained.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{Shape, View};
    /// let src = View::new(&[1_u8], Shape::new([1, 1, 1])?)?;
    /// let faces = src.marching_tetrahedra_padded(0.5)?;
    /// assert_eq!(faces.len(), 24); // true
    /// # Ok(())
    /// # }
    /// ```
    pub fn marching_tetrahedra_padded(self, iso: f64) -> Result<Vec<Triangle<f64>>> {
        let mut result = Vec::new();
        volume::<true, _>(self, iso, 0, usize::MAX, |face| append(&mut result, face))?;
        Ok(result)
    }

    /// Extract a padded isosurface one batch at a time, including the virtual zero border.
    ///
    /// * `iso` — Finite level as in [Self::marching_tetrahedra_padded].
    /// * `first_cell` — Zero or [MeshBatch::next_cell] for this padded volume.
    /// * `dst` — At least 12 triangles. Discard a failed batch.
    pub fn marching_tetrahedra_padded_into(
        self,
        iso: f64,
        first_cell: usize,
        dst: &mut [Triangle<f64>],
    ) -> Result<MeshBatch> {
        volume::<true, _>(self, iso, first_cell, dst.len(), super::writer(dst))
    }
}

/// Extract a bounded batch of isosurface triangles between two independent XY planes.
/// Cells are visited in row order, including a virtual zero border. A cell is
/// never split across calls. No heap storage or expanded planes are needed.
///
/// * `planes` — Lower and upper contiguous, origin-zero YX views of equal
///   shape. Use None for one exterior plane at the first or last Z face.
/// * `origins` — Global XYZ positions of pixel (0,0) on both planes, including
///   any exterior plane. Use integral indices within ±2^52 including padding.
/// * `iso` — Finite isovalue. Samples must be finite. Discard the current
///   batch if a nonfinite sample is encountered during extraction.
/// * `first_cell` — Start at zero, then pass [MeshBatch::next_cell] for the
///   same pair until it is None.
/// * `dst` — At least 12 triangles, enough for one complete cell. Only
///   the first [MeshBatch::written] entries change on success.
pub fn marching_tetrahedra_padded_plane_into<T: Scalar>(
    planes: [Option<View<T, 2>>; 2],
    origins: [Point3<f64>; 2],
    iso: f64,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch> {
    let [lower, upper] = planes;
    let shape = lower.or(upper).ok_or(ImageError::Coverage)?.shape();
    let a = lower.map(|p| p.packed_for(shape)).transpose()?;
    let b = upper.map(|p| p.packed_for(shape)).transpose()?;
    let capacity = dst.len();
    let mut targets = dst.iter_mut();
    visit::<true, _>(
        [a, b],
        shape.local_extents()?,
        origins,
        iso,
        first_cell,
        capacity,
        |face| {
            *targets.next().ok_or(ImageError::Buffer)? = face;
            Ok(())
        },
    )
}

impl<T: Scalar> View<'_, T, 3> {
    /// Trace the zero level of a signed volume within its measured domain.
    /// Interpolate each sign-changing edge in Float64. Zero belongs to the
    /// nonnegative side. Skip collapsed faces and leave the perimeter open.
    ///
    /// * `self` — Contiguous origin-zero ZYX view with finite samples.
    ///   Singleton axes give an empty mesh. Use [zero_surface_plane_into]
    ///   to bound output storage independently of the volume.
    pub fn zero_surface(self) -> Result<SurfaceMesh<f64>> {
        Ok(SurfaceMesh {
            triangles: self.marching_tetrahedra(0.)?,
        })
    }

    /// Trace the open zero surface into caller storage with the same rules as [Self::zero_surface].
    ///
    /// * `first_cell` — Zero or [MeshBatch::next_cell] in this volume.
    /// * `dst` — At least 12 triangles. Discard a failed batch.
    pub fn zero_surface_into(
        self,
        first_cell: usize,
        dst: &mut [Triangle<f64>],
    ) -> Result<MeshBatch> {
        self.marching_tetrahedra_into(0., first_cell, dst)
    }

    /// Extract the measured level surface, leaving cuts at the image boundary open.
    /// Normals point out of the region at or above the level. Use [Self::surface_caps]
    /// separately if a closed display surface is desired.
    ///
    /// * `self` — Finite, contiguous ZYX samples at local origin zero.
    /// * `iso` — Finite level to locate by piecewise linear interpolation.
    pub fn marching_tetrahedra(self, iso: f64) -> Result<Vec<Triangle<f64>>> {
        let mut result = Vec::new();
        volume::<false, _>(self, iso, 0, usize::MAX, |face| append(&mut result, face))?;
        Ok(result)
    }

    /// Extract complete cells of an open isosurface into a reusable triangle buffer.
    ///
    /// * `iso` — Finite level as in [Self::marching_tetrahedra].
    /// * `first_cell` — Zero or [MeshBatch::next_cell] in this volume.
    /// * `dst` — At least 12 triangles. Discard a failed batch.
    pub fn marching_tetrahedra_into(
        self,
        iso: f64,
        first_cell: usize,
        dst: &mut [Triangle<f64>],
    ) -> Result<MeshBatch> {
        volume::<false, _>(self, iso, first_cell, dst.len(), super::writer(dst))
    }
}

fn volume<const PAD: bool, T: Scalar>(
    src: View<T, 3>,
    iso: f64,
    first: usize,
    capacity: usize,
    mut emit: impl FnMut(Triangle<f64>) -> Result<()>,
) -> Result<MeshBatch> {
    if !iso.is_finite() {
        return Err(ImageError::Kernel);
    }
    let [depth, h, w] = src.shape().local_extents()?;
    let data = src.into_packed()?;
    let [layers, rows, cols] = [depth, h, w].map(|n| if PAD { n + 1 } else { n - 1 });
    let per = rows.checked_mul(cols).ok_or(ImageError::Overflow)?;
    let count = per.checked_mul(layers).ok_or(ImageError::Overflow)?;
    super::validate_batch(first, count, capacity, MAX_PER_CELL)?;
    let area = h * w;
    let plane = |z: usize| &data[z * area..(z + 1) * area];
    let mut written = 0;
    let mut cursor = first;
    while cursor < count {
        if capacity - written < MAX_PER_CELL {
            break;
        }
        let layer = cursor / per;
        let upper = layer + usize::from(!PAD);
        let planes = [
            upper.checked_sub(1).map(plane),
            (upper < depth).then(|| plane(upper)),
        ];
        let origins = pair(Point3 {
            x: 0.,
            y: 0.,
            z: upper as f64 - 1.,
        });
        let b = visit::<PAD, _>(
            planes,
            [h, w],
            origins,
            iso,
            cursor % per,
            capacity - written,
            &mut emit,
        )?;
        written += b.written;
        cursor = layer * per + b.next_cell.unwrap_or(per);
    }
    Ok(MeshBatch {
        written,
        next_cell: (cursor < count).then_some(cursor),
    })
}

pub(super) fn pair(origin: Point3<f64>) -> [Point3<f64>; 2] {
    [
        origin,
        Point3 {
            z: origin.z + 1.,
            ..origin
        },
    ]
}

/// Extract a bounded batch of zero-level triangles between adjacent XY planes.
/// Share one sample at each tile seam and visit each unpadded cell once.
///
/// * `planes` — Lower and upper contiguous local YX views of equal shape.
///   Discard this batch if a nonfinite sample is encountered.
/// * `origin` — Global XYZ index of the first lower sample. Keep both
///   planes inside ±2^52.
/// * `first_cell` — Start at zero, then resume at [MeshBatch::next_cell]
///   in the same pair until complete.
/// * `dst` — At least 12 faces. Use only the first [MeshBatch::written].
pub fn zero_surface_plane_into<T: Scalar>(
    planes: [View<T, 2>; 2],
    origin: Point3<f64>,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch> {
    marching_tetrahedra_plane_into(planes, origin, 0., first_cell, dst)
}

/// Trace the measured isosurface between two adjacent planes without padding.
/// Each batch contains whole cells. Discard a failed batch on nonfinite data.
///
/// * `planes` — Lower and upper aligned contiguous YX planes, locally based at zero.
/// * `origin` — Integral global XYZ location of the first lower sample.
/// * `iso` — Finite level. Samples at or above it are inside.
/// * `first_cell` — Zero or the previous continuation on this pair.
/// * `dst` — At least 12 triangles. Only the reported prefix is initialized.
pub fn marching_tetrahedra_plane_into<T: Scalar>(
    planes: [View<T, 2>; 2],
    origin: Point3<f64>,
    iso: f64,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch> {
    let [a, b] = planes;
    let shape = a.shape();
    let planes = [Some(a.into_packed()?), Some(b.packed_for(shape)?)];
    let capacity = dst.len();
    let mut targets = dst.iter_mut();
    visit::<false, _>(
        planes,
        shape.local_extents()?,
        pair(origin),
        iso,
        first_cell,
        capacity,
        |t| {
            *targets.next().ok_or(ImageError::Buffer)? = t;
            Ok(())
        },
    )
}

pub(super) fn validate_origins<const PAD: bool>(
    origins: [Point3<f64>; 2],
    [h, w]: [usize; 2],
) -> Result<()> {
    let limit = (1_u64 << 52) as f64;
    let offset = usize::from(!PAD);
    let pad = usize::from(PAD);
    for p in origins {
        if p.xyz()
            .iter()
            .any(|n| !n.is_finite() || n.fract() != 0. || n.abs() > limit)
            || p.x - (pad as f64) < -limit
            || p.y - (pad as f64) < -limit
            || p.x + (w - offset) as f64 > limit
            || p.y + (h - offset) as f64 > limit
        {
            return Err(ImageError::Bounds);
        }
    }
    Ok(())
}

fn visit<const PAD: bool, T: Scalar>(
    planes: [Option<&[T]>; 2],
    [h, w]: [usize; 2],
    origins: [Point3<f64>; 2],
    iso: f64,
    first: usize,
    capacity: usize,
    mut emit: impl FnMut(Triangle<f64>) -> Result<()>,
) -> Result<MeshBatch> {
    if !iso.is_finite() {
        return Err(ImageError::Kernel);
    }
    if capacity < MAX_PER_CELL {
        return Err(ImageError::Buffer);
    }
    validate_origins::<PAD>(origins, [h, w])?;
    let offset = usize::from(!PAD);
    let pad = usize::from(PAD);
    let stride = w - offset + pad;
    let cells = (h - offset + pad)
        .checked_mul(stride)
        .ok_or(ImageError::Overflow)?;
    if cells == 0 && first == 0 {
        return Ok(MeshBatch {
            written: 0,
            next_cell: None,
        });
    }
    if first >= cells {
        return Err(ImageError::Bounds);
    }
    let mut written = 0;
    let mut start = first % stride + offset;
    for y in first / stride + offset..=h - offset {
        // Borrow four source rows once. Each step retains the previous right face.
        let rows = planes.map(|plane| {
            let row = |i: usize| plane.and_then(|data| data.get(i * w..i * w + w));
            [
                if y == 0 { None } else { row(y - 1) },
                if y == h { None } else { row(y) },
            ]
        });
        let column = |x: usize| rows.map(|pair| pair.map(|r| r.map_or(0., |p| p[x].into())));
        let mut left = if start == 0 {
            [[0.; 2]; 2]
        } else {
            column(start - 1)
        };
        for x in start..=w - offset {
            if capacity - written < MAX_PER_CELL {
                return Ok(MeshBatch {
                    written,
                    next_cell: Some((y - offset) * stride + (x - offset)),
                });
            }
            let right = if x == w { [[0.; 2]; 2] } else { column(x) };
            let [[a, d], [e, h]] = left;
            let [[b, c], [f, g]] = right;
            left = right;
            let v = [a, b, c, d, e, f, g, h];
            if !T::IS_INTEGER && v.iter().any(|v| !v.is_finite()) {
                return Err(ImageError::Kernel);
            }
            let inside = v.map(|value| value >= iso);
            if inside.iter().all(|&b| b == inside[0]) {
                continue;
            }
            let point = |i: usize| {
                let p = origins[i / 4];
                Point3 {
                    x: p.x + (x as f64 - 1.) + f64::from(matches!(i % 4, 1 | 2)),
                    y: p.y + (y as f64 - 1.) + f64::from(i % 4 >= 2),
                    z: p.z,
                }
            };
            let points = std::array::from_fn(point);
            written += polygonize::<PAD>(points, v, inside, iso, &mut emit)?;
        }
        start = offset;
    }
    Ok(MeshBatch {
        written,
        next_cell: None,
    })
}

pub(super) fn interpolate<const PAD: bool>(
    p: Point3<f64>,
    q: Point3<f64>,
    a: f64,
    b: f64,
    iso: f64,
) -> Point3<f64> {
    let t = fraction::<PAD>(a, b, iso);
    Point3 {
        x: p.x + t * (q.x - p.x),
        y: p.y + t * (q.y - p.y),
        z: p.z + t * (q.z - p.z),
    }
}

fn polygonize<const PAD: bool>(
    points: [Point3<f64>; 8],
    v: [f64; 8],
    inside: [bool; 8],
    iso: f64,
    emit: &mut impl FnMut(Triangle<f64>) -> Result<()>,
) -> Result<usize> {
    let edge = |i: usize, j: usize| {
        let (i, j) = if PAD || inside[i] { (i, j) } else { (j, i) };
        interpolate::<PAD>(points[i], points[j], v[i], v[j], iso)
    };
    let mut count = 0;
    let mut output = |t: Triangle<f64>| -> Result<()> {
        if PAD || (t.a != t.b && t.b != t.c && t.a != t.c) {
            emit(t)?;
            count += 1;
        }
        Ok(())
    };
    for tet in TETS {
        let mut sides = [[0; 4]; 2];
        let mut sizes = [0; 2];
        for i in tet {
            let k = usize::from(inside[i]);
            sides[k][sizes[k]] = i;
            sizes[k] += 1;
        }
        let flip_pair = !PAD && inside[tet[0]] != inside[tet[2]];
        let [outside, inside] = sides;
        match sizes[1] {
            1 | 3 => {
                let (i, [a, b, c, _]) = if sizes[1] == 1 {
                    (inside[0], outside)
                } else {
                    (outside[0], inside)
                };
                // Moving the isolated vertex to the front changes orientation
                // for odd positions in a positively oriented tetrahedron.
                let odd = tet[1] == i || tet[3] == i;
                let (b, c) = if (sizes[1] == 1) ^ (!PAD && odd) {
                    (b, c)
                } else {
                    (c, b)
                };
                output(Triangle {
                    a: edge(i, a),
                    b: edge(i, b),
                    c: edge(i, c),
                })?;
            }
            2 => {
                let [i, j, _, _] = inside;
                let [k, l, _, _] = outside;
                // The two-inside split needs reversed winding for even
                // permutations of the grouped vertices (i,j,k,l).
                let oriented = |a, b, c| {
                    if flip_pair {
                        Triangle { a, b: c, c: b }
                    } else {
                        Triangle { a, b, c }
                    }
                };
                let (a, c) = (edge(i, k), edge(j, l));
                output(oriented(a, edge(j, k), c))?;
                output(oriented(a, c, edge(i, l)))?;
            }
            _ => {}
        }
    }
    Ok(count)
}
