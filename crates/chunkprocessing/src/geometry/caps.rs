use super::{
    append,
    surface::{interpolate, pair, validate_origins},
    MeshBatch,
};
use crate::{region::Result, ImageError, Point3, Scalar, Triangle, View};

/// Physical image face to cap for display. Never cap an internal tile seam.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceFace {
    /// First column.
    MinX,
    /// Last column.
    MaxX,
    /// First row.
    MinY,
    /// Last row.
    MaxY,
    /// First plane.
    MinZ,
    /// Last plane.
    MaxZ,
}

impl<T: Scalar> View<'_, T, 3> {
    /// Generate only the additional triangles needed to close the selected
    /// region on the six image faces for visualization. Append them to
    /// [Self::marching_tetrahedra] output after measuring the open surface.
    /// Clipping uses the original samples so holes and disconnected regions
    /// are preserved. A singleton dimension has no volumetric cells.
    ///
    /// * `self` — Same contiguous ZYX field as the measured surface.
    /// * `iso` — Same finite level. Cap the side at or above this value.
    pub fn surface_caps(self, iso: f64) -> Result<Vec<Triangle<f64>>> {
        let mut result = Vec::new();
        caps(self, iso, 0, usize::MAX, |face| append(&mut result, face))?;
        Ok(result)
    }

    /// Generate display caps in the same order as [Self::surface_caps], using a fixed buffer.
    ///
    /// * `iso` — Same finite level as the open surface.
    /// * `first_cell` — Zero or [MeshBatch::next_cell] for this scan of the boundary.
    /// * `dst` — At least four triangles. Discard a failed batch.
    pub fn surface_caps_into(
        self,
        iso: f64,
        first_cell: usize,
        dst: &mut [Triangle<f64>],
    ) -> Result<MeshBatch> {
        caps(self, iso, first_cell, dst.len(), super::writer(dst))
    }
}

fn caps<T: Scalar>(
    src: View<T, 3>,
    iso: f64,
    first: usize,
    capacity: usize,
    mut emit: impl FnMut(Triangle<f64>) -> Result<()>,
) -> Result<MeshBatch> {
    use SurfaceFace::*;
    if !iso.is_finite() {
        return Err(ImageError::Kernel);
    }
    let [depth, h, w] = src.shape().local_extents()?;
    let data = src.into_packed()?;
    let mut batch = MeshBatch {
        written: 0,
        next_cell: None,
    };
    if depth == 1 || h == 1 || w == 1 {
        super::validate_batch(first, 0, capacity, 4)?;
        return Ok(batch);
    }
    let end = (h - 1) * (w - 1);
    let sides = 2 * ((h - 1) + (w - 1));
    let total = sides
        .checked_mul(depth - 1)
        .and_then(|n| n.checked_add(2 * end))
        .ok_or(ImageError::Overflow)?;
    super::validate_batch(first, total, capacity, 4)?;
    // The first pair owns MinZ after its four side strips. The last owns MaxZ.
    let layer = (first.saturating_sub(end) / sides).min(depth - 2);
    let mut base = layer * sides + if layer > 0 { end } else { 0 };
    let area = h * w;
    for z in layer..depth - 1 {
        let start = z * area;
        let (a, b) = data[start..start + 2 * area].split_at(area);
        let strip = Strip {
            planes: [a, b],
            shape: [h, w],
            origin: Point3 {
                x: 0.,
                y: 0.,
                z: z as f64,
            },
            iso,
        };
        for face in [MinX, MaxX, MinY, MaxY, MinZ, MaxZ] {
            if (face == MinZ && z != 0) || (face == MaxZ && z != depth - 2) {
                continue;
            }
            let n = strip.cells(face);
            if first < base + n {
                if capacity - batch.written < 4 {
                    batch.next_cell = Some(base);
                    return Ok(batch);
                }
                let b = strip.visit(
                    face,
                    first.saturating_sub(base),
                    capacity - batch.written,
                    &mut emit,
                )?;
                batch.written += b.written;
                if let Some(local) = b.next_cell {
                    batch.next_cell = Some(base + local);
                    return Ok(batch);
                }
            }
            base += n;
        }
    }
    Ok(batch)
}

/// Cap one physical boundary strip of a plane pair in caller storage.
/// Process X and Y boundaries on each pair, MinZ on the first pair and
/// MaxZ on the last. Use only faces on the global image boundary.
///
/// * `planes` — Same adjacent YX views as [`marching_tetrahedra_plane_into`](super::marching_tetrahedra_plane_into).
/// * `origin` — Integral global XYZ location of the first lower sample.
/// * `iso` — Same finite level as the open surface.
/// * `face` — Physical face to clip.
/// * `first_cell` — Zero or the previous continuation for this pair and face.
/// * `dst` — At least four triangles. Discard a failed batch on nonfinite data.
pub fn surface_caps_plane_into<T: Scalar>(
    planes: [View<T, 2>; 2],
    origin: Point3<f64>,
    iso: f64,
    face: SurfaceFace,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch> {
    let [a, b] = planes;
    let shape = a.shape();
    let strip = Strip {
        planes: [a.into_packed()?, b.packed_for(shape)?],
        shape: shape.local_extents()?,
        origin,
        iso,
    };
    let capacity = dst.len();
    let mut targets = dst.iter_mut();
    strip.visit(face, first_cell, capacity, |t| {
        *targets.next().ok_or(ImageError::Buffer)? = t;
        Ok(())
    })
}

struct Strip<'a, T> {
    planes: [&'a [T]; 2],
    shape: [usize; 2],
    origin: Point3<f64>,
    iso: f64,
}

impl<T: Scalar> Strip<'_, T> {
    fn cells(&self, face: SurfaceFace) -> usize {
        use SurfaceFace::*;
        let [h, w] = self.shape;
        if h == 1 || w == 1 {
            0
        } else {
            match face {
                MinX | MaxX => h - 1,
                MinY | MaxY => w - 1,
                MinZ | MaxZ => (h - 1) * (w - 1),
            }
        }
    }

    fn visit(
        &self,
        face: SurfaceFace,
        first: usize,
        capacity: usize,
        mut emit: impl FnMut(Triangle<f64>) -> Result<()>,
    ) -> Result<MeshBatch> {
        use SurfaceFace::*;
        if !self.iso.is_finite() {
            return Err(ImageError::Kernel);
        }
        if capacity < 4 {
            return Err(ImageError::Buffer);
        }
        validate_origins::<false>(pair(self.origin), self.shape)?;
        let [h, w] = self.shape;
        let count = self.cells(face);
        if first > 0 && first >= count {
            return Err(ImageError::Bounds);
        }
        let mut written = 0;
        for cell in first..count {
            if capacity - written < 4 {
                return Ok(MeshBatch {
                    written,
                    next_cell: Some(cell),
                });
            }
            // Increasing Y,Z gives +X, X,Z gives -Y and X,Y gives +Z.
            let square: [(Point3<f64>, f64); 4] = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(i, j)| {
                let [x, y, z] = match face {
                    MinX | MaxX => [if face == MinX { 0 } else { w - 1 }, cell + i, j],
                    MinY | MaxY => [cell + i, if face == MinY { 0 } else { h - 1 }, j],
                    MinZ | MaxZ => [
                        cell % (w - 1) + i,
                        cell / (w - 1) + j,
                        usize::from(face == MaxZ),
                    ],
                };
                (
                    Point3 {
                        x: self.origin.x + x as f64,
                        y: self.origin.y + y as f64,
                        z: self.origin.z + z as f64,
                    },
                    self.planes[z][y * w + x].into(),
                )
            });
            if !T::IS_INTEGER && square.iter().any(|&(_, v)| !v.is_finite()) {
                return Err(ImageError::Kernel);
            }
            for mut ids in [[0, 1, 2], [0, 2, 3]] {
                if matches!(face, MinX | MaxY | MinZ) {
                    ids.swap(1, 2);
                }
                // Clip one oriented triangle to the inside half-space.
                let mut poly = [Point3::default(); 4];
                let mut len = 0;
                for i in 0..3 {
                    let (p, a) = square[ids[i]];
                    let (q, b) = square[ids[(i + 1) % 3]];
                    if a >= self.iso {
                        poly[len] = p;
                        len += 1;
                    }
                    if (a >= self.iso) != (b >= self.iso) {
                        poly[len] = if a >= self.iso {
                            interpolate::<false>(p, q, a, b, self.iso)
                        } else {
                            interpolate::<false>(q, p, b, a, self.iso)
                        };
                        len += 1;
                    }
                }
                for i in 2..len {
                    let (a, b, c) = (poly[0], poly[i - 1], poly[i]);
                    if a != b && a != c && b != c {
                        emit(Triangle { a, b, c })?;
                        written += 1;
                    }
                }
            }
        }
        Ok(MeshBatch {
            written,
            next_cell: None,
        })
    }
}
