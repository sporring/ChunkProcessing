use crate::{
    region::Result, BinaryView, Curve, ImageError, Line, Point2, Point3, SurfaceMesh, Triangle,
};

fn check_spacing<const D: usize>(spacing: [f64; D]) -> Result<()> {
    if spacing.iter().all(|&x| x.is_finite() && x > 0.) {
        Ok(())
    } else {
        Err(ImageError::Kernel)
    }
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ImageError::Kernel)
    }
}

/// Measure the total length of a borrowed batch of XY or XYZ segments.
/// Use the written prefix of a contour or intersection buffer.
pub trait Length<const D: usize> {
    /// Sum distances along explicit segments in input order. Empty batches give zero.
    ///
    /// * `spacing` — Positive finite sample sizes in XY or XYZ order, matching the endpoints.
    fn length(&self, spacing: [f64; D]) -> Result<f64>;
}

impl Length<2> for [Line<Point2<f64>>] {
    fn length(&self, spacing: [f64; 2]) -> Result<f64> {
        check_spacing(spacing)?;
        let [dx, dy] = spacing;
        finite(
            self.iter()
                .map(|Line { a, b }| ((b.x - a.x) * dx).hypot((b.y - a.y) * dy))
                .sum(),
        )
    }
}

impl Length<3> for [Line<Point3<f64>>] {
    fn length(&self, spacing: [f64; 3]) -> Result<f64> {
        check_spacing(spacing)?;
        let [dx, dy, dz] = spacing;
        finite(
            self.iter()
                .map(|Line { a, b }| {
                    ((b.x - a.x) * dx)
                        .hypot((b.y - a.y) * dy)
                        .hypot((b.z - a.z) * dz)
                })
                .sum(),
        )
    }
}

impl<P> Line<P> {
    /// Measure the physical distance between the two endpoints of a finite segment.
    /// Coincident endpoints give zero.
    ///
    /// * `spacing` — Positive finite sample sizes in XY or XYZ order.
    pub fn length<const D: usize>(&self, spacing: [f64; D]) -> Result<f64>
    where
        [Self]: Length<D>,
    {
        std::slice::from_ref(self).length(spacing)
    }
}

impl<P> Curve<P> {
    /// Sum the physical lengths of the segments, leaving disconnected pieces separate.
    /// No extra segment closes the curve. An empty curve has length zero.
    ///
    /// * `spacing` — Positive finite sample sizes in XY or XYZ order.
    pub fn length<const D: usize>(&self, spacing: [f64; D]) -> Result<f64>
    where
        [Line<P>]: Length<D>,
    {
        self.segments.length(spacing)
    }
}

/// Measure a borrowed batch of triangles without constructing a mesh.
pub trait SurfaceArea {
    /// Sum unsigned physical areas in input order. Empty batches give zero.
    /// Use the same spacing for all batches and add the returned areas.
    ///
    /// * `spacing` — Positive finite sample sizes in XYZ order.
    fn surface_area(&self, spacing: [f64; 3]) -> Result<f64>;
}

impl SurfaceArea for [Triangle<f64>] {
    fn surface_area(&self, spacing: [f64; 3]) -> Result<f64> {
        check_spacing(spacing)?;
        let mut area = 0.;
        for &Triangle { a, b, c } in self {
            let edge = |p: Point3<f64>| {
                [
                    (p.x - a.x) * spacing[0],
                    (p.y - a.y) * spacing[1],
                    (p.z - a.z) * spacing[2],
                ]
            };
            let [x, y, z] = edge(b);
            let [u, v, w] = edge(c);
            let [i, j, k] = [y * w - z * v, z * u - x * w, x * v - y * u];
            area += 0.5 * i.hypot(j).hypot(k);
        }
        finite(area)
    }
}

impl Triangle<f64> {
    /// Measure the unsigned physical area of one triangle, independent of winding.
    /// A collapsed triangle contributes zero.
    ///
    /// * `spacing` — Positive finite sample sizes in XYZ order. Millimeters give square millimeters.
    pub fn surface_area(&self, spacing: [f64; 3]) -> Result<f64> {
        std::slice::from_ref(self).surface_area(spacing)
    }
}

impl SurfaceMesh<f64> {
    /// Sum the unsigned areas of all supplied faces without adding boundary caps.
    /// Repeated triangles count each time. An empty mesh gives zero.
    ///
    /// * `spacing` — Positive finite sample sizes in XYZ order.
    pub fn surface_area(&self, spacing: [f64; 3]) -> Result<f64> {
        self.triangles.surface_area(spacing)
    }
}

impl BinaryView<'_, 3> {
    /// Measure foreground volume by counting whole voxels in a byte or packed mask.
    /// Nonzero bytes count as foreground. [Self::count] returns the exact count
    /// before conversion to Float64, which can round counts above 2^53.
    ///
    /// * `spacing` — Positive finite voxel sizes in XYZ order. Millimeters give cubic millimeters.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{BinaryView, Shape};
    /// let mask = BinaryView::bytes(&[0, 1, 255, 1], Shape::new([1, 2, 2])?)?;
    /// assert_eq!(mask.volume([2., 3., 5.])?, 90.); // true
    /// # Ok(())
    /// # }
    /// ```
    pub fn volume(self, spacing: [f64; 3]) -> Result<f64> {
        check_spacing(spacing)?;
        let count = self.count();
        if count == 0 {
            return Ok(0.);
        }
        // Pair extremes first so that large and small physical units balance.
        let mut factors = [spacing[0], spacing[1], spacing[2], count as f64];
        factors.sort_unstable_by(f64::total_cmp);
        let [a, b, c, d] = factors;
        let product = a * d;
        // Bring the intermediate toward one before applying the last factor.
        // Multiplying b*c separately can overflow even when the volume fits.
        finite(if product < 1. {
            (product * c) * b
        } else {
            (product * b) * c
        })
    }
}
