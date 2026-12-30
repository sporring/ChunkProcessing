use crate::{
    region::Result, Affine2, Affine3, Curve, ImageError, Line, Matrix2, Matrix3, Point2, Point3,
    SurfaceMesh, SymmetricMatrix2, SymmetricMatrix3, Triangle,
};

/// Apply a Cartesian affine map to points or a batch of geometric objects.
/// Import this trait to transform a curve, mesh or borrowed slice without allocating.
///
/// ```
/// use chunkprocessing::{linear_algebra::Transform, Point2};
/// let mut point = Point2 { x: 2., y: 1. };
/// point.transform_in_place([[0., -1., 0.], [1., 0., 0.]]);
/// assert_eq!(point.xy(), [-1., 2.]); // true
/// ```
pub trait Transform {
    /// The affine map matching the geometry’s dimension.
    type Map: Copy;

    /// Replace every vertex by its affine image, preserving primitive order.
    /// Use finite coordinates and coefficients with representable products and sums.
    /// A reflection reverses geometric orientation without reordering vertices.
    ///
    /// * `map` — An affine map, augmented rows with translation last, or a matrix for a linear map.
    fn transform_in_place(&mut self, map: impl Into<Self::Map>);
}

impl Transform for Point2<f64> {
    type Map = Affine2;

    fn transform_in_place(&mut self, map: impl Into<Self::Map>) {
        *self = map.into().transform(*self);
    }
}

impl Transform for Point3<f64> {
    type Map = Affine3;

    fn transform_in_place(&mut self, map: impl Into<Self::Map>) {
        *self = map.into().transform(*self);
    }
}

impl<P: Transform> Transform for Line<P> {
    type Map = P::Map;
    fn transform_in_place(&mut self, map: impl Into<Self::Map>) {
        let map = map.into();
        self.a.transform_in_place(map);
        self.b.transform_in_place(map);
    }
}

impl Transform for Triangle<f64> {
    type Map = Affine3;
    fn transform_in_place(&mut self, map: impl Into<Self::Map>) {
        let map = map.into();
        self.a.transform_in_place(map);
        self.b.transform_in_place(map);
        self.c.transform_in_place(map);
    }
}

impl<P: Transform> Transform for [P] {
    type Map = P::Map;
    fn transform_in_place(&mut self, map: impl Into<Self::Map>) {
        let map = map.into();
        for p in self {
            p.transform_in_place(map);
        }
    }
}

impl<P: Transform> Transform for Curve<P> {
    type Map = P::Map;
    fn transform_in_place(&mut self, map: impl Into<Self::Map>) {
        self.segments.transform_in_place(map);
    }
}

impl Transform for SurfaceMesh<f64> {
    type Map = Affine3;
    fn transform_in_place(&mut self, map: impl Into<Self::Map>) {
        self.triangles.transform_in_place(map);
    }
}

impl Matrix2<f64> {
    /// Apply the linear map to an XY point about the origin.
    #[inline]
    pub fn transform(self, point: Point2<f64>) -> Point2<f64> {
        let Point2 { x, y } = point;
        let [[a, b], [c, d]] = self.0;
        Point2 {
            x: a * x + b * y,
            y: c * x + d * y,
        }
    }
}

impl Matrix3<f64> {
    /// Apply the linear map to an XYZ point about the origin.
    #[inline]
    pub fn transform(self, point: Point3<f64>) -> Point3<f64> {
        let Point3 { x, y, z } = point;
        let [[a, b, c], [d, e, f], [g, h, i]] = self.0;
        Point3 {
            x: a * x + b * y + c * z,
            y: d * x + e * y + f * z,
            z: g * x + h * y + i * z,
        }
    }
}

impl SymmetricMatrix2<f64> {
    /// Multiply an XY point by this symmetric matrix.
    #[inline]
    pub fn transform(self, point: Point2<f64>) -> Point2<f64> {
        Matrix2::from(self).transform(point)
    }
}

impl SymmetricMatrix3<f64> {
    /// Multiply an XYZ point by this symmetric matrix.
    #[inline]
    pub fn transform(self, point: Point3<f64>) -> Point3<f64> {
        Matrix3::from(self).transform(point)
    }
}

impl Affine2 {
    /// Map an XY point, adding the translation after both linear terms.
    #[inline]
    pub fn transform(self, point: Point2<f64>) -> Point2<f64> {
        let Point2 { x, y } = self.linear.transform(point);
        let [tx, ty] = self.translation;
        Point2 {
            x: x + tx,
            y: y + ty,
        }
    }

    // Row scaling keeps area calculations in range for very small and large maps.
    pub(crate) fn checked_linear(self) -> Result<(Matrix2<f64>, [f64; 2], f64)> {
        let [[a, b], [c, d]] = self.linear.0;
        let (u, v) = (a.abs().max(b.abs()), c.abs().max(d.abs()));
        if u == 0. || v == 0. || !self.translation.into_iter().all(f64::is_finite) {
            return Err(ImageError::Kernel);
        }
        let scaled = Matrix2([[a / u, b / u], [c / v, d / v]]);
        let det = scaled.determinant();
        if det == 0. || !det.is_finite() {
            return Err(ImageError::Kernel);
        }
        Ok((scaled, [u, v], det))
    }

    /// Reverse a planar map. Singular maps and nonfinite coefficients
    /// in either direction return [ImageError::Kernel].
    pub fn inverse(self) -> Result<Self> {
        let (Matrix2([[a, b], [c, d]]), [u, v], det) = self.checked_linear()?;
        let [x, y] = self.translation;
        let result = [[d, -b], [-c, a]].map(|[a, b]| {
            let (s, t) = (a / det / u, b / det / v);
            [s, t, -(s * x + t * y)]
        });
        if !result.iter().flatten().all(|x| x.is_finite()) {
            return Err(ImageError::Kernel);
        }
        Ok(Self::from_rows(result))
    }
}

impl Affine3 {
    /// Map an XYZ point, adding the translation after all three linear terms.
    #[inline]
    pub fn transform(self, point: Point3<f64>) -> Point3<f64> {
        let Point3 { x, y, z } = self.linear.transform(point);
        let [tx, ty, tz] = self.translation;
        Point3 {
            x: x + tx,
            y: y + ty,
            z: z + tz,
        }
    }

    // Keep the original affine cofactor evaluation order for both
    // resampling and inversion, including singularity checks.
    pub(crate) fn checked_determinant(self) -> Result<f64> {
        let [[a, b, c], [d, e, f], [g, h, i]] = self.linear.0;
        let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
        if det == 0. || !det.is_finite() || !self.translation.into_iter().all(f64::is_finite) {
            return Err(ImageError::Kernel);
        }
        Ok(det)
    }

    /// Reverse a spatial map using cofactors. The determinant must be
    /// finite and nonzero and the inverse coefficients must be finite.
    pub fn inverse(self) -> Result<Self> {
        let [[a, b, c, x], [d, e, f, y], [g, h, i, z]] = self.into_rows();
        let det = self.checked_determinant()?;
        let result = [
            [e * i - f * h, c * h - b * i, b * f - c * e],
            [f * g - d * i, a * i - c * g, c * d - a * f],
            [d * h - e * g, b * g - a * h, a * e - b * d],
        ]
        .map(|r| {
            let [u, v, w] = r.map(|t| t / det);
            [u, v, w, -(u * x + v * y + w * z)]
        });
        if !result.iter().flatten().all(|v| v.is_finite()) {
            return Err(ImageError::Kernel);
        }
        Ok(Self::from_rows(result))
    }
}
