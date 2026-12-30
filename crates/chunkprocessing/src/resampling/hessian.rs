use crate::{
    derivatives::finite_difference::hessian_vertex, region::Result, ImageError, PlaneWindow,
    Point3, Scalar, SymmetricMatrix3, View,
};

impl<T: Scalar> View<'_, T, 3> {
    /// Evaluate the centered Hessian at a fractional location in a scalar volume.
    /// Only four neighboring Hessians are needed. Their barycentric weights
    /// follow the same tetrahedral subdivision as [Self::extrema].
    ///
    /// * `self` — Contiguous origin-zero ZYX scalar samples, with at least four per axis.
    /// * `point` — Global XYZ position in the closed interval [1, length − 2] on each axis.
    pub fn hessian_at(self, point: Point3<f64>) -> Result<SymmetricMatrix3<f64>> {
        let dims = self.shape().local_extents()?;
        let z = cell(dims, point)?[2];
        let data = self.into_packed()?;
        let area = dims[1] * dims[2];
        let planes = std::array::from_fn(|i| &data[(z - 1 + i) * area..(z + i) * area]);
        sample(&planes, dims, point)
    }

    /// Write the interpolated Hessian at an XYZ point into six caller-owned entries.
    /// Use [Self::hessian_at] for the same values as a symmetric matrix.
    ///
    /// * `point` — Fractional coordinates with a one-sample stencil margin.
    /// * `dst` — XX, XY, XZ, YY, YZ, ZZ. Unchanged on error.
    pub fn hessian_at_into(self, point: Point3<f64>, dst: &mut [f64; 6]) -> Result<()> {
        *dst = self.hessian_at(point)?.into_array();
        Ok(())
    }
}

impl<T: Scalar, P: AsRef<[T]>> PlaneWindow<'_, T, P> {
    /// Evaluate a subpixel Hessian from the same four-plane support as the extrema detector.
    ///
    /// * `self` — Borrow planes z−1 through z+2 for the lower cell index z.
    /// * `point` — Global XYZ sample coordinates. Use floor(Z) as z, except at
    ///   the last supported sample where the preceding cell owns the point.
    pub fn hessian_plane_at(self, point: Point3<f64>) -> Result<SymmetricMatrix3<f64>> {
        let dims = self.plane_extents();
        let z = cell(dims, point)?[2];
        sample(&support(self, z)?, dims, point)
    }

    /// Write an interpolated Hessian using the four planes of [Self::hessian_plane_at].
    ///
    /// * `point` — Global fractional XYZ position in the supported cell layer.
    /// * `dst` — XX, XY, XZ, YY, YZ, ZZ. Unchanged on error.
    pub fn hessian_plane_at_into(self, point: Point3<f64>, dst: &mut [f64; 6]) -> Result<()> {
        *dst = self.hessian_plane_at(point)?.into_array();
        Ok(())
    }
}

pub(crate) fn support<'a, T: 'a, P: AsRef<[T]>>(
    src: PlaneWindow<'a, T, P>,
    z: usize,
) -> Result<[&'a [T]; 4]> {
    let [a, b, c, d] = src.require(z - 1..z + 3)? else {
        return Err(ImageError::Coverage);
    };
    Ok([a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref()])
}

fn cell([d, h, w]: [usize; 3], p: Point3<f64>) -> Result<[usize; 3]> {
    let mut lower = [0; 3];
    for ((c, n), v) in lower.iter_mut().zip([w, h, d]).zip(p.xyz()) {
        if n < 4 || n as u64 > 1u64 << 52 || !v.is_finite() || v < 1. || v > (n - 2) as f64 {
            return Err(ImageError::Bounds);
        }
        *c = (v as usize).min(n - 3);
    }
    Ok(lower)
}

pub(crate) fn sample<T: Scalar>(
    planes: &[&[T]; 4],
    dims: [usize; 3],
    point: Point3<f64>,
) -> Result<SymmetricMatrix3<f64>> {
    let [x, y, z] = cell(dims, point)?;
    let w = dims[2];
    // Order fractional coordinates to walk a monotone tetrahedron
    // from the cube's low corner to its high corner.
    let mut axes = [
        (point.x - x as f64, 1, 0),
        (point.y - y as f64, w, 0),
        (point.z - z as f64, 0, 1),
    ];
    axes.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let [a, b, c] = axes.map(|t| t.0);
    let mut result = [0.; 6];
    let (mut i, mut k) = (y * w + x, 1);
    for (weight, (_, di, dk)) in [1. - a, a - b, b - c, c]
        .into_iter()
        .zip(axes.into_iter().chain([(0., 0, 0)]))
    {
        if weight > 0. {
            for (dst, value) in result.iter_mut().zip(hessian_vertex(planes, w, i, k)) {
                *dst = weight.mul_add(value, *dst);
            }
        }
        i += di;
        k += dk;
    }
    if result.iter().any(|v| !v.is_finite()) {
        return Err(ImageError::Kernel);
    }
    Ok(SymmetricMatrix3::from_array(result))
}

impl<T: Scalar> View<'_, T, 2> {
    /// Interpolate the XY Hessian over the same triangular cells used by the stationary point detector.
    /// Supply finite sample coordinates in the closed interior [1,width−2] × [1,height−2].
    /// The packed image must span at least four samples on each axis.
    pub fn hessian_at(self, point: crate::Point2<f64>) -> Result<crate::SymmetricMatrix2<f64>> {
        use crate::derivatives::finite_difference::wide_first;
        let [h, w] = self.shape().local_extents()?;
        let data = self.into_packed()?;
        let lower = |v: f64, n: usize| {
            if n < 4 || n as u64 > 1u64 << 52 || !v.is_finite() || v < 1. || v > (n - 2) as f64 {
                return Err(ImageError::Bounds);
            }
            Ok((v as usize).min(n - 3))
        };
        let (x, y) = (lower(point.x, w)?, lower(point.y, h)?);
        let (dx, dy) = (point.x - x as f64, point.y - y as f64);
        let i = y * w + x;
        let mid = if dx >= dy { i + 1 } else { i + w };
        let mut result = [0.; 3];
        let value = |j: usize| -> f64 { data[j].into() };
        let first = |j: usize| wide_first(value(j - 1), value(j + 1));
        for (j, weight) in [
            (i, 1. - dx.max(dy)),
            (mid, (dx - dy).abs()),
            (i + w + 1, dx.min(dy)),
        ] {
            if weight > 0. {
                let diag = |s: usize| (value(j - s) - value(j)) + (value(j + s) - value(j));
                let entries = [diag(1), wide_first(first(j - w), first(j + w)), diag(w)];
                for (d, v) in result.iter_mut().zip(entries) {
                    *d = weight.mul_add(v, *d);
                }
            }
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err(ImageError::Kernel);
        }
        Ok(crate::SymmetricMatrix2::from_array(result))
    }
    /// Store the interpolated Hessian at an interior XY position in XX, XY, YY order.
    pub fn hessian_at_into(self, point: crate::Point2<f64>, dst: &mut [f64; 3]) -> Result<()> {
        *dst = self.hessian_at(point)?.into_array();
        Ok(())
    }
}
