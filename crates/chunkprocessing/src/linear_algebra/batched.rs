//! Planar symmetric 3×3 problems. No per-voxel pointer tables.
use super::{dense_eigen3, ImageError, Result, SymmetricMatrix3};

use crate::{SymmetricMatrix2, Vector3};

type Matrix = [f64; 6];
type Row = [f64; 3];

impl SymmetricMatrix3<&[f32]> {
    /// Write three descending algebraic eigenvalues per XX, XY, XZ, YY, YZ, ZZ sample.
    /// Nonfinite matrices yield NaNs locally. The six inputs and three outputs
    /// must have identical lengths. No workspace or heap allocation is needed.
    ///
    /// # Arguments
    ///
    /// * `out` — One writable slice per eigenvalue, largest first.
    pub fn eigenvalues_into(self, out: [&mut [f32]; 3]) -> Result<()> {
        apply::<3>(self, None, out)
    }

    /// Write XYZ for the requested unit eigenvector (0 largest, 2 smallest).
    /// See [Self::eigen_into] for ordering, signs and exceptional values.
    ///
    /// # Arguments
    ///
    /// * `index` — Direction index in descending eigenvalue order, 0 largest through 2 smallest.
    /// * `out` — Writable X, Y and Z components of the selected unit direction.
    pub fn eigenvector_into(self, index: usize, out: Vector3<&mut [f32]>) -> Result<()> {
        if index >= 3 {
            return Err(ImageError::Bounds);
        }
        apply::<3>(self, Some(index), out.0)
    }

    /// Solve a batch of XX, XY, XZ, YY, YZ, ZZ matrices in Float64. Write three
    /// descending Float32 eigenvalues followed by their three unit XYZ vectors.
    /// Largest absolute component positive, XYZ tie order. Repeated roots use
    /// coordinate axes for diagonal matrices or a fixed-order Jacobi basis.
    /// Nonfinite matrices yield twelve NaNs. All spans have equal active length.
    ///
    /// # Arguments
    ///
    /// * `out` — Three descending eigenvalue slices followed by three XYZ direction triples, all of
    ///   matching length.
    pub fn eigen_into(self, out: [&mut [f32]; 12]) -> Result<()> {
        apply::<12>(self, None, out)
    }
}
// CPU numerics: pivot after rounding, so an exact tie in the public result
// cannot accidentally assign the sign to a later component.
#[inline]
fn canonical(v: Row) -> [f32; 3] {
    let v = v.map(|x| x as f32);
    let pivot = if v[1].abs() > v[0].abs() { 1 } else { 0 };
    let pivot = if v[2].abs() > v[pivot].abs() {
        2
    } else {
        pivot
    };
    if v[pivot] < 0. {
        v.map(|x| -x)
    } else {
        v
    }
}

// For a simple root the adjugate is proportional to vv^T. Choose the
// largest diagonal first, then evaluate just that column's other entries.
#[inline]
fn direction([xx, b, c, yy, e, zz]: Matrix, lambda: f64) -> Row {
    let (a, d, f) = (xx - lambda, yy - lambda, zz - lambda);
    let x = d.mul_add(f, -e * e);
    let y = a.mul_add(f, -c * c);
    let z = a.mul_add(d, -b * b);
    let xy = || c.mul_add(e, -b * f);
    let xz = || b.mul_add(e, -c * d);
    let yz = || b.mul_add(c, -a * e);
    let v = if x.abs() >= y.abs() && x.abs() >= z.abs() {
        [x, xy(), xz()]
    } else if y.abs() >= z.abs() {
        [xy(), y, yz()]
    } else {
        [xz(), yz(), z]
    };
    let inv = 1. / v[0].mul_add(v[0], v[1].mul_add(v[1], v[2] * v[2])).sqrt();
    v.map(|x| x * inv)
}

// Float32 inputs widened before products. Even fourth powers of finite
// Float32 entries fit in Float64. Centering avoids loss of the mean.
// CPU tuning: inline the common root calculation in each specialized
// loop to keep the matrix entries in registers on the M1.
#[inline(always)]
fn roots([xx, b, c, yy, e, zz]: Matrix) -> Option<Row> {
    let q = (xx + yy + zz) / 3.;
    let (a, d, f) = (xx - q, yy - q, zz - q);
    let p2 = (a * a + d * d + f * f + 2. * (b * b + c * c + e * e)) / 6.;
    let p = p2.sqrt();
    let det = a.mul_add(
        d.mul_add(f, -e * e),
        b.mul_add(c.mul_add(e, -b * f), c * b.mul_add(e, -c * d)),
    );
    let r = det / (2. * p * p2);
    // Near a multiple root the two small adjugate columns become
    // ill-conditioned. Resolve the eigenspace by orthogonal rotations.
    if r.abs() >= 1. - 1e-7 {
        return None;
    }
    // CPU tuning: solve 4t³−3t=|r| on [sqrt(3)/2,1], where the
    // derivative is at least 6. The chord start has error < 0.009.
    // Three Newton steps square that error at each step. The other
    // two roots follow from the remaining quadratic, without trig.
    let r0 = r.abs();
    let lo = 3f64.sqrt() * 0.5;
    let mut t = (1. - lo).mul_add(r0, lo);
    for _ in 0..3 {
        let v = 4. * t * t;
        t -= (v - 3.).mul_add(t, -r0) / (3. * v - 3.);
    }
    let u = (3. * (-t).mul_add(t, 1.)).sqrt();
    let side = t.copysign(r);
    let far = (2. * p).mul_add(side, q);
    let other = p.mul_add((u + t).copysign(-r), q);
    let mid = p.mul_add((u - t).copysign(-r), q);
    Some(if r.is_sign_negative() {
        [other, mid, far]
    } else {
        [far, mid, other]
    })
}

#[inline]
fn diagonal([a, _, _, b, _, c]: Matrix) -> (Row, [Row; 3]) {
    let mut values = [a, b, c];
    let mut basis = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for (i, j) in [(0, 1), (1, 2), (0, 1)] {
        if values[i] < values[j] {
            values.swap(i, j);
            basis.swap(i, j);
        }
    }
    (values, basis)
}

// CPU tuning: specialize each route so the value loop omits cofactors,
// and solving for one direction needs just one adjugate column.
#[inline(always)]
fn apply<const N: usize>(
    a: SymmetricMatrix3<&[f32]>,
    index: Option<usize>,
    mut out: [&mut [f32]; N],
) -> Result<()> {
    let n = a.xx.len();
    if a.xy.len() != n
        || a.xz.len() != n
        || a.yy.len() != n
        || a.yz.len() != n
        || a.zz.len() != n
        || out.iter().any(|s| s.len() != n)
    {
        return Err(ImageError::Buffer);
    }
    for i in 0..n {
        // CPU tuning: load the six components directly. Array::map can
        // leave an out-of-line helper in this loop on Apple M1.
        let m = [
            f64::from(a.xx[i]),
            f64::from(a.xy[i]),
            f64::from(a.xz[i]),
            f64::from(a.yy[i]),
            f64::from(a.yz[i]),
            f64::from(a.zz[i]),
        ];
        if m.iter().any(|v| !v.is_finite()) {
            for plane in &mut out {
                plane[i] = f32::NAN;
            }
            continue;
        }
        // CPU numerics: remove a scalar offset before centering. Forming
        // trace(A)/3 first can lose the tiny differences near identity.
        let shift = m[5];
        let shifted = [m[0] - shift, m[1], m[2], m[3] - shift, m[4], 0.];
        let (values, basis, offset) = if m[1] == 0. && m[2] == 0. && m[4] == 0. {
            let (v, b) = diagonal(m);
            (v, Some(b), 0.)
        } else if let Some(v) = roots(shifted) {
            (v, None, shift)
        } else if N == 3 && index.is_none() {
            // Degenerate spectra are common in rank-one tensors. Omit the
            // eigenbasis rotations even on the Jacobi fallback.
            let [a, b, c, d, e, f] = m;
            let mut values = [0.; 3];
            super::eigen::jacobi::<false>(
                &mut [a, b, c, b, d, e, c, e, f],
                &mut values,
                &mut [],
                |x| x.mul_add(x, 1.).sqrt(),
            )?;
            (values, None, 0.)
        } else {
            let (v, b) = dense_eigen3(m)?;
            (v, Some(b), 0.)
        };
        let row = |k: usize| {
            canonical(match &basis {
                Some(b) => b[k],
                None => direction(shifted, values[k]),
            })
        };
        let first = index.map_or_else(|| values.map(|v| (v + offset) as f32), row);
        for j in 0..3 {
            out[j][i] = first[j];
        }
        if N == 12 {
            for k in 0..3 {
                let v = row(k);
                for j in 0..3 {
                    out[3 + 3 * k + j][i] = v[j];
                }
            }
        }
    }
    Ok(())
}

impl SymmetricMatrix2<&[f32]> {
    /// Write the two eigenvalues at each position, largest first, without computing directions.
    /// Both output slices must match the input length. Nonfinite matrices yield NaNs.
    pub fn eigenvalues_into(self, out: [&mut [f32]; 2]) -> Result<()> {
        self.solve_field::<false, 2>(0, out)
    }

    /// Write one unit eigenvector per matrix into matching X and Y slices.
    /// Select 0 for the largest eigenvalue or 1 for the smallest.
    /// See [Self::eigen_into] for sign and nonfinite handling.
    pub fn eigenvector_into(self, index: usize, out: [&mut [f32]; 2]) -> Result<()> {
        if index >= 2 {
            return Err(ImageError::Bounds);
        }
        self.solve_field::<true, 2>(index, out)
    }

    /// Solve the XY matrix field in Float64. Write two descending eigenvalues
    /// followed by two XY direction pairs, one sample per input position.
    /// The largest absolute component is positive, with X winning ties.
    /// Nonfinite input gives six NaNs at that position.
    pub fn eigen_into(self, out: [&mut [f32]; 6]) -> Result<()> {
        self.solve_field::<true, 6>(0, out)
    }

    fn solve_field<const VECTORS: bool, const N: usize>(
        self,
        index: usize,
        mut out: [&mut [f32]; N],
    ) -> Result<()> {
        let n = self.xx.len();
        if self.xy.len() != n || self.yy.len() != n || out.iter().any(|a| a.len() != n) {
            return Err(ImageError::Buffer);
        }
        for i in 0..n {
            let m =
                SymmetricMatrix2::from_array([self.xx[i], self.xy[i], self.yy[i]].map(f64::from));
            let Ok((values, rows)) = m.solve::<VECTORS>() else {
                for a in &mut out {
                    a[i] = f32::NAN;
                }
                continue;
            };
            let direction = |row: [f64; 2]| {
                let v = row.map(|x| x as f32);
                if v[usize::from(v[1].abs() > v[0].abs())] < 0. {
                    v.map(|x| -x)
                } else {
                    v
                }
            };
            if N == 6 {
                let [x, y] = rows.0.map(direction);
                for (d, v) in
                    out.iter_mut()
                        .zip([values[0] as f32, values[1] as f32, x[0], x[1], y[0], y[1]])
                {
                    d[i] = v;
                }
            } else {
                let [a, b] = if VECTORS {
                    direction(rows[index])
                } else {
                    values.map(|x| x as f32)
                };
                out[0][i] = a;
                out[1][i] = b;
            }
        }
        Ok(())
    }
}
