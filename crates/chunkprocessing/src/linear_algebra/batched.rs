//! Planar symmetric 3×3 problems. No per-voxel pointer tables.
use super::{dense_eigen3, ImageError, Result, SymmetricMatrix3};

use crate::Vector3;

type Matrix = [f64; 6];
type Row = [f64; 3];

/// Write three descending algebraic eigenvalues per XX, XY, XZ, YY, YZ, ZZ sample.
/// Nonfinite matrices yield NaNs locally. The six inputs and three outputs
/// must have identical lengths. No workspace or heap allocation is needed.
///
/// # Arguments
///
/// * `a` — Equal-length Float32 slices in XX, XY, XZ, YY, YZ, ZZ order.
/// * `out` — One writable slice per eigenvalue, largest first.
pub fn symmetric_eigenvalues3_into(
    a: SymmetricMatrix3<&[f32]>,
    out: [&mut [f32]; 3],
) -> Result<()> {
    apply::<3>(a, None, out)
}

/// Write XYZ for the requested unit eigenvector (0 largest, 2 smallest).
/// See [symmetric_eigensystem3_into] for ordering, signs and exceptional values.
///
/// # Arguments
///
/// * `a` — Equal-length Float32 slices in XX, XY, XZ, YY, YZ, ZZ order.
/// * `index` — Direction index in descending eigenvalue order, 0 largest through 2 smallest.
/// * `out` — Writable X, Y and Z components of the selected unit direction.
pub fn symmetric_eigenvector3_into(
    a: SymmetricMatrix3<&[f32]>,
    index: usize,
    out: Vector3<&mut [f32]>,
) -> Result<()> {
    if index >= 3 {
        return Err(ImageError::Bounds);
    }
    apply::<3>(a, Some(index), out)
}

/// Solve a batch of XX, XY, XZ, YY, YZ, ZZ matrices in Float64. Write three
/// descending Float32 eigenvalues followed by their three unit XYZ vectors.
/// Largest absolute component positive, XYZ tie order. Repeated roots use
/// coordinate axes for diagonal matrices or a fixed-order Jacobi basis.
/// Nonfinite matrices yield twelve NaNs. All spans have equal active length.
///
/// # Arguments
///
/// * `a` — Equal-length Float32 slices in XX, XY, XZ, YY, YZ, ZZ order.
/// * `out` — Three descending eigenvalue slices followed by three XYZ direction triples, all of
///   matching length.
pub fn symmetric_eigensystem3_into(
    a: SymmetricMatrix3<&[f32]>,
    out: [&mut [f32]; 12],
) -> Result<()> {
    apply::<12>(a, None, out)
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
