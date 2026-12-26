//! Packed RGB and independently owned components, in spatial sample order.
use crate::{region::Result, ImageError, SymmetricTensor3};

fn sizes(n: usize, lens: [usize; 3]) -> Result<()> {
    if lens == [n; 3] {
        Ok(())
    } else {
        Err(ImageError::Buffer)
    }
}

/// Split interleaved RGB bytes into three independent channel slices.
pub fn split_rgb_into(src: &[u8], [r, g, b]: [&mut [u8]; 3]) -> Result<()> {
    let (pixels, tail) = src.as_chunks::<3>();
    if !tail.is_empty() {
        return Err(ImageError::Buffer);
    }
    sizes(pixels.len(), [r.len(), g.len(), b.len()])?;
    for (i, &pixel) in pixels.iter().enumerate() {
        [r[i], g[i], b[i]] = pixel;
    }
    Ok(())
}
/// Interleave equal-length red, green and blue slices into RGB triples.
pub fn join_rgb_into([r, g, b]: [&[u8]; 3], dst: &mut [u8]) -> Result<()> {
    let (pixels, tail) = dst.as_chunks_mut::<3>();
    if !tail.is_empty() {
        return Err(ImageError::Buffer);
    }
    sizes(pixels.len(), [r.len(), g.len(), b.len()])?;
    for (i, pixel) in pixels.iter_mut().enumerate() {
        *pixel = [r[i], g[i], b[i]];
    }
    Ok(())
}
/// Split RGB bytes into floating channels scaled to the requested interval.
pub fn rgb_scale_into(src: &[u8], [low, high]: [f64; 2], [r, g, b]: [&mut [f32]; 3]) -> Result<()> {
    if low >= high || !(low as f32).is_finite() || !(high as f32).is_finite() {
        return Err(ImageError::Kernel);
    }
    let (pixels, tail) = src.as_chunks::<3>();
    if !tail.is_empty() {
        return Err(ImageError::Buffer);
    }
    sizes(pixels.len(), [r.len(), g.len(), b.len()])?;
    for (i, pixel) in pixels.iter().enumerate() {
        [r[i], g[i], b[i]] = pixel.map(|v| (low + f64::from(v) * (high - low) / 255.) as f32);
    }
    Ok(())
}
/// Write the Euclidean length of each vector given separate XYZ components.
pub fn magnitude_into([x, y, z]: [&[f32]; 3], out: &mut [f32]) -> Result<()> {
    sizes(out.len(), [x.len(), y.len(), z.len()])?;
    for (i, d) in out.iter_mut().enumerate() {
        *d = (x[i] * x[i] + y[i] * y[i] + z[i] * z[i]).sqrt();
    }
    Ok(())
}

// CPU tuning: reuse each XYZ block for the three output rows. The
// measured block size is specific to the AArch64 build. No scratch.
#[inline]
fn vector_blocks(
    src: [&[f32]; 3],
    dst: [&mut [f32]; 3],
    apply: impl Fn([&[f32]; 3], [&mut [f32]; 3]),
) {
    const BLOCK: usize = 4096;
    if !cfg!(target_arch = "aarch64") || src[0].len() <= BLOCK {
        return apply(src, dst);
    }
    let mut dst = dst;
    for start in (0..src[0].len()).step_by(BLOCK) {
        let end = (start + BLOCK).min(src[0].len());
        apply(
            src.map(|s| &s[start..end]),
            dst.each_mut().map(|d| &mut d[start..end]),
        );
    }
}

/// Multiply each XYZ vector by a three-row basis into three output slices.
pub fn project_into(
    [x, y, z]: [&[f32]; 3],
    basis: [[f32; 3]; 3],
    dst: [&mut [f32]; 3],
) -> Result<()> {
    sizes(x.len(), [x.len(), y.len(), z.len()])?;
    sizes(x.len(), dst.each_ref().map(|d| d.len()))?;
    vector_blocks([x, y, z], dst, |[x, y, z], dst| {
        for (row, [a, b, c]) in dst.into_iter().zip(basis) {
            for (i, d) in row.iter_mut().enumerate() {
                *d = a * x[i] + b * y[i] + c * z[i];
            }
        }
    });
    Ok(())
}

/// Three 256-element tables, ordered R, G, B.
pub fn map_rgb_into(src: &[u8], table: &[u8], out: &mut [u8]) -> Result<()> {
    if table.len() != 768 || !src.len().is_multiple_of(3) || src.len() != out.len() {
        return Err(ImageError::Buffer);
    }
    for (&[r, g, b], d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<3>().0)
    {
        *d = [
            table[r as usize],
            table[256 + g as usize],
            table[512 + b as usize],
        ];
    }
    Ok(())
}

fn validate(v: [&[f32]; 3], reference: [f32; 3], n: usize) -> Result<()> {
    sizes(n, v.map(<[f32]>::len))?;
    if reference.iter().any(|a| !a.is_finite()) {
        return Err(ImageError::Kernel);
    }
    Ok(())
}
/// Sum the squares of corresponding XYZ components.
pub fn squared_magnitude_into([x, y, z]: [&[f32]; 3], out: &mut [f32]) -> Result<()> {
    sizes(out.len(), [x.len(), y.len(), z.len()])?;
    for (i, d) in out.iter_mut().enumerate() {
        *d = x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
    }
    Ok(())
}
/// Take the dot product of each vector with the same reference vector.
pub fn dot_into(v: [&[f32]; 3], r: [f32; 3], out: &mut [f32]) -> Result<()> {
    validate(v, r, out.len())?;
    for (i, d) in out.iter_mut().enumerate() {
        *d = v[0][i] * r[0] + v[1][i] * r[1] + v[2][i] * r[2];
    }
    Ok(())
}
/// Write each input vector crossed with the reference vector in XYZ order.
pub fn cross_into(v: [&[f32]; 3], r: [f32; 3], out: [&mut [f32]; 3]) -> Result<()> {
    validate(v, r, v[0].len())?;
    sizes(v[0].len(), out.each_ref().map(|d| d.len()))?;
    vector_blocks(v, out, |v, out| {
        for (i, d) in out.into_iter().enumerate() {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            for (t, a) in d.iter_mut().enumerate() {
                *a = v[j][t] * r[k] - v[k][t] * r[j];
            }
        }
    });
    Ok(())
}
/// Write angles to a nonzero reference in radians. A near-zero input vector gives NaN.
pub fn angle_into(v: [&[f32]; 3], r: [f32; 3], out: &mut [f32]) -> Result<()> {
    validate(v, r, out.len())?;
    let [a, b, c] = r.map(f64::from);
    let scale = (a * a + b * b + c * c).sqrt();
    if scale < 1e-18 {
        return Err(ImageError::Kernel);
    }
    for (i, d) in out.iter_mut().enumerate() {
        let [x, y, z] = v.map(|p| f64::from(p[i]));
        let mag = (x * x + y * y + z * z).sqrt();
        *d = if mag < 1e-18 {
            f32::NAN
        } else {
            ((a * x + b * y + c * z) / (scale * mag))
                .clamp(-1., 1.)
                .acos() as f32
        };
    }
    Ok(())
}

/// Pointwise symmetric outer product of three existing gradient components.
#[inline]
pub fn outer_product3_into(
    [gx, gy, gz]: [&[f32]; 3],
    dst: SymmetricTensor3<&mut [f32]>,
) -> Result<()> {
    let SymmetricTensor3 {
        xx,
        xy,
        xz,
        yy,
        yz,
        zz,
    } = dst;
    let n = gx.len();
    // Explicit equalities let the optimizer prove the nine indices in bounds.
    if n == 0
        || gy.len() != n
        || gz.len() != n
        || xx.len() != n
        || xy.len() != n
        || xz.len() != n
        || yy.len() != n
        || yz.len() != n
        || zz.len() != n
    {
        return Err(ImageError::Buffer);
    }
    // CPU tuning: load each triple once, with contiguous, independent stores.
    for i in 0..n {
        let (x, y, z) = (gx[i], gy[i], gz[i]);
        xx[i] = x * x;
        xy[i] = x * y;
        xz[i] = x * z;
        yy[i] = y * y;
        yz[i] = y * z;
        zz[i] = z * z;
    }
    Ok(())
}
