//! Independent counter streams per logical sample. Simulation use only.
use crate::{region::Result, ImageError, Scalar};

// Philox4x32-10, Salmon et al. (SC11). Words ordered as in Random123.
fn philox(mut c: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let a = u64::from(c[0]) * 0xd2511f53;
        let b = u64::from(c[2]) * 0xcd9e8d57;
        c = [
            (b >> 32) as u32 ^ c[1] ^ key[0],
            b as u32,
            (a >> 32) as u32 ^ c[3] ^ key[1],
            a as u32,
        ];
        key[0] = key[0].wrapping_add(0x9e3779b9);
        key[1] = key[1].wrapping_add(0xbb67ae85);
    }
    c
}

fn pair(seed: u64, index: u64, block: u32, kind: u32) -> [f64; 2] {
    let [a, b, c, d] = philox(
        [index as u32, (index >> 32) as u32, block, kind],
        [seed as u32, (seed >> 32) as u32],
    );
    // Both endpoints are excluded, even after binary64 rounding.
    let open = |hi: u32, lo: u32| {
        let bits = (u64::from(hi) << 20) | u64::from(lo >> 12);
        (bits as f64 + 0.5) * (1. / 4503599627370496.)
    };
    [open(a, b), open(c, d)]
}

fn validate<T>(x: &[T], dst: &[T], first: u64, params: &[f64]) -> Result<()> {
    if x.len() != dst.len() {
        return Err(ImageError::Buffer);
    }
    if !params.iter().all(|v| v.is_finite()) {
        return Err(ImageError::Kernel);
    }
    if !x.is_empty() {
        first
            .checked_add((x.len() - 1) as u64)
            .ok_or(ImageError::Overflow)?;
    }
    Ok(())
}

/// Add Gaussian noise using a seed and global sample positions for reproducible partitioning.
pub fn add_normal_into<T: Scalar>(
    src: &[T],
    mean: f64,
    stddev: f64,
    seed: u64,
    first_sample: u64,
    dst: &mut [T],
) -> Result<()> {
    validate(src, dst, first_sample, &[mean, stddev])?;
    if stddev <= 0. {
        dst.copy_from_slice(src);
        return Ok(());
    }
    for (i, (&x, d)) in src.iter().zip(dst).enumerate() {
        let [u, v] = pair(seed, first_sample + i as u64, 0, 1);
        let z = (-2. * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
        *d = T::nearest(x.into() + stddev.mul_add(z, mean));
    }
    Ok(())
}

/// Replace selected samples by salt or pepper using a seed and global sample positions.
pub fn salt_and_pepper_into<T: Scalar>(
    src: &[T],
    probability: f64,
    pepper: f64,
    salt: f64,
    seed: u64,
    first_sample: u64,
    dst: &mut [T],
) -> Result<()> {
    validate(src, dst, first_sample, &[probability, pepper, salt])?;
    if probability <= 0. {
        dst.copy_from_slice(src);
        return Ok(());
    }
    let (dark, light) = (T::nearest(pepper), T::nearest(salt));
    for (i, (&x, d)) in src.iter().zip(dst).enumerate() {
        let [u, v] = pair(seed, first_sample + i as u64, 0, 0);
        *d = if u >= probability {
            x
        } else if v < 0.5 {
            dark
        } else {
            light
        };
    }
    Ok(())
}

// Hörmann (1992), transformed rejection with squeeze (PTRS).
struct Rejection {
    lambda: f64,
    a: f64,
    b: f64,
    accept: f64,
    inverse_alpha: f64,
}

impl Rejection {
    fn new(lambda: f64) -> Self {
        let b = 0.931 + 2.53 * lambda.sqrt();
        Self {
            lambda,
            b,
            a: -0.059 + 0.02483 * b,
            accept: 0.9277 - 3.6224 / (b - 2.),
            inverse_alpha: 1.1239 + 1.1328 / (b - 3.4),
        }
    }
    fn log_probability(&self, k: f64) -> f64 {
        if k < 10. {
            const FACT: [f64; 10] = [1., 1., 2., 6., 24., 120., 720., 5040., 40320., 362880.];
            return k * self.lambda.ln() - self.lambda - FACT[k as usize].ln();
        }
        // CPU numerics: evaluate log P(k) around lambda to avoid subtracting
        // terms of order lambda*log(lambda) for high photon counts.
        let delta = self.lambda - k;
        let t = 1. / (k * k);
        let correction = (1. / 12. + t * (-1. / 360. + t * (1. / 1260. - t / 1680.))) / k;
        k.mul_add((delta / k).ln_1p(), -delta) - 0.5 * (std::f64::consts::TAU * k).ln() - correction
    }
    fn draw(&self, seed: u64, index: u64) -> Result<f64> {
        for block in 0..=u32::MAX {
            let [u, v] = pair(seed, index, block, 2);
            let u = u - 0.5;
            let s = 0.5 - u.abs();
            if s < 0.013 && v > s {
                continue;
            }
            let k = ((2. * self.a / s + self.b) * u + self.lambda + 0.43).floor();
            if k >= 0.
                && ((s >= 0.07 && v <= self.accept)
                    || (v * self.inverse_alpha / (self.a / (s * s) + self.b)).ln()
                        <= self.log_probability(k))
            {
                return Ok(k);
            }
        }
        Err(ImageError::Overflow)
    }
}

fn product_count(limit: f64, seed: u64, index: u64) -> Result<f64> {
    let mut product = 1.;
    for block in 0..=u32::MAX {
        let [u, v] = pair(seed, index, block, 2);
        product *= u;
        if product <= limit {
            return Ok(2. * f64::from(block));
        }
        product *= v;
        if product <= limit {
            return Ok(2. * f64::from(block) + 1.);
        }
    }
    Err(ImageError::Overflow)
}

/// Add Poisson noise using a seed and global sample positions.
pub fn add_poisson_into<T: Scalar>(
    src: &[T],
    lambda: f64,
    seed: u64,
    first_sample: u64,
    dst: &mut [T],
) -> Result<()> {
    validate(src, dst, first_sample, &[lambda])?;
    if lambda > (1u64 << 40) as f64 {
        return Err(ImageError::Kernel);
    }
    if lambda <= 0. {
        dst.copy_from_slice(src);
        return Ok(());
    }
    if lambda < 10. {
        let limit = (-lambda).exp();
        for (i, (&x, d)) in src.iter().zip(dst).enumerate() {
            *d = T::nearest(x.into() + product_count(limit, seed, first_sample + i as u64)?);
        }
    } else {
        let model = Rejection::new(lambda);
        for (i, (&x, d)) in src.iter().zip(dst).enumerate() {
            *d = T::nearest(x.into() + model.draw(seed, first_sample + i as u64)?);
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_philox4x32_10_vectors() {
        // Random123 tests/kat_vectors, zero and nonzero counter/key.
        assert_eq!(
            philox([0; 4], [0; 2]),
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
        );
        assert_eq!(
            philox(
                [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
                [0xa4093822, 0x299f31d0]
            ),
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
        );
    }
}
