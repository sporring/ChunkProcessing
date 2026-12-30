use super::eigen::jacobi;
use crate::{region::Result, types::filled, ImageError};

/// Find the principal directions and variances of a complete set of aligned channels.
///
/// Use [Pca] instead when samples arrive in batches. This one-call version
/// uses C+C² temporary Float64 elements regardless of the sample count.
///
/// * `components` — C ≥ 2 nonempty, equal-length channel slices.
/// * `(values, rows)` — C descending population variances and C² entries
///   of the corresponding unit directions, one direction per row.
pub fn pca_into<T: Copy + Into<f64>>(
    components: &[&[T]],
    (values, rows): (&mut [f64], &mut [f64]),
) -> Result<()> {
    let c = components.len();
    if c < 2 {
        return Err(ImageError::Extent);
    }
    if values.len() != c || Some(rows.len()) != c.checked_mul(c) {
        return Err(ImageError::Buffer);
    }
    let mut p = Pca::new(c)?;
    p.update(components)?;
    if p.count == 0 {
        return Err(ImageError::Extent);
    }
    for (k, v) in p.products.iter_mut().enumerate() {
        *v = covariance_entry(&p.sums, p.count as f64, k, *v);
    }
    jacobi::<true>(&mut p.products, values, rows, |x| x.hypot(1.))
}

#[inline]
fn covariance_entry(sums: &[f64], n: f64, k: usize, product: f64) -> f64 {
    let c = sums.len();
    product / n - (sums[k / c] / n) * (sums[k % c] / n)
}

/// Running multichannel statistics for principal component analysis.
pub struct Pca {
    sums: Vec<f64>,
    products: Vec<f64>,
    count: u64,
}
impl Pca {
    /// Allocate running covariance state for the requested channel count.
    ///
    /// # Arguments
    ///
    /// * `c` — Number of aligned component channels.
    pub fn new(c: usize) -> Result<Self> {
        if c < 2 {
            return Err(ImageError::Extent);
        }
        let n = c.checked_mul(c).ok_or(ImageError::Overflow)?;
        Ok(Self {
            sums: filled(c, 0.)?,
            products: filled(n, 0.)?,
            count: 0,
        })
    }
    /// Update the running covariance statistics with the next set of aligned component slices.
    ///
    /// # Arguments
    ///
    /// * `components` — One equally long slice per channel, in the order used to build the
    ///   model.
    pub fn update<T: Copy + Into<f64>>(&mut self, components: &[&[T]]) -> Result<()> {
        let c = self.sums.len();
        if components.len() != c || components.iter().any(|s| s.len() != components[0].len()) {
            return Err(ImageError::Buffer);
        }
        self.count = self
            .count
            .checked_add(components[0].len() as u64)
            .ok_or(ImageError::Overflow)?;
        for (i, &x) in components.iter().enumerate() {
            for &v in x {
                self.sums[i] += v.into()
            }
            for (j, &y) in components.iter().enumerate().skip(i) {
                let mut sum = self.products[i * c + j];
                for (&a, &b) in x.iter().zip(y) {
                    sum += a.into() * b.into();
                }
                self.products[i * c + j] = sum;
                self.products[j * c + i] = sum;
            }
        }
        Ok(())
    }
    /// Compute the covariance matrix from the accumulated samples and write it in row-major
    /// order.
    ///
    /// # Arguments
    ///
    /// * `dst` — Square row-major matrix with one row per channel.
    pub fn covariance_into(&self, dst: &mut [f64]) -> Result<()> {
        if self.count == 0 {
            return Err(ImageError::Extent);
        }
        if dst.len() != self.products.len() {
            return Err(ImageError::Buffer);
        }
        for (k, v) in dst.iter_mut().enumerate() {
            *v = covariance_entry(&self.sums, self.count as f64, k, self.products[k]);
        }
        Ok(())
    }
    /// Find the principal directions and variances using a temporary square covariance matrix.
    /// Variances are in descending order. Each row is the corresponding unit direction.
    ///
    /// # Arguments
    ///
    /// * `(values, rows)` — Space for C eigenvalues and C squared row-major eigenvector
    ///   entries.
    #[inline]
    pub fn solve_into(&self, (values, rows): (&mut [f64], &mut [f64])) -> Result<()> {
        if values.len() != self.sums.len() || rows.len() != self.products.len() {
            return Err(ImageError::Buffer);
        }
        let mut scratch = crate::types::filled(self.products.len(), 0.)?;
        self.solve_with_workspace_into(&mut scratch, (values, rows))
    }

    /// Find the principal directions and their variances from the accumulated covariance matrix.
    /// The eigenvalues run from largest to smallest. Row `i` of the output
    /// matrix is the unit direction associated with eigenvalue `i`.
    ///
    /// # Arguments
    ///
    /// * `scratch` — C squared Float64 elements for the covariance solver.
    /// * `(values, rows)` — Space for C eigenvalues and C squared row-major eigenvector
    ///   entries.
    pub fn solve_with_workspace_into(
        &self,
        scratch: &mut [f64],
        (values, rows): (&mut [f64], &mut [f64]),
    ) -> Result<()> {
        if values.len() != self.sums.len() || rows.len() != self.products.len() {
            return Err(ImageError::Buffer);
        }
        let matrix = scratch.get_mut(..rows.len()).ok_or(ImageError::Workspace)?;
        self.covariance_into(matrix)?;
        jacobi::<true>(matrix, values, rows, |x| x.hypot(1.))
    }
}
