use super::*;

/// A full rectangular footprint. The views supply the image dimensions.
/// The anchor is the position of the current pixel inside the footprint.
/// Dilation reverses the offsets, while maximum uses them directly.
///
/// ```
/// use chunkprocessing::{Shape, morphology::Rectangle, Boundary, View, ViewMut};
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// let rect = Rectangle {
///     size: [1, 1, 2], anchor: [0; 3], boundary: Boundary::<u16>::Nearest,
/// };
/// let shape = Shape::new([1, 1, 4])?;
/// let src = View::new(&[2, 7, 1, 5], shape)?;
/// let mut out = [0; 4];
/// rect.dilate(src, ViewMut::new(&mut out, shape)?)?;
/// assert_eq!(out, [2, 7, 7, 5]); // true
/// # Ok(())
/// # }
/// ```
pub struct Rectangle<T, const D: usize = 3> {
    /// Positive widths of the rectangle in YX or ZYX order.
    pub size: [usize; D],
    /// Zero-based position of the center vote along each axis.
    pub anchor: [usize; D],
    /// Border rule at the physical domain.
    pub boundary: Boundary<T>,
}

impl<T: GreySample, const D: usize> Rectangle<T, D> {
    flat_methods!();

    /// Return the number of scratch elements needed to filter an image of this shape with the
    /// selected operation.
    ///
    /// # Arguments
    ///
    /// * `op` — Requested rank or morphology operation.
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn required_workspace(&self, op: Operation, shape: Shape<D>) -> Result<usize> {
        let shape = shape.local_extents()?;
        if !matches!(D, 2 | 3)
            || op == Median
            || (!T::TOPHAT && matches!(op, WhiteTophat | BlackTophat))
            || (0..D).any(|i| self.anchor[i] >= self.size[i] || self.size[i] > i32::MAX as usize)
        {
            return Err(ImageError::Kernel);
        }
        shape
            .into_iter()
            .max()
            .unwrap()
            .checked_mul(6)
            .ok_or(ImageError::Overflow)
    }

    /// Filter the complete image with the selected neighborhood operation, writing to a separate
    /// destination and reusing caller scratch.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `op` — Requested rank or morphology operation.
    /// * `work` — Exclusive element storage sized by required_workspace for this operation and
    ///   shape. Reuse after the call returns.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn apply_with_workspace(
        &self,
        src: View<T, D>,
        op: Operation,
        work: &mut [T],
        mut dst: ViewMut<T, D>,
    ) -> Result<()> {
        let passes = std::array::from_fn(|i| (D - 1 - i, self.boundary));
        let shape = src.shape();
        let (src, dst) = dense_pair(src, &mut dst)?;
        self.run(op, shape, src, dst, work, passes)?;
        if matches!(op, WhiteTophat | BlackTophat) {
            for (v, &s) in dst.iter_mut().zip(src) {
                *v = if op == WhiteTophat {
                    s.difference(*v)
                } else {
                    v.difference(s)
                };
            }
        }
        Ok(())
    }

    /// Select rectangular extrema and convert once to the output type.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `op` — Requested rank or morphology operation.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    #[inline]
    pub fn rank<U: RankOutput<T>>(
        &self,
        src: View<T, D>,
        op: Operation,
        dst: ViewMut<U, D>,
    ) -> Result<()> {
        let mut dst = dst;
        dense_pair(src, &mut dst)?;
        let mut work = crate::types::filled(
            self.required_workspace(op, src.shape())?,
            Default::default(),
        )?;
        self.rank_with_workspace(src, op, &mut work, dst)
    }

    /// Select rectangular extrema in the source type and convert at the final store.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `op` — Requested rank or morphology operation.
    /// * `work` — Exclusive element storage sized by required_workspace for this operation and
    ///   shape. Reuse after the call returns.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn rank_with_workspace<U: RankOutput<T>>(
        &self,
        src: View<T, D>,
        op: Operation,
        work: &mut [T],
        dst: ViewMut<U, D>,
    ) -> Result<()> {
        self.apply_ordered_with_workspace(
            src,
            op,
            std::array::from_fn(|i| (D - 1 - i, self.boundary)),
            work,
            dst,
        )
    }

    /// Filter in the requested axis order with a separate boundary rule per pass.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `op` — Requested rank or morphology operation.
    /// * `passes` — Axis and boundary pairs in execution order.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    #[inline]
    pub fn apply_ordered<U: RankOutput<T>>(
        &self,
        src: View<T, D>,
        op: Operation,
        passes: [(usize, Boundary<T>); D],
        dst: ViewMut<U, D>,
    ) -> Result<()> {
        let mut dst = dst;
        dense_pair(src, &mut dst)?;
        let mut work = crate::types::filled(
            self.required_workspace(op, src.shape())?,
            Default::default(),
        )?;
        self.apply_ordered_with_workspace(src, op, passes, &mut work, dst)
    }

    /// Apply rectangular extrema in the given axis permutation, with an independent border rule per pass.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `op` — Requested rank or morphology operation.
    /// * `passes` — Axis and boundary pairs in execution order.
    /// * `work` — Exclusive element storage sized by required_workspace for this operation and
    ///   shape. Reuse after the call returns.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn apply_ordered_with_workspace<U: RankOutput<T>>(
        &self,
        src: View<T, D>,
        op: Operation,
        passes: [(usize, Boundary<T>); D],
        work: &mut [T],
        mut dst: ViewMut<U, D>,
    ) -> Result<()> {
        let mut axes = passes.map(|p| p.0);
        axes.sort_unstable();
        if axes != std::array::from_fn(|i| i) || !matches!(op, Minimum | Maximum) {
            return Err(ImageError::Kernel);
        }
        let shape = src.shape();
        let (src, dst) = dense_pair(src, &mut dst)?;
        self.run(op, shape, src, dst, work, passes)
    }

    fn run<U: RankOutput<T>>(
        &self,
        op: Operation,
        shape: Shape<D>,
        src: &[T],
        dst: &mut [U],
        work: &mut [T],
        passes: [(usize, Boundary<T>); D],
    ) -> Result<()> {
        let work = work
            .get_mut(..self.required_workspace(op, shape)?)
            .ok_or(ImageError::Workspace)?;
        let shape = shape.local_extents()?;
        let stages: &[Operation] = match op {
            Opening | WhiteTophat => &[Minimum, Dilation],
            Closing | BlackTophat => &[Dilation, Minimum],
            _ => std::slice::from_ref(&op),
        };
        let mut first = true;
        for &op in stages {
            let last = passes.iter().rposition(|&(a, _)| self.size[a] > 1);
            for (pass, (axis, boundary)) in passes.into_iter().enumerate() {
                let k = self.size[axis];
                if k == 1 {
                    continue;
                }
                let mut left = self.anchor[axis];
                let mut right = k - 1 - left;
                if op == Dilation {
                    std::mem::swap(&mut left, &mut right);
                }
                let len = shape[axis];
                // At least one whole period contains every sample. Repeats
                // have no effect on extrema. Bound even billion-tap requests.
                let period = match boundary {
                    Boundary::Periodic => len,
                    Boundary::Reflect => 2 * len,
                    Boundary::Mirror => 2 * (len - 1).max(1),
                    _ => usize::MAX,
                };
                if k >= period {
                    left = 0;
                    right = period - 1;
                } else if matches!(boundary, Boundary::Nearest | Boundary::Constant(_)) {
                    left = left.min(len);
                    right = right.min(len);
                }
                let stride = shape[axis + 1..].iter().product::<usize>();
                let (line, tail) = work.split_at_mut(len + left + right);
                for base in (0..src.len()).step_by(stride * len) {
                    for i in base..base + stride {
                        // Only the first pass reads the source. Following
                        // passes consume the destination a line at a time.
                        let read = |j: usize| {
                            if first {
                                src[i + j * stride]
                            } else {
                                dst[i + j * stride].load()
                            }
                        };
                        for (j, v) in line[left..left + len].iter_mut().enumerate() {
                            *v = read(j);
                        }
                        let border = |offset| {
                            boundary
                                .offset(0, offset, len)
                                .map_or(boundary.fill(), read)
                        };
                        for (j, v) in line[..left].iter_mut().enumerate() {
                            *v = border(j as i64 - left as i64);
                        }
                        for (j, v) in line[left + len..].iter_mut().enumerate() {
                            *v = border((j + len) as i64);
                        }
                        let put = |j: usize, v: T| {
                            dst[i + j * stride] = if Some(pass) == last {
                                U::finish(v)
                            } else {
                                U::save(v)
                            }
                        };
                        if op == Minimum {
                            sliding(line, tail, left + right + 1, T::min_sample, put);
                        } else {
                            sliding(line, tail, left + right + 1, T::max_sample, put);
                        }
                    }
                }
                first = false;
            }
        }
        if first {
            for (v, &s) in dst.iter_mut().zip(src) {
                *v = U::finish(s);
            }
        }
        Ok(())
    }
}

// Prefix/suffix decomposition of a sliding window (van Herk / Gil-Werman).
// Each output combines one block suffix and the next block prefix.
fn sliding<T: Copy>(
    line: &[T],
    tail: &mut [T],
    k: usize,
    merge: impl Fn(T, T) -> T,
    mut put: impl FnMut(usize, T),
) {
    let tail = &mut tail[..line.len()];
    for (chunk, suffix) in line.chunks(k).zip(tail.chunks_mut(k)) {
        let mut acc = chunk[chunk.len() - 1];
        for (&v, s) in chunk.iter().zip(suffix).rev() {
            acc = merge(acc, v);
            *s = acc;
        }
    }
    put(0, tail[0]);
    let mut i = 1;
    for chunk in line[k..].chunks(k) {
        let mut acc = chunk[0];
        for &v in chunk {
            acc = merge(acc, v);
            put(i, merge(tail[i], acc));
            i += 1;
        }
    }
}
