use super::*;

/// A full rectangular footprint. The anchors include the requested origin.
pub struct Rectangle<T> {
    /// Computation to apply to the selected samples.
    pub operation: Operation,
    /// Positive widths of the rectangle in ZYX order.
    pub size: [usize; 3],
    /// Zero-based position of the center vote along each axis.
    pub anchor: [usize; 3],
    /// Border rule at the physical domain.
    pub mode: Mode,
    /// Exterior sample used by constant mode.
    pub cval: T,
}

impl<T: GreySample> Rectangle<T> {
    /// Return the number of typed scratch elements for this ZYX shape.
    pub fn workspace(&self, shape: [usize; 3]) -> Result<usize> {
        elements(shape)?;
        if self.operation == Median
            || (!T::TOPHAT && matches!(self.operation, WhiteTophat | BlackTophat))
            || (0..3).any(|i| self.anchor[i] >= self.size[i] || self.size[i] > i32::MAX as usize)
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

    /// Apply the prepared neighborhood into a separate dense destination with caller scratch.
    pub fn apply_into(
        &self,
        shape: [usize; 3],
        src: &[T],
        dst: &mut [T],
        work: &mut [T],
    ) -> Result<()> {
        let passes = [2, 1, 0].map(|a| (a, self.mode));
        self.run(shape, src, dst, work, passes)?;
        if matches!(self.operation, WhiteTophat | BlackTophat) {
            for (v, &s) in dst.iter_mut().zip(src) {
                *v = if self.operation == WhiteTophat {
                    s.difference(*v)
                } else {
                    v.difference(s)
                };
            }
        }
        Ok(())
    }

    /// Select rectangular extrema in the source type and convert at the final store.
    pub fn rank_into<U: RankStorage<T>>(
        &self,
        shape: [usize; 3],
        src: &[T],
        dst: &mut [U],
        work: &mut [T],
    ) -> Result<()> {
        self.apply_ordered_into(shape, src, dst, work, [2, 1, 0].map(|a| (a, self.mode)))
    }

    /// Apply rectangular extrema in the given axis permutation, with an independent border rule per pass.
    pub fn apply_ordered_into<U: RankStorage<T>>(
        &self,
        shape: [usize; 3],
        src: &[T],
        dst: &mut [U],
        work: &mut [T],
        passes: [(usize, Mode); 3],
    ) -> Result<()> {
        let mut axes = passes.map(|p| p.0);
        axes.sort_unstable();
        if axes != [0, 1, 2] || !matches!(self.operation, Minimum | Maximum) {
            return Err(ImageError::Kernel);
        }
        self.run(shape, src, dst, work, passes)
    }

    fn run<U: RankStorage<T>>(
        &self,
        shape: [usize; 3],
        src: &[T],
        dst: &mut [U],
        work: &mut [T],
        passes: [(usize, Mode); 3],
    ) -> Result<()> {
        let n = elements(shape)?;
        if src.len() != n || dst.len() != n {
            return Err(ImageError::Buffer);
        }
        let work = work
            .get_mut(..self.workspace(shape)?)
            .ok_or(ImageError::Workspace)?;
        let stages: &[Operation] = match self.operation {
            Opening | WhiteTophat => &[Minimum, Dilation],
            Closing | BlackTophat => &[Dilation, Minimum],
            _ => std::slice::from_ref(&self.operation),
        };
        let mut first = true;
        for &op in stages {
            let last = passes.iter().rposition(|&(a, _)| self.size[a] > 1);
            for (pass, (axis, mode)) in passes.into_iter().enumerate() {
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
                let period = match mode {
                    Mode::Wrap => len,
                    Mode::Reflect => 2 * len,
                    Mode::Mirror => 2 * (len - 1).max(1),
                    _ => usize::MAX,
                };
                if k >= period {
                    left = 0;
                    right = period - 1;
                } else if matches!(mode, Mode::Nearest | Mode::Constant) {
                    left = left.min(len);
                    right = right.min(len);
                }
                let stride = shape[axis + 1..].iter().product::<usize>();
                let (line, tail) = work.split_at_mut(len + left + right);
                for base in (0..n).step_by(stride * len) {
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
                        let border = |offset| mode.shift(0, offset, len).map_or(self.cval, read);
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
