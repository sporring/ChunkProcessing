use super::*;

/// A borrowed list of active footprint offsets and a border policy.
pub struct Neighborhood<'a, T, const D: usize = 3> {
    /// Active displacements from the anchor in YX or ZYX order.
    pub offsets: &'a [[i32; D]],
    /// Border rule at the physical domain.
    pub boundary: Boundary<T>,
}

impl<T: GreySample, const D: usize> Neighborhood<'_, T, D> {
    flat_methods!();

    pub(super) fn spatial_offsets(&self) -> impl Iterator<Item = [i32; 3]> + '_ {
        self.offsets.iter().map(offset3)
    }
    footprint_methods!([] median => Median, "Select the median within the footprint, using the upper middle value for an even sample count.");

    /// Return the number of scratch elements needed to filter an image of this shape with the
    /// selected operation.
    ///
    /// # Arguments
    ///
    /// * `op` — Requested rank or morphology operation.
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn required_workspace(&self, op: Operation, shape: Shape<D>) -> Result<usize> {
        let shape = shape.spatial()?.local_extents()?;
        if self.offsets.is_empty() || (!T::TOPHAT && matches!(op, WhiteTophat | BlackTophat)) {
            return Err(ImageError::Kernel);
        }
        Ok(match op {
            Median => self.offsets.len(),
            Minimum | Maximum | Dilation => 0,
            _ => {
                let (slots, rows) = self.cache_layout(shape);
                slots * rows * shape[2]
            }
        })
    }

    pub(super) fn cache_layout(&self, [d, h, _]: [usize; 3]) -> (usize, usize) {
        let (lo, hi) = self
            .spatial_offsets()
            .fold((i32::MAX, i32::MIN), |(lo, hi), p| {
                (lo.min(p[0]), hi.max(p[0]))
            });
        let span = usize::try_from(hi as i64 - lo as i64 + 1).unwrap_or(usize::MAX);
        let planes = span.min(self.offsets.len());
        if planes < d {
            (planes, h)
        } else {
            // Avoid turning a rolling intermediate into a full second image.
            (self.offsets.len().min((d * h - 1).max(1)), 1)
        }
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
        let domain = src.shape();
        let (src, dst) = dense_pair(src, &mut dst)?;
        let work = work
            .get_mut(..self.required_workspace(op, domain)?)
            .ok_or(ImageError::Workspace)?;
        let shape = domain.spatial()?.local_extents()?;
        let [depth, h, w] = shape;
        let area = h * w;
        if op == Median {
            return self.select_median(shape, src, dst, work);
        }
        if work.is_empty() {
            for (z, out) in dst.chunks_exact_mut(area).enumerate() {
                self.extrema(shape, src, [z, 0], out, op != Minimum, op == Dilation);
            }
            return Ok(());
        }
        let (slots, rows) = self.cache_layout(shape);
        let block = rows * w;
        // Every logical row index is below the checked row count.
        with_metadata(slots, usize::MAX, |keys| {
            let opening = matches!(op, Opening | WhiteTophat);
            let sign = if opening { -1 } else { 1 };
            for (i, out) in dst.chunks_exact_mut(block).enumerate() {
                let z = i * rows / h;
                let y = i * rows % h;
                // Resolve the second pass at its own physical edge. Consume a block
                // immediately so slot collisions on wrap or sparse supports are safe.
                out.fill(if opening { T::LOW } else { T::HIGH });
                for [dz, dy, dx] in self.spatial_offsets() {
                    let (sy, shift) = if rows == h {
                        (Some(0), sign * dy as i64)
                    } else {
                        (self.boundary.offset(y, sign * dy as i64, h), 0)
                    };
                    let sz = self.boundary.offset(z, sign * dz as i64, depth);
                    let plane = sz.zip(sy).map(|(pz, py)| {
                        let key = py * depth + pz;
                        let slot = key % slots;
                        let buf = &mut work[slot * block..(slot + 1) * block];
                        if keys[slot] != key {
                            self.extrema(shape, src, [pz, py], buf, !opening, !opening);
                            keys[slot] = key;
                        }
                        &*buf
                    });
                    combine(
                        self.boundary,
                        plane,
                        out,
                        w,
                        shift,
                        sign * dx as i64,
                        opening,
                    );
                }
                if matches!(op, WhiteTophat | BlackTophat) {
                    for (v, &s) in out.iter_mut().zip(&src[i * block..]) {
                        *v = if opening {
                            s.difference(*v)
                        } else {
                            v.difference(s)
                        };
                    }
                }
            }
        })
    }

    fn extrema(
        &self,
        shape: [usize; 3],
        src: &[T],
        [z, y]: [usize; 2],
        out: &mut [T],
        max: bool,
        reverse: bool,
    ) {
        let [d, h, w] = shape;
        let sign = if reverse { -1 } else { 1 };
        out.fill(if max { T::LOW } else { T::HIGH });
        for [dz, dy, dx] in self.spatial_offsets() {
            let plane = self
                .boundary
                .offset(z, sign * dz as i64, d)
                .map(|p| &src[p * h * w..(p + 1) * h * w]);
            combine(
                self.boundary,
                plane,
                out,
                w,
                y as i64 + sign * dy as i64,
                sign * dx as i64,
                max,
            );
        }
    }

    /// Select a footprint rank and convert once to the output type.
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

    /// Select a minimum, maximum or median within each footprint before converting the result to
    /// the output type.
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
        mut dst: ViewMut<U, D>,
    ) -> Result<()> {
        if !matches!(op, Median | Minimum | Maximum) {
            return Err(ImageError::Buffer);
        }
        let domain = src.shape();
        let (src, dst) = dense_pair(src, &mut dst)?;
        let work = work
            .get_mut(..self.required_workspace(op, domain)?)
            .ok_or(ImageError::Workspace)?;
        let shape = domain.spatial()?.local_extents()?;
        if op == Median {
            return self.select_median(shape, src, dst, work);
        }
        let [d, h, w] = shape;
        // CPU tuning: reduce a small X block in source precision. Only the
        // final winners cross the type boundary, even for UInt32 to Float32.
        const BLOCK: usize = 128;
        let max = op == Maximum;
        let initial = if max { T::LOW } else { T::HIGH };
        let mut block = [initial; BLOCK];
        for (i, row) in dst.chunks_exact_mut(w).enumerate() {
            for (k, out) in row.chunks_mut(BLOCK).enumerate() {
                let best = &mut block[..out.len()];
                best.fill(initial);
                for [dz, dy, dx] in self.spatial_offsets() {
                    let z = self.boundary.offset(i / h, dz.into(), d);
                    let y = self.boundary.offset(i % h, dy.into(), h);
                    let source = z.zip(y).map(|(z, y)| &src[(z * h + y) * w..][..w]);
                    let merge = |a: T, b: T| {
                        if max {
                            a.max_sample(b)
                        } else {
                            a.min_sample(b)
                        }
                    };
                    let Some(source) = source else {
                        for v in &mut *best {
                            *v = merge(*v, self.boundary.fill());
                        }
                        continue;
                    };
                    let x = k * BLOCK;
                    let dx = i64::from(dx);
                    let lo = ((-dx).max(0) as usize).saturating_sub(x).min(best.len());
                    let hi = w
                        .saturating_sub(dx.max(0) as usize)
                        .saturating_sub(x)
                        .min(best.len());
                    let border = |j: usize, v: &mut T| {
                        let value = self
                            .boundary
                            .offset(x + j, dx, w)
                            .map_or(self.boundary.fill(), |q| source[q]);
                        *v = merge(*v, value);
                    };
                    for (j, v) in best[..lo].iter_mut().enumerate() {
                        border(j, v);
                    }
                    if lo < hi {
                        let first = ((x + lo) as i64 + dx) as usize;
                        for (v, &s) in best[lo..hi].iter_mut().zip(&source[first..]) {
                            *v = merge(*v, s);
                        }
                    }
                    for (j, v) in best[hi..].iter_mut().enumerate() {
                        border(hi + j, v);
                    }
                }
                for (v, &winner) in out.iter_mut().zip(best.iter()) {
                    *v = U::finish(winner);
                }
            }
        }
        Ok(())
    }

    // CPU tuning: isolate the median row table from extrema and compound
    // passes. Inlining it into apply also slowed a 33-vote median on arm64.
    #[inline(never)]
    fn select_median<U: RankOutput<T>>(
        &self,
        shape: [usize; 3],
        src: &[T],
        dst: &mut [U],
        work: &mut [T],
    ) -> Result<()> {
        let [d, h, w] = shape;
        // All votes borrow the same packed source. Store each row start
        // once and use the exclusive end as the constant-exterior sentinel.
        // Even a missing row can be indexed by any X in the interior.
        src.len().checked_add(w - 1).ok_or(ImageError::Overflow)?;
        with_metadata(self.offsets.len(), src.len(), |rows| {
            let mut start = 0;
            let mut end = w;
            for [_, _, dx] in self.spatial_offsets() {
                start = start.max((-i64::from(dx)).max(0) as usize);
                end = end.min(w.saturating_sub(dx.max(0) as usize));
            }
            let start = start.min(end);
            for (i, out) in dst.chunks_exact_mut(w).enumerate() {
                // Share only adjacent equal ZY lookups, retaining every vote in
                // input order (including the first NaN for propagation).
                let mut remaining = &mut rows[..];
                for group in self.offsets.chunk_by(|a, b| a[..D - 1] == b[..D - 1]) {
                    let [dz, dy, _] = offset3(&group[0]);
                    let z = self.boundary.offset(i / h, dz.into(), d);
                    let y = self.boundary.offset(i % h, dy.into(), h);
                    let source = z.zip(y).map_or(src.len(), |(z, y)| (z * h + y) * w);
                    let (votes, rest) = remaining.split_at_mut(group.len());
                    votes.fill(source);
                    remaining = rest;
                }
                for x in (0..start).chain(end..w) {
                    for ((sample, row), [_, _, dx]) in
                        work.iter_mut().zip(rows.iter()).zip(self.spatial_offsets())
                    {
                        *sample = self
                            .boundary
                            .offset(x, dx.into(), w)
                            .and_then(|q| src.get(*row + q))
                            .copied()
                            .unwrap_or(self.boundary.fill());
                    }
                    out[x] = U::finish(T::select_middle(work));
                }
                if start == end {
                    continue;
                }
                // CPU tuning: shift each borrowed row once for the entire interior.
                for (row, [_, _, dx]) in rows.iter_mut().zip(self.spatial_offsets()) {
                    if *row != src.len() {
                        *row += (start as i64 + i64::from(dx)) as usize;
                    }
                }
                let interior = |rows: &[usize], work: &mut [T], out: &mut [U]| {
                    for (x, v) in out.iter_mut().enumerate() {
                        for (sample, row) in work.iter_mut().zip(rows.iter()) {
                            *sample = src.get(*row + x).copied().unwrap_or(self.boundary.fill());
                        }
                        *v = U::finish(T::select_middle(work));
                    }
                };
                // CPU tuning: a 3D cross has seven votes. A fixed length lets
                // LLVM unroll the gather without changing their order.
                if let (Some(r), Some(v)) = (rows.as_array::<7>(), work.as_mut_array::<7>()) {
                    interior(r, v, &mut out[start..end]);
                } else {
                    interior(rows, work, &mut out[start..end]);
                }
            }
        })
    }
}
// Called after the shape check. Keep offsets borrowed, including sparse masks.
fn offset3<const D: usize>(p: &[i32; D]) -> [i32; 3] {
    if D == 2 {
        [0, p[0], p[1]]
    } else {
        [p[0], p[1], p[2]]
    }
}
