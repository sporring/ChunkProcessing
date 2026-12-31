use super::*;

// Arithmetic differs at the cache and final store. Keep support, physical
// edge handling, row reuse and the order of the two passes identical.
trait Votes<T>: Copy {
    type Cache: Copy + Into<Self>;
    fn initial(dilate: bool) -> Self;
    fn combine(self, sample: Self, height: Self, dilate: bool) -> Self;
    fn cache(self) -> Self::Cache;
    fn finish(self, original: T, operation: Operation) -> T;
}

impl<T: GreySample> Votes<T> for f64 {
    type Cache = T;
    fn initial(dilate: bool) -> Self {
        if dilate {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }
    }
    fn combine(self, sample: Self, height: Self, dilate: bool) -> Self {
        if dilate {
            self.max(sample + height)
        } else {
            self.min(sample - height)
        }
    }
    fn cache(self) -> T {
        T::structured_store(self)
    }
    fn finish(self, original: T, operation: Operation) -> T {
        let v = T::structured_store(self);
        match operation {
            WhiteTophat => original.difference(v),
            BlackTophat => v.difference(original),
            _ => v,
        }
    }
}

impl<T: GreySample + Into<i64> + TryFrom<i64>> Votes<T> for i64 {
    type Cache = i64;
    fn initial(dilate: bool) -> Self {
        if dilate {
            i64::MIN
        } else {
            i64::MAX
        }
    }
    fn combine(self, sample: Self, height: Self, dilate: bool) -> Self {
        if dilate {
            self.max(sample + height)
        } else {
            self.min(sample - height)
        }
    }
    fn cache(self) -> i64 {
        self
    }
    fn finish(self, original: T, operation: Operation) -> T {
        let x: i64 = original.into();
        let value = match operation {
            WhiteTophat => x - self,
            BlackTophat => self - x,
            _ => self,
        };
        T::try_from(value).unwrap_or(if value < 0 { T::LOW } else { T::HIGH })
    }
}

// Keep each physical row pinned until all X blocks of this output row
// have consumed it. A probe only crosses pinned slots, so a later lookup
// of the same key follows the same path. Both indices are below D * H.
#[derive(Clone, Copy)]
struct RowTag {
    key: usize,
    pinned_by: usize,
}

fn claim_row(tags: &mut [RowTag], start: usize, key: usize, output: usize) -> Option<usize> {
    let mut slot = start;
    loop {
        let tag = &mut tags[slot];
        if tag.key == key || tag.pinned_by != output {
            tag.pinned_by = output;
            return Some(slot);
        }
        slot += 1;
        if slot == tags.len() {
            slot = 0;
        }
        if slot == start {
            return None;
        }
    }
}

impl<T: GreySample, const D: usize> Neighborhood<'_, T, D> {
    /// Return the number of scratch elements needed for a structuring element with a height at
    /// each offset.
    ///
    /// # Arguments
    ///
    /// * `op` — Requested rank or morphology operation.
    /// * `shape` — Logical image dimensions in array order, fastest axis last.
    pub fn structured_workspace_len(&self, op: Operation, shape: Shape<D>) -> Result<usize> {
        let [d, h, w] = shape.spatial()?.local_extents()?;
        if self.offsets.is_empty() || !T::TOPHAT || matches!(op, Median | Maximum) {
            return Err(ImageError::Kernel);
        }
        Ok(if matches!(op, Minimum | Dilation) {
            0
        } else {
            self.offsets.len().min((d * h - 1).max(1)) * w
        })
    }

    /// Filter with non-flat structural heights and a temporary rolling cache.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `op` — Requested rank or morphology operation.
    /// * `heights` — One structural height per active offset, subtracted for erosion and added
    ///   for dilation.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    #[inline]
    pub fn structured(
        &self,
        src: View<T, D>,
        op: Operation,
        heights: &[f64],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        let mut dst = dst;
        dense_pair(src, &mut dst)?;
        if heights.len() != self.offsets.len() {
            return Err(ImageError::Kernel);
        }
        let mut work = crate::types::filled(
            self.structured_workspace_len(op, src.shape())?,
            Default::default(),
        )?;
        self.structured_with_workspace(src, op, heights, &mut work, dst)
    }

    /// Apply a non-flat morphological filter by adjusting each neighboring value by its
    /// structural height before selecting the extremum. Convert once per pass.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `op` — Requested rank or morphology operation.
    /// * `heights` — One structural height per active offset, subtracted for erosion and added
    ///   for dilation.
    /// * `work` — Elements from structured_workspace_len, using the declared intermediate type.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn structured_with_workspace(
        &self,
        src: View<T, D>,
        op: Operation,
        heights: &[f64],
        work: &mut [T],
        dst: ViewMut<T, D>,
    ) -> Result<()> {
        if heights.iter().any(|&v| !T::valid_height(v)) {
            return Err(ImageError::Kernel);
        }
        self.structured_passes(src, op, heights, work, dst)
    }

    /// Apply non-flat morphology with a temporary Int64 cache for exact intermediate results.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `op` — Requested rank or morphology operation.
    /// * `heights` — One structural height per active offset, subtracted for erosion and added
    ///   for dilation.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    #[inline]
    pub fn structured_wide(
        &self,
        src: View<T, D>,
        op: Operation,
        heights: &[i64],
        dst: ViewMut<T, D>,
    ) -> Result<()>
    where
        T: Into<i64> + TryFrom<i64>,
    {
        let mut dst = dst;
        dense_pair(src, &mut dst)?;
        if heights.len() != self.offsets.len() {
            return Err(ImageError::Kernel);
        }
        let mut work = crate::types::filled(
            self.structured_workspace_len(op, src.shape())?,
            Default::default(),
        )?;
        self.structured_wide_with_workspace(src, op, heights, &mut work, dst)
    }

    /// Apply non-flat morphology to integer images with exact signed intermediates through both
    /// passes and any top-hat difference.
    ///
    /// # Arguments
    ///
    /// * `src` — Complete input view in logical array order. The last axis is X.
    /// * `op` — Requested rank or morphology operation.
    /// * `heights` — One structural height per active offset, subtracted for erosion and added
    ///   for dilation.
    /// * `work` — Elements from structured_workspace_len, using the declared intermediate type.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn structured_wide_with_workspace(
        &self,
        src: View<T, D>,
        op: Operation,
        heights: &[i64],
        work: &mut [i64],
        dst: ViewMut<T, D>,
    ) -> Result<()>
    where
        T: Into<i64> + TryFrom<i64>,
    {
        // With <=32-bit pixels the largest expression uses at most two
        // samples and two heights, bounded in magnitude by 2^34.
        if heights.iter().any(|v| v.unsigned_abs() > 1 << 32) {
            return Err(ImageError::Kernel);
        }
        self.structured_passes(src, op, heights, work, dst)
    }

    // CPU tuning: contiguous X spans keep the boundary and height
    // resolution outside the common inner loop, even for sparse supports.
    fn vote<A: Votes<T>, V: Copy + Into<A>>(
        &self,
        best: &mut [A],
        input: Option<&[V]>,
        x: usize,
        dx: i64,
        height: A,
        dilate: bool,
    ) where
        T: Into<A>,
    {
        let combine = |v: &mut A, s: V| {
            *v = A::combine(*v, s.into(), height, dilate);
        };
        let Some(row) = input else {
            for v in best {
                *v = A::combine(*v, self.boundary.fill().into(), height, dilate);
            }
            return;
        };
        let w = row.len();
        let start = x as i64 + dx;
        let left = (-start).clamp(0, best.len() as i64) as usize;
        let right = (w as i64 - start).clamp(0, best.len() as i64) as usize;
        if right > left {
            let from = (start + left as i64) as usize;
            for (v, &s) in best[left..right].iter_mut().zip(&row[from..]) {
                combine(v, s);
            }
        }
        for i in (0..left).chain(right..best.len()) {
            let value = self
                .boundary
                .offset(x + i, dx, w)
                .map_or_else(|| self.boundary.fill().into(), |q| row[q].into());
            best[i] = A::combine(best[i], value, height, dilate);
        }
    }

    fn structured_passes<A: Votes<T>>(
        &self,
        src: View<T, D>,
        op: Operation,
        heights: &[A],
        work: &mut [A::Cache],
        mut dst: ViewMut<T, D>,
    ) -> Result<()>
    where
        T: Into<A>,
    {
        let domain = src.shape();
        let (src, dst) = dense_pair(src, &mut dst)?;
        if heights.len() != self.offsets.len() {
            return Err(ImageError::Kernel);
        }
        let work = work
            .get_mut(..self.structured_workspace_len(op, domain)?)
            .ok_or(ImageError::Workspace)?;
        let [d, h, w] = domain.spatial()?.local_extents()?;
        let opening = matches!(op, Minimum | Opening | WhiteTophat);
        let location = |row: usize, [dz, dy, dx]: [i32; 3], dilate: bool| {
            let sign = if dilate { -1i64 } else { 1 };
            let z = self.boundary.offset(row / h, sign * i64::from(dz), d);
            let y = self.boundary.offset(row % h, sign * i64::from(dy), h);
            (z.zip(y), sign * i64::from(dx))
        };
        const BLOCK: usize = 64;
        let first = |row: usize, b: usize, len: usize| {
            #[cfg(test)]
            tests::FIRST_PIXELS.update(|n| n + len);
            let mut best = [A::initial(!opening); BLOCK];
            for (offset, &height) in self.spatial_offsets().zip(heights) {
                let (zy, dx) = location(row, offset, !opening);
                let input = zy.map(|(z, y)| &src[(z * h + y) * w..(z * h + y + 1) * w]);
                self.vote(&mut best[..len], input, b * BLOCK, dx, height, !opening);
            }
            best
        };
        if work.is_empty() {
            for (i, row) in dst.chunks_exact_mut(w).enumerate() {
                for (b, chunk) in row.chunks_mut(BLOCK).enumerate() {
                    let best = first(i, b, chunk.len());
                    for (v, value) in chunk.iter_mut().zip(best) {
                        *v = value.finish(self.boundary.fill(), op);
                    }
                }
            }
            return Ok(());
        }
        // CPU tuning: keep the spatial mapping for reuse across output
        // rows, but resolve conflicts before another block needs the row.
        let slots = work.len() / w;
        let planes = self.cache_layout([d, h, w]).0.min(d);
        with_metadata(
            slots,
            RowTag {
                key: usize::MAX,
                pinned_by: usize::MAX,
            },
            |tags| {
                // All physical rows can exceed scratch by one. Shifted X votes
                // often straddle the same two blocks. Keep both, even across a
                // wrap seam where the first and last blocks may have equal parity.
                let mut extra = [[A::initial(!opening); BLOCK]; 2];
                let mut cached = [None; 2];
                let mut recent = 0;
                let mut extra_sample = |key: usize, x: usize| {
                    let k = x / BLOCK;
                    if cached[recent] != Some((key, k)) {
                        recent ^= 1;
                        if cached[recent] != Some((key, k)) {
                            extra[recent] = first(key, k, BLOCK.min(w - k * BLOCK));
                            cached[recent] = Some((key, k));
                        }
                    }
                    extra[recent][x % BLOCK].cache().into()
                };
                for (i, row) in dst.chunks_exact_mut(w).enumerate() {
                    let mut overflow = None;
                    for (b, chunk) in row.chunks_mut(BLOCK).enumerate() {
                        let mut best = [A::initial(opening); BLOCK];
                        let sums = &mut best[..chunk.len()];
                        for (offset, &height) in self.spatial_offsets().zip(heights) {
                            let (zy, dx) = location(i, offset, opening);
                            let Some((z, y)) = zy else {
                                self.vote::<A, A::Cache>(
                                    sums,
                                    None,
                                    b * BLOCK,
                                    dx,
                                    height,
                                    opening,
                                );
                                continue;
                            };
                            let key = z * h + y;
                            let start = y.wrapping_mul(planes).wrapping_add(z) % slots;
                            let slot = if overflow == Some(key) {
                                None
                            } else {
                                claim_row(tags, start, key, i)
                            };
                            let Some(slot) = slot else {
                                overflow = Some(key);
                                for (j, v) in sums.iter_mut().enumerate() {
                                    let sample =
                                        self.boundary.offset(b * BLOCK + j, dx, w).map_or_else(
                                            || self.boundary.fill().into(),
                                            |x| extra_sample(key, x),
                                        );
                                    *v = A::combine(*v, sample, height, opening);
                                }
                                continue;
                            };
                            let block = &mut work[slot * w..(slot + 1) * w];
                            if tags[slot].key != key {
                                for (j, part) in block.chunks_mut(BLOCK).enumerate() {
                                    let values = first(key, j, part.len());
                                    for (v, value) in part.iter_mut().zip(values) {
                                        *v = value.cache();
                                    }
                                }
                                tags[slot].key = key;
                            }
                            self.vote(sums, Some(block), b * BLOCK, dx, height, opening);
                        }
                        for (x, v) in chunk.iter_mut().enumerate() {
                            *v = best[x].finish(src[i * w + b * BLOCK + x], op);
                        }
                    }
                }
            },
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/structured.rs"]
mod tests;
