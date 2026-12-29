//! Dense binary rows. Width is always in pixels, including packed storage.
use crate::{
    intensity::{self, Logic, Relation},
    region::Result,
    Comparison, ImageError, Shape, View,
};

// A partial final word belongs to one row only. Checking the logical
// product also bounds the (never larger) physical word count.
#[inline]
pub(crate) fn packed_len<const D: usize>(shape: Shape<D>) -> Result<usize> {
    let dims = shape.local_extents()?;
    Ok(dims[..D - 1].iter().product::<usize>() * dims[D - 1].div_ceil(64))
}

fn check_len(expected: usize, actual: usize) -> Result<()> {
    if actual != expected {
        return Err(ImageError::Buffer);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Input<'a> {
    Bytes(&'a [u8]),
    Words(&'a [u64]),
}
#[derive(Debug)]
enum Output<'a> {
    Bytes(&'a mut [u8]),
    Words(&'a mut [u64]),
}

/// Borrow a byte or packed mask for the lifetime `'a`.
///
/// Rust infers the number of axes `D` from the [Shape] passed to
/// [Self::bytes] or [Self::packed]. For example, `[depth, height, width]`
/// gives a three-dimensional mask even when depth is one. The last axis
/// counts pixels in each row for both representations.
///
/// Any nonzero byte is foreground. Use [Self::canonical] to require only
/// zero and one. Each `u64` holds up to 64 pixels, low bit first.
/// Here the first and third pixels are foreground, so bits 0 and 2 are set.
///
/// ```
/// # fn main() -> Result<(), chunkprocessing::ImageError> {
/// use chunkprocessing::{BinaryView, BinaryViewMut, Shape};
/// let shape = Shape::new([1, 1, 3])?;
/// let mask = BinaryView::bytes(&[2, 0, 255], shape)?;
/// let mut packed_mask = [0u64];
/// let dst = BinaryViewMut::packed(&mut packed_mask, shape)?;
/// mask.copy_into(dst)?;
/// assert_eq!(packed_mask, [0b101]);
/// # assert_eq!(mask.shape().extents(), [1, 1, 3]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct BinaryView<'a, const D: usize> {
    shape: Shape<D>,
    data: Input<'a>,
}
/// Borrow a writable byte or packed mask for the lifetime `'a`.
///
/// Rust infers `D` from the destination [Shape]. Use the same logical
/// pixel dimensions as the input, including singleton axes. Operations
/// overwrite all active bits and clear packed row padding.
#[derive(Debug)]
pub struct BinaryViewMut<'a, const D: usize> {
    shape: Shape<D>,
    data: Output<'a>,
}

impl<'a, const D: usize> BinaryView<'a, D> {
    /// Logical pixel dimensions, excluding packed row padding.
    pub fn shape(&self) -> Shape<D> {
        self.shape
    }

    pub(crate) fn into_packed(self) -> Option<&'a [u64]> {
        match self.data {
            Input::Words(data) => Some(data),
            Input::Bytes(_) => None,
        }
    }

    /// Interpret any nonzero byte as true, including NumPy Boolean storage.
    ///
    /// # Arguments
    ///
    /// * `data` — One byte per pixel in complete rows. Any nonzero value is foreground.
    /// * `shape` — Logical pixel dimensions, with X last. The buffer must match exactly.
    pub fn bytes(data: &'a [u8], shape: Shape<D>) -> Result<Self> {
        check_len(shape.elements()?, data.len())?;
        Ok(Self {
            shape,
            data: Input::Bytes(data),
        })
    }
    /// Admit a byte mask only if every value is zero or one.
    ///
    /// # Arguments
    ///
    /// * `data` — One byte per pixel in complete rows, with values restricted to 0 and 1.
    /// * `shape` — Logical pixel dimensions, with X last. The buffer must match exactly.
    pub fn canonical(data: &'a [u8], shape: Shape<D>) -> Result<Self> {
        let view = Self::bytes(data, shape)?;
        if data.iter().any(|&v| v > 1) {
            return Err(ImageError::Layout);
        }
        Ok(view)
    }
    /// Borrow packed pixels and check that each row ends with zero padding.
    ///
    /// # Arguments
    ///
    /// * `data` — Each row contains `ceil(width / 64)` values of type `u64`, low bit first.
    /// * `shape` — Logical pixel dimensions, with X last. The buffer must match exactly.
    #[inline]
    pub fn packed(data: &'a [u64], shape: Shape<D>) -> Result<Self> {
        check_len(packed_len(shape)?, data.len())?;
        let width = shape.extents()[D - 1] as usize;
        check_padding(data, width)?;
        Ok(Self {
            shape,
            data: Input::Words(data),
        })
    }
    /// Number of true pixels. No physical voxel scaling.
    pub fn count(self) -> u64 {
        match self.data {
            Input::Bytes(v) => {
                cpu_kernel!(with_avx2, true, v.iter().map(|&x| u64::from(x != 0)).sum())
            }
            Input::Words(v) => {
                // CPU tuning: LLVM lowers the same reduction to byte shuffles
                // and sums on AVX2. Keep short masks on the POPCNT path.
                #[inline(always)]
                fn count(words: &[u64]) -> u64 {
                    words.iter().map(|x| u64::from(x.count_ones())).sum()
                }
                #[cfg(all(target_arch = "x86_64", feature = "x86-packed-count"))]
                if v.len() >= 16 {
                    return cpu_kernel!(with_avx2_or_popcnt, true, count(v));
                }
                cpu_kernel!(with_popcnt, true, count(v))
            }
        }
    }
    /// Convert or copy a mask into a destination of the same shape. Byte output is canonical.
    ///
    /// # Arguments
    ///
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn copy_into(self, dst: BinaryViewMut<'_, D>) -> Result<()> {
        if self.shape != dst.shape {
            return Err(ImageError::Layout);
        }
        match (self.data, dst.data) {
            (Input::Bytes(a), Output::Bytes(d)) => {
                for (x, y) in a.iter().zip(d) {
                    *y = u8::from(*x != 0);
                }
            }
            (Input::Words(a), Output::Words(d)) => d.copy_from_slice(a),
            (Input::Bytes(a), Output::Words(d)) => {
                encode(a, self.shape.extents()[D - 1] as usize, d, |x| {
                    u8::from(x != 0)
                })
            }
            (Input::Words(a), Output::Bytes(d)) => {
                unpack_into(a, self.shape.extents()[D - 1] as usize, d)
            }
        }
        Ok(())
    }
    /// Write the logical complement in the same representation.
    ///
    /// # Arguments
    ///
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn not_into(self, dst: BinaryViewMut<'_, D>) -> Result<()> {
        if self.shape != dst.shape {
            return Err(ImageError::Layout);
        }
        match (self.data, dst.data) {
            (Input::Bytes(a), Output::Bytes(d)) => intensity::not_into(a, d)?,
            (Input::Words(a), Output::Words(d)) => {
                for (x, y) in a.iter().zip(d.iter_mut()) {
                    *y = !*x;
                }
                clear_tail(d, self.shape.extents()[D - 1] as usize);
            }
            _ => return Err(ImageError::Layout),
        }
        Ok(())
    }
    /// Apply Boolean logic. All three views must use the same representation.
    ///
    /// # Arguments
    ///
    /// * `rhs` — Right operand with matching logical shape and representation.
    /// * `op` — Boolean operation. Difference selects foreground in `self` only where `rhs` is false.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn logic_into(self, rhs: Self, op: Logic, dst: BinaryViewMut<'_, D>) -> Result<()> {
        if self.shape != rhs.shape || self.shape != dst.shape {
            return Err(ImageError::Layout);
        }
        match (self.data, rhs.data, dst.data) {
            (Input::Bytes(a), Input::Bytes(b), Output::Bytes(d)) => {
                for ((&x, &y), out) in a.iter().zip(b).zip(d) {
                    let (x, y) = (x != 0, y != 0);
                    *out = u8::from(match op {
                        Logic::And => x & y,
                        Logic::Or => x | y,
                        Logic::Xor => x ^ y,
                        Logic::Difference => x & !y,
                    });
                }
            }
            (Input::Words(a), Input::Words(b), Output::Words(d)) => {
                for ((&x, &y), out) in a.iter().zip(b).zip(d) {
                    *out = match op {
                        Logic::And => x & y,
                        Logic::Or => x | y,
                        Logic::Xor => x ^ y,
                        Logic::Difference => x & !y,
                    };
                }
            }
            _ => return Err(ImageError::Layout),
        }
        Ok(())
    }
}

impl<'a, const D: usize> BinaryViewMut<'a, D> {
    /// Logical pixel dimensions, excluding packed row padding.
    pub fn shape(&self) -> Shape<D> {
        self.shape
    }

    pub(crate) fn into_packed(self) -> Option<&'a mut [u64]> {
        match self.data {
            Output::Words(data) => Some(data),
            Output::Bytes(_) => None,
        }
    }

    /// Borrow an exact active span of writable bytes.
    ///
    /// # Arguments
    ///
    /// * `data` — One writable byte per pixel in complete rows. Outputs are always 0 or 1.
    /// * `shape` — Logical pixel dimensions, with X last. The buffer must match exactly.
    pub fn bytes(data: &'a mut [u8], shape: Shape<D>) -> Result<Self> {
        check_len(shape.elements()?, data.len())?;
        Ok(Self {
            shape,
            data: Output::Bytes(data),
        })
    }
    /// Borrow writable `u64` storage for packed pixels. Initial padding is ignored.
    ///
    /// # Arguments
    ///
    /// * `data` — Each row contains `ceil(width / 64)` values of type `u64`, low bit first.
    /// * `shape` — Logical pixel dimensions, with X last. The buffer must match exactly.
    #[inline]
    pub fn packed(data: &'a mut [u64], shape: Shape<D>) -> Result<Self> {
        check_len(packed_len(shape)?, data.len())?;
        Ok(Self {
            shape,
            data: Output::Words(data),
        })
    }

    #[inline]
    fn produce(self, shape: Shape<D>, mut fill: impl FnMut(usize, &mut [u8])) -> Result<()> {
        if shape != self.shape {
            return Err(ImageError::Layout);
        }
        match self.data {
            Output::Bytes(d) => fill(0, d),
            Output::Words(d) => {
                // CPU tuning: separate vectorizable comparisons from packing.
                // A fixed block bounds scratch regardless of row length.
                const BLOCK: usize = 1024;
                let mut buffer = [0; BLOCK];
                let w = self.shape.extents()[D - 1] as usize;
                let mut offset = 0;
                for row in d.chunks_exact_mut(w.div_ceil(64)) {
                    for (i, out) in row.chunks_mut(BLOCK / 64).enumerate() {
                        let len = (w - i * BLOCK).min(BLOCK);
                        fill(offset, &mut buffer[..len]);
                        encode(&buffer[..len], len, out, |x| x);
                        offset += len;
                    }
                }
            }
        }
        Ok(())
    }
}

impl<T, const D: usize> View<'_, T, D> {
    /// Select pixels above a threshold and write a byte or packed mask.
    ///
    /// The source must be contiguous at the origin. Unused trailing samples
    /// are ignored. Packed output uses at most 1 KiB of local mask storage.
    ///
    /// # Arguments
    ///
    /// * `level` — Threshold in the source pixel type.
    /// * `comparison` — Select `Greater` (>) or `GreaterOrEqual` (≥). A NaN on either side is false.
    /// * `dst` — Writable mask with the same logical shape as the source.
    #[inline]
    pub fn threshold_into(
        self,
        level: T,
        comparison: Comparison,
        dst: BinaryViewMut<'_, D>,
    ) -> Result<()>
    where
        T: Copy + PartialOrd,
    {
        let shape = self.shape();
        let src = self.into_packed()?;
        dst.produce(shape, |i, d| {
            intensity::threshold::run(&src[i..i + d.len()], level, comparison, d)
                .expect("matched block")
        })
    }

    /// Compare corresponding numerical samples and write a byte or packed mask.
    ///
    /// Both sources must be contiguous at the origin. Unused trailing samples
    /// are ignored. Packed output uses at most 1 KiB of local mask storage.
    ///
    /// # Arguments
    ///
    /// * `rhs` — Right operand with the same pixel type and shape as the source.
    /// * `relation` — Test the left sample against the right. Only `NotEqual` is true for NaNs.
    /// * `dst` — Writable mask with the same logical shape as both sources.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{intensity::Relation, BinaryViewMut, Shape, View};
    /// let shape = Shape::new([3])?;
    /// let a = View::new(&[2u8, 0, 255], shape)?;
    /// let b = View::new(&[255u8, 0, 255], shape)?;
    /// let mut mask = [0; 3];
    /// a.compare_into(b, Relation::Equal, BinaryViewMut::bytes(&mut mask, shape)?)?;
    /// assert_eq!(mask, [0, 1, 1]);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn compare_into(
        self,
        rhs: Self,
        relation: Relation,
        dst: BinaryViewMut<'_, D>,
    ) -> Result<()>
    where
        T: PartialOrd,
    {
        let shape = self.shape();
        if shape != rhs.shape() {
            return Err(ImageError::Layout);
        }
        let a = self.into_packed()?;
        let b = rhs.into_packed()?;
        dst.produce(shape, |i, d| {
            intensity::compare_into(&a[i..i + d.len()], &b[i..i + d.len()], relation, d)
                .expect("matched block")
        })
    }
}

// The view or plane table has already checked the row lengths.
pub(crate) fn check_padding(data: &[u64], width: usize) -> Result<()> {
    let tail = width % 64;
    if tail != 0
        && data.chunks_exact(width.div_ceil(64)).any(|r| {
            #[cfg(test)]
            padding_tests::INSPECTIONS.update(|n| n + 1);
            r[r.len() - 1] >> tail != 0
        })
    {
        return Err(ImageError::Layout);
    }
    Ok(())
}

pub(crate) fn clear_tail(d: &mut [u64], width: usize) {
    let tail = width % 64;
    if tail != 0 {
        for row in d.chunks_exact_mut(width.div_ceil(64)) {
            row[row.len() - 1] &= (1u64 << tail) - 1;
        }
    }
}
// CPU tuning: gather the low bit of each byte with a multiply.
#[inline]
fn encode<T: Copy>(a: &[T], w: usize, dst: &mut [u64], bit: impl Fn(T) -> u8 + Copy) {
    let pitch = w.div_ceil(64);
    for (row, d) in a.chunks_exact(w).zip(dst.chunks_exact_mut(pitch)) {
        let (blocks, tail) = row.as_chunks::<64>();
        for (src, out) in blocks.iter().zip(d.iter_mut()) {
            let mut word = 0;
            for (i, &eight) in src.as_chunks::<8>().0.iter().enumerate() {
                let b =
                    u64::from_le_bytes(eight.map(bit)).wrapping_mul(0x0102_0408_1020_4080) >> 56;
                word |= b << (8 * i);
            }
            *out = word;
        }
        if !tail.is_empty() {
            d[blocks.len()] = tail
                .iter()
                .enumerate()
                .fold(0, |v, (j, &x)| v | (u64::from(bit(x)) << j));
        }
    }
}

fn unpack_into(src: &[u64], w: usize, dst: &mut [u8]) {
    for (s, row) in src
        .chunks_exact(w.div_ceil(64))
        .zip(dst.chunks_exact_mut(w))
    {
        let (blocks, tail) = row.as_chunks_mut::<64>();
        for (&word, dst) in s.iter().zip(blocks.iter_mut()) {
            for (i, out) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let bits = ((word >> (4 * i)) & 15) as u32;
                *out = ((bits * 0x20_4081) & 0x0101_0101).to_le_bytes();
            }
        }
        if !tail.is_empty() {
            let word = s[blocks.len()];
            for (i, d) in tail.iter_mut().enumerate() {
                *d = ((word >> i) & 1) as u8;
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/packed_padding.rs"]
mod padding_tests;
