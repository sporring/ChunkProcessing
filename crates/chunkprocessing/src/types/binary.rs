//! Dense binary rows. Width is always in pixels, including packed storage.
use crate::{region::Result, types::Logic, Comparison, ImageError, Shape, View, ViewMut};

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
/// assert_eq!(packed_mask, [0b101]); // true
/// # assert_eq!(mask.shape().extents(), [1, 1, 3]); // true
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
    /// Return the mask dimensions in pixels, excluding packed row padding.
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
    /// Borrow a byte mask after verifying that every pixel is zero or one.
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
    /// Count the foreground pixels in the mask without applying physical voxel scaling.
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
    /// Write the mask as numeric samples, using zero for background and one for foreground.
    /// Every nonzero byte is foreground. Packed rows are read directly without padding bits.
    /// Use [Self::copy_into] to change the storage of the mask itself.
    ///
    /// * `dst` — A contiguous view of the same shape at the origin. Its sample type
    ///   must implement `From<bool>`.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{BinaryView, Shape, ViewMut};
    /// let shape = Shape::new([3])?;
    /// let src = BinaryView::bytes(&[2, 0, 255], shape)?;
    /// let mut dst = [0_f32; 3];
    /// src.cast_into(ViewMut::new(&mut dst, shape)?)?;
    /// assert_eq!(dst, [1., 0., 1.]); // true
    /// # Ok(())
    /// # }
    /// ```
    pub fn cast_into<U: From<bool>>(self, dst: ViewMut<U, D>) -> Result<()> {
        self.map_into(dst, U::from)
    }

    pub(super) fn map_into<U>(self, dst: ViewMut<U, D>, convert: impl Fn(bool) -> U) -> Result<()> {
        let dst = dst.packed_for(self.shape)?;
        match self.data {
            Input::Bytes(bytes) => {
                for (&x, y) in bytes.iter().zip(dst) {
                    *y = convert(x != 0);
                }
            }
            Input::Words(bits) => {
                let w = self.shape.extents()[D - 1] as usize;
                for (masks, row) in bits
                    .chunks_exact(w.div_ceil(64))
                    .zip(dst.chunks_exact_mut(w))
                {
                    for (&mask, block) in masks.iter().zip(row.chunks_mut(64)) {
                        for (i, d) in block.iter_mut().enumerate() {
                            *d = convert(mask & (1 << i) != 0);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Convert a logical mask to numeric samples. Zero and one already fit
    /// every numeric destination, so this is identical to [Self::cast_into].
    ///
    /// * `dst` — A contiguous view of the same shape at the origin.
    #[inline]
    pub fn saturating_cast_into<U: From<bool>>(self, dst: ViewMut<U, D>) -> Result<()> {
        self.cast_into(dst)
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
            (Input::Bytes(a), Output::Bytes(d)) => {
                for (&x, y) in a.iter().zip(d) {
                    *y = u8::from(x == 0);
                }
            }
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
    /// Combine the two masks pixel by pixel using the chosen Boolean operation. All three views
    /// must use the same representation.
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
                    *out = u8::from(op.combine(x != 0, y != 0));
                }
            }
            (Input::Words(a), Input::Words(b), Output::Words(d)) => {
                for ((&x, &y), out) in a.iter().zip(b).zip(d) {
                    *out = op.combine(x, y);
                }
            }
            _ => return Err(ImageError::Layout),
        }
        Ok(())
    }
}

impl<'a, const D: usize> BinaryViewMut<'a, D> {
    /// Return the mask dimensions in pixels, excluding packed row padding.
    pub fn shape(&self) -> Shape<D> {
        self.shape
    }

    pub(crate) fn is_packed(&self) -> bool {
        matches!(self.data, Output::Words(_))
    }

    pub(crate) fn into_bytes(self) -> Option<&'a mut [u8]> {
        match self.data {
            Output::Bytes(data) => Some(data),
            Output::Words(_) => None,
        }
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
    #[inline]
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
    pub(crate) fn produce(
        self,
        shape: Shape<D>,
        mut fill: impl FnMut(usize, &mut [u8]),
    ) -> Result<()> {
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
                // Whole-word rows have no padding. Process them as one
                // contiguous run to share the comparison dispatch across rows.
                let width = self.shape.extents()[D - 1] as usize;
                let w = if width.is_multiple_of(64) {
                    shape.elements()?
                } else {
                    width
                };
                let mut offset = 0;
                for row in d.chunks_exact_mut(w.div_ceil(64)) {
                    let (whole, tail) = row.split_at_mut((w / BLOCK) * (BLOCK / 64));
                    for out in whole.as_chunks_mut::<{ BLOCK / 64 }>().0 {
                        fill(offset, &mut buffer);
                        encode(&buffer, BLOCK, out, |x| x);
                        offset += BLOCK;
                    }
                    let len = w % BLOCK;
                    if len != 0 {
                        fill(offset, &mut buffer[..len]);
                        encode(&buffer[..len], len, tail, |x| x);
                        offset += len;
                    }
                }
            }
        }
        Ok(())
    }
}

/// A scalar threshold or a second image for [View::compare_into].
///
/// Pass either operand directly. This sealed trait is only needed as a
/// bound when writing a generic function. `Dest` is the output view type.
#[expect(
    private_bounds,
    reason = "only supported operand and destination pairs can produce masks"
)]
pub trait ComparisonOperand<T, const D: usize, Dest>: Compare<T, D, Dest> {}
impl<T, const D: usize, Dest, R: Compare<T, D, Dest>> ComparisonOperand<T, D, Dest> for R {}

// CPU tuning: specialize once for the operand type, outside the block loop.
trait Compare<T, const D: usize, Dest> {
    fn write_mask(self, src: View<T, D>, comparison: Comparison, dst: Dest) -> Result<()>;
}

impl<T: Copy + PartialOrd, const D: usize> Compare<T, D, ViewMut<'_, u8, D>> for T {
    #[inline]
    fn write_mask(
        self,
        src: View<T, D>,
        comparison: Comparison,
        dst: ViewMut<u8, D>,
    ) -> Result<()> {
        let window = crate::view::matching(src, &dst)?;
        // CPU tuning: a rank-one view is one contiguous run. Skip general
        // traversal for short spans from the bindings.
        if D == 1 {
            let mut dst = dst;
            return super::threshold::run(src.row([0; D]), self, comparison, dst.row_mut([0; D]));
        }
        window.compare_into(self, comparison, dst)
    }
}

impl<T: Copy + PartialOrd, const D: usize> Compare<T, D, BinaryViewMut<'_, D>> for T {
    #[inline]
    fn write_mask(
        self,
        src: View<T, D>,
        comparison: Comparison,
        dst: BinaryViewMut<D>,
    ) -> Result<()> {
        let shape = src.shape();
        let data = src.into_packed()?;
        dst.produce(shape, |i, d| {
            super::threshold::run(&data[i..i + d.len()], self, comparison, d)
                .expect("matched block")
        })
    }
}

impl<T: PartialOrd, const D: usize> Compare<T, D, ViewMut<'_, u8, D>> for View<'_, T, D> {
    #[inline]
    fn write_mask(
        self,
        src: View<T, D>,
        comparison: Comparison,
        dst: ViewMut<u8, D>,
    ) -> Result<()> {
        let shape = src.shape();
        super::threshold::compare_into(
            src.into_packed()?,
            self.packed_for(shape)?,
            comparison,
            dst.packed_for(shape)?,
        )
    }
}

impl<T: PartialOrd, const D: usize> Compare<T, D, BinaryViewMut<'_, D>> for View<'_, T, D> {
    #[inline]
    fn write_mask(
        self,
        src: View<T, D>,
        comparison: Comparison,
        dst: BinaryViewMut<D>,
    ) -> Result<()> {
        let shape = src.shape();
        if shape != self.shape() {
            return Err(ImageError::Layout);
        }
        let a = src.into_packed()?;
        let b = self.into_packed()?;
        dst.produce(shape, |i, d| {
            super::threshold::compare_into(&a[i..i + d.len()], &b[i..i + d.len()], comparison, d)
                .expect("matched block")
        })
    }
}

impl<T: Copy, const D: usize> View<'_, T, D> {
    /// Keep foreground samples and replace the background with a constant.
    ///
    /// * `mask` — Matching byte or packed mask. Any nonzero byte selects the input.
    ///   Packed rows are read directly, skipping padding bits.
    /// * `outside` — Value to write at every background position.
    /// * `dst` — Matching output. Both numeric views must be contiguous at the origin.
    pub fn mask_into(self, mask: BinaryView<D>, outside: T, dst: ViewMut<T, D>) -> Result<()> {
        let a = self.packed_for(mask.shape)?;
        let dst = dst.packed_for(mask.shape)?;
        match mask.data {
            Input::Bytes(bytes) => {
                for ((&x, &m), d) in a.iter().zip(bytes).zip(dst) {
                    *d = if m == 0 { outside } else { x };
                }
            }
            Input::Words(bits) => {
                let w = mask.shape.extents()[D - 1] as usize;
                for ((row, masks), out) in a
                    .chunks_exact(w)
                    .zip(bits.chunks_exact(w.div_ceil(64)))
                    .zip(dst.chunks_exact_mut(w))
                {
                    for ((block, &bits), target) in
                        row.chunks(64).zip(masks).zip(out.chunks_mut(64))
                    {
                        for (i, (&x, d)) in block.iter().zip(target).enumerate() {
                            *d = if bits & (1 << i) == 0 { outside } else { x };
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl<T: PartialOrd, const D: usize> View<'_, T, D> {
    /// Compare each sample with a scalar threshold or the corresponding sample of another image.
    ///
    /// With a byte [crate::ViewMut], scalar thresholds allow strided views.
    /// Image pairs require contiguous views. A [BinaryViewMut] accepts
    /// contiguous inputs and writes byte or packed output. Packed output uses
    /// at most 1 KiB of local mask storage.
    ///
    /// All views must start at the origin and have the same shape. Unused
    /// trailing samples are ignored. Use [crate::Window::compare_into] to
    /// write part of an image or read across independently allocated views.
    ///
    /// # Arguments
    ///
    /// * `rhs` — One value of type `T` (requires `Copy`) or another view with
    ///   the same sample type and shape. A scalar is reused without allocating an image.
    /// * `comparison` — Test the source sample against the right operand.
    ///   With a NaN on either side only `NotEqual` passes.
    /// * `dst` — A byte `ViewMut<u8, D>` or a `BinaryViewMut<D>` for either form. Each passing sample writes 1 and every other sample writes 0.
    ///
    /// ```
    /// # fn main() -> Result<(), chunkprocessing::ImageError> {
    /// use chunkprocessing::{Comparison, BinaryViewMut, Shape, View};
    /// let shape = Shape::new([3])?;
    /// let a = View::new(&[2u8, 0, 255], shape)?;
    /// let b = View::new(&[255u8, 0, 255], shape)?;
    /// let mut mask = [0; 3];
    /// a.compare_into(2, Comparison::Greater, BinaryViewMut::bytes(&mut mask, shape)?)?;
    /// assert_eq!(mask, [0, 0, 1]); // true
    /// a.compare_into(b, Comparison::Equal, BinaryViewMut::bytes(&mut mask, shape)?)?;
    /// assert_eq!(mask, [0, 1, 1]); // true
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn compare_into<Dest>(
        self,
        rhs: impl ComparisonOperand<T, D, Dest>,
        comparison: Comparison,
        dst: Dest,
    ) -> Result<()> {
        rhs.write_mask(self, comparison, dst)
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

/// A NumPy bool view may contain arbitrary nonzero bytes. Never borrow those
/// bytes as Rust bool. Canonicalize on the existing output store.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct Mask(u8);

impl From<Mask> for f64 {
    fn from(m: Mask) -> Self {
        f64::from(m.0 != 0)
    }
}

impl crate::Scalar for Mask {
    const LOW: Self = Self(0);
    const HIGH: Self = Self(1);
    fn min_sample(self, b: Self) -> Self {
        Self(u8::from(self.0 != 0 && b.0 != 0))
    }
    fn max_sample(self, b: Self) -> Self {
        Self(u8::from(self.0 != 0 || b.0 != 0))
    }
}

impl<R: Into<f64>> super::Round<R> for Mask {
    fn nearest(v: R) -> Self {
        Self(u8::from(v.into() != 0.))
    }
}

impl super::Store for Mask {
    fn selected(self) -> Self {
        Self(u8::from(self.0 != 0))
    }
    fn truncate(v: f64) -> Self {
        Self(u8::from(v != 0.))
    }
}

impl crate::median::MedianSample for Mask {
    fn select_middle(buf: &mut [Self]) -> Self {
        Self(u8::from(
            buf.iter().filter(|v| v.0 != 0).count() >= buf.len().div_ceil(2),
        ))
    }
    fn copy_identity(src: &[Self], dst: &mut [Self]) {
        for (s, d) in src.iter().zip(dst) {
            *d = Self(u8::from(s.0 != 0));
        }
    }
}

impl crate::morphology::GreySample for Mask {
    const TOPHAT: bool = false;
    fn difference(self, _: Self) -> Self {
        unreachable!("Boolean top hats are rejected during planning")
    }
}

#[cfg(test)]
#[path = "../../tests/unit/packed_padding.rs"]
mod padding_tests;
